"""v0.12 深度优化单元测试：
1. Hindsight 风格结构化实体-类别聚合账本（read/rollup.py + MemoryView.rollup + 跨 10 会话零漏数）；
2. 两阶段高分辨率原图再感知（query.visual_detail + Top-1 1536px + detail="high"）；
3. L1 轻量笔记式阅读（RetrievalConfig.l1_notes，免 L2 规划与子查询成本）；
4. 在线 Bandit 门控校准持久化（bandit_state_path 原子落盘 + 重启自动恢复 + calibration_stats）。
"""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fakes import FakeAPI
from PIL import Image

from cuemem.agent.context import ContextBudget, build_context
from cuemem.config import Settings
from cuemem.core.models import (
    Conversation,
    Fact,
    FactHit,
    MediaItem,
    SessionIn,
    TurnIn,
)
from cuemem.memory import MemorySystem, Recall
from cuemem.read.facts import MemoryView
from cuemem.read.l1 import L1Config
from cuemem.read.query import analyze
from cuemem.read.reader import Reader, attached_pictures, memory_blocks
from cuemem.read.rollup import build_aggregation_rollup, format_rollup


def _fact(
    fid: str,
    *,
    space_id: str = "sp",
    subject: str = "User",
    predicate: str = "visited_museum",
    obj: str,
    statement: str,
    recorded_at: datetime,
    valid_from: str | None = None,
    invalidated_at: datetime | None = None,
    negated: bool = False,
    session_id: str = "s1",
) -> Fact:
    return Fact(
        id=fid,
        space_id=space_id,
        subject_id="ent_user",
        subject=subject,
        predicate=predicate,
        object=obj,
        statement=statement,
        category="event",
        cardinality="multi",
        negated=negated,
        valid_from=valid_from,
        recorded_at=recorded_at,
        invalidated_at=invalidated_at,
        session_id=session_id,
        source_turn_ids=[f"t_{fid}"],
    )


def _decode_data_url_size(url: str) -> tuple[int, int]:
    prefix = "data:image/jpeg;base64,"
    assert url.startswith(prefix)
    raw = base64.b64decode(url[len(prefix) :])
    with Image.open(io.BytesIO(raw)) as im:
        return im.size


# ---------- 1. Hindsight 结构化实体-类别聚合账本 ----------


def test_aggregation_rollup_recovers_all_scattered_items_and_deduplicates() -> None:
    base = datetime(2025, 1, 10, 10, 0)
    museums = [
        "Louvre Museum",
        "British Museum",
        "Prado Museum",
        "Uffizi Gallery",
        "Metropolitan Museum",
        "Rijksmuseum",
        "National Museum of Singapore",
        "Tokyo National Museum",
    ]
    facts: list[Fact] = []
    for idx, name in enumerate(museums):
        ts = base + timedelta(days=idx * 14)
        facts.append(
            _fact(
                f"f_{idx}",
                obj=name,
                statement=f"User visited {name}",
                recorded_at=ts,
                valid_from=ts.strftime("%Y-%m-%d"),
                session_id=f"s_{idx}",
            )
        )
    # 重复提及 Louvre（跨不同会话），应合并去重并记录 mention_count=2
    facts.append(
        _fact(
            "f_dup",
            obj="Louvre Museum!",
            statement="User mentioned visiting the Louvre Museum again",
            recorded_at=base + timedelta(days=60),
            session_id="s_9",
        )
    )
    # 已被取代的历史事实与否定事实：默认计数不应计入
    facts.append(
        _fact(
            "f_old",
            obj="Old Wax Museum",
            statement="User planned to visit Old Wax Museum",
            recorded_at=base + timedelta(days=5),
            invalidated_at=base + timedelta(days=6),
            session_id="s_old",
        )
    )
    facts.append(
        _fact(
            "f_neg",
            obj="Hermitage Museum",
            statement="User never visited Hermitage Museum",
            recorded_at=base + timedelta(days=7),
            negated=True,
            session_id="s_neg",
        )
    )
    # 无关事实不应混入博物馆聚合账本
    facts.append(
        _fact(
            "f_other",
            predicate="favorite_food",
            obj="Ramen",
            statement="User loves tonkotsu ramen",
            recorded_at=base + timedelta(days=8),
            session_id="s_other",
        )
    )

    q = analyze("How many museums have I visited in total? List all of them.", datetime(2025, 6, 1))
    assert q.aggregation is True
    # 模拟向量 Top-3 仅召回前 3 条种子事实
    seeds = [FactHit(fact=facts[i], score=0.8 - 0.05 * i) for i in range(3)]
    rollup = build_aggregation_rollup(facts, q, seed_facts=seeds)
    assert rollup is not None
    assert len(rollup.entries) == 8
    assert "visited_museum" in rollup.matched_predicates
    objs = [e.fact.object for e in rollup.entries]
    assert objs == museums  # 按时间正序完整召回 8/8，不漏数
    assert rollup.entries[0].mention_count == 2  # Louvre 跨会话提及已去重

    text, refs = format_rollup(rollup, question_time=datetime(2025, 6, 1))
    assert "Matched 8 distinct item(s)" in text
    assert "mentioned 2x" in text
    assert len(refs) == 8
    assert refs["r1"] == "f_0"
    assert refs["r8"] == "f_7"

    # 隐藏/过期事实绝不能进入账本
    rollup_hidden = build_aggregation_rollup(facts, q, seed_facts=seeds, hidden={"f_0", "f_7"})
    assert rollup_hidden is not None
    assert all(e.fact.id not in {"f_0", "f_7"} for e in rollup_hidden.entries)


def test_aggregation_rollup_chinese_query_and_memory_blocks_integration(
    n3_settings: Settings, fake_api: FakeAPI
) -> None:
    cfg = n3_settings.model_copy(
        update={
            "retrieval": n3_settings.retrieval.model_copy(update={"aggregation_rollup": True}),
        }
    )
    with MemorySystem.from_settings(cfg, http_client=fake_api.client()) as ms:
        base = datetime(2025, 3, 1, 9, 0)
        ms.ingest(
            Conversation(
                space_id="sp_agg",
                sessions=[
                    SessionIn(
                        session_id="s1",
                        started_at=base,
                        turns=[TurnIn(role="user", text="我这半年去了不少博物馆")],
                    )
                ],
            )
        )
        # 写入 6 条跨会话博物馆事实
        museum_facts = [
            _fact(
                f"zh_{i}",
                space_id="sp_agg",
                subject="用户",
                predicate="去过博物馆",
                obj=name,
                statement=f"用户去过{name}",
                recorded_at=base + timedelta(days=i * 10),
                session_id=f"s_{i}",
            )
            for i, name in enumerate(
                ["故宫博物院", "上海博物馆", "南京博物院", "陕西历史博物馆", "浙江省博物馆", "国博"]
            )
        ]
        ms.db.apply_consolidation(facts=museum_facts, entities=[], episodes=[], units=[])

        # 刻意将 L1 fact_k 压到 2，验证 rollup 依然把全部 6 座博物馆完整注入 MemoryView
        recall = ms.retrieve(
            "sp_agg",
            "我一共去过哪些博物馆？",
            question_time=datetime(2025, 8, 1),
            mode="l1",
            l1=L1Config(k=2, fact_k=2),
        )
        assert recall.view.rollup is not None
        assert len(recall.view.rollup.entries) == 6
        blocks, refs, _ = memory_blocks(recall.view, datetime(2025, 8, 1), relative_time=True)
        joined = "\n\n".join(blocks)
        assert "Structured aggregation ledger" in joined
        assert "浙江省博物馆" in joined and "国博" in joined
        assert sum(1 for k in refs if k.startswith("r")) == 6


# ---------- 2. 两阶段高分辨率原图再感知 ----------


def test_visual_detail_query_detection_bilingual() -> None:
    now = datetime(2025, 5, 1)
    assert analyze("What is the price on the tag in that photo?", now).visual_detail is True
    assert analyze("How many spires can you count on the church?", now).visual_detail is True
    assert analyze("照片里收据上写的价格是多少？", now).visual_detail is True
    assert analyze("Where did we travel last summer?", now).visual_detail is False


def test_adaptive_high_res_promotes_only_top1_image_and_sets_detail_high(
    tmp_path: Path, n3_settings: Settings, fake_api: FakeAPI
) -> None:
    p1 = tmp_path / "receipt.jpg"
    p2 = tmp_path / "street.jpg"
    Image.new("RGB", (2000, 1500), color=(210, 180, 120)).save(p1, format="JPEG")
    Image.new("RGB", (2000, 1500), color=(90, 120, 200)).save(p2, format="JPEG")

    ts = datetime(2025, 4, 1, 12, 0)
    media = {
        "img1": MediaItem(
            id="img1",
            space_id="sp",
            sha256="a" * 64,
            path=str(p1),
            source_turn_id="t1",
            width=2000,
            height=1500,
            ts=ts,
        ),
        "img2": MediaItem(
            id="img2",
            space_id="sp",
            sha256="b" * 64,
            path=str(p2),
            source_turn_id="t2",
            width=2000,
            height=1500,
            ts=ts,
        ),
    }

    # 默认关闭：两张图均缩至 768px，且不带 detail 字段（保持冻结请求字节一致）
    view_default = MemoryView(rounds=[], facts=[], core=None, media=media, attach=["img1", "img2"])
    pics_default = attached_pictures(view_default)
    assert _decode_data_url_size(pics_default[0][1]) == (768, 576)
    assert _decode_data_url_size(pics_default[1][1]) == (768, 576)

    # 开启两阶段高分辨率再感知：仅 Top-1 升至 1536px，Top-2 维持 768px
    view_hi = MemoryView(
        rounds=[],
        facts=[],
        core=None,
        media=media,
        attach=["img1", "img2"],
        high_res_top1=True,
        high_res_max_side=1536,
    )
    pics_hi = attached_pictures(view_hi)
    assert _decode_data_url_size(pics_hi[0][1]) == (1536, 1152)
    assert _decode_data_url_size(pics_hi[1][1]) == (768, 576)

    # 验证 agent/context.py 仅对 Top-1 打上 detail="high"
    ctx_hi = build_context(
        persona="helper",
        profile=[],
        window=[],
        text="What price is on the receipt?",
        when=ts,
        view=view_hi,
        uploads=[],
        budget=ContextBudget(),
    )
    # 需至少有一条事实或轮次才会装配图片块，加上一条事实验证
    view_hi_with_fact = MemoryView(
        rounds=[],
        facts=[
            FactHit(
                fact=_fact(
                    "f_img",
                    obj="receipt",
                    statement="User shared a coffee receipt photo",
                    recorded_at=ts,
                ),
                score=0.9,
            )
        ],
        core=None,
        media=media,
        attach=["img1", "img2"],
        high_res_top1=True,
        high_res_max_side=1536,
    )
    ctx_hi = build_context(
        persona="helper",
        profile=[],
        window=[],
        text="What price is on the receipt?",
        when=ts,
        view=view_hi_with_fact,
        uploads=[],
        budget=ContextBudget(),
    )
    user_blocks = ctx_hi.messages[-1]["content"]
    assert isinstance(user_blocks, list)
    img_blocks = [b["image_url"] for b in user_blocks if b.get("type") == "image_url"]
    assert len(img_blocks) == 2
    assert img_blocks[0].get("detail") == "high"
    assert "detail" not in img_blocks[1]

    # 验证 Reader._read 同样仅在 high_res_top1=True 时给 Top-1 附 detail="high"
    fake_api.chat_replies = [
        json.dumps(
            {
                "answer": "$12.50",
                "citations": [],
                "evidence_sufficient": True,
            }
        )
    ]
    reader_model = n3_settings.roles["reader"].model
    vision_settings = n3_settings.model_copy(
        update={
            "models": {
                **n3_settings.models,
                reader_model: n3_settings.models[reader_model].model_copy(update={"vision": True}),
            }
        }
    )
    with MemorySystem.from_settings(vision_settings, http_client=fake_api.client()) as ms:
        reader = Reader(ms.llm)
        ans = reader.answer_with_memory("What is the price?", view_hi, question_time=ts)
        assert ans.answer == "$12.50"
        sent = fake_api.chat_requests[-1]["messages"][-1]["content"]
        sent_imgs = [b["image_url"] for b in sent if b.get("type") == "image_url"]
        assert len(sent_imgs) == 2
        assert sent_imgs[0].get("detail") == "high"
        assert "detail" not in sent_imgs[1]


# ---------- 3. L1 轻量笔记式阅读（l1_notes） ----------


def test_l1_notes_uses_noted_reader_without_l2_planner(
    n3_settings: Settings, fake_api: FakeAPI
) -> None:
    cfg = n3_settings.model_copy(
        update={"retrieval": n3_settings.retrieval.model_copy(update={"l1_notes": True})}
    )
    fake_api.chat_replies = [
        json.dumps(
            {
                "notes": ["[m1] 2025-01-10: User plays tennis on Sundays."],
                "answer": "You play tennis on Sundays.",
                "citations": ["m1"],
                "evidence_sufficient": True,
            }
        ),
        json.dumps(
            {
                "answer": "You play tennis on Sundays.",
                "citations": ["m1"],
                "evidence_sufficient": True,
            }
        ),
    ]
    with MemorySystem.from_settings(cfg, http_client=fake_api.client()) as ms:
        ms.ingest(
            Conversation(
                space_id="sp_l1n",
                sessions=[
                    SessionIn(
                        session_id="s1",
                        started_at=datetime(2025, 1, 10, 10, 0),
                        turns=[TurnIn(role="user", text="I play tennis every Sunday morning.")],
                    )
                ],
            )
        )
        # notes=None 时继承 retrieval.l1_notes=True，仅 1 次 LLM 调用（无 L2 规划）
        ans = ms.ask(
            "sp_l1n", "When do I play tennis?", question_time=datetime(2025, 2, 1), mode="l1"
        )
        assert len(fake_api.chat_requests) == 1
        assert ans.notes == ["[m1] 2025-01-10: User plays tennis on Sundays."]
        assert "Reading guide:" in str(fake_api.chat_requests[0]["messages"][-1]["content"])

        # 显式传入 notes=False 仍可覆盖配置关闭笔记
        ans_plain = ms.ask(
            "sp_l1n",
            "When do I play tennis?",
            question_time=datetime(2025, 2, 1),
            mode="l1",
            notes=False,
        )
        assert ans_plain.notes == []
        assert len(fake_api.chat_requests) == 2


# ---------- 4. 在线 Bandit 状态原子持久化与重启恢复 ----------


def test_online_bandit_persists_and_restores_across_restarts(
    tmp_path: Path, n3_settings: Settings, fake_api: FakeAPI
) -> None:
    state_file = tmp_path / "state" / "bandit_calibration.json"
    cfg = n3_settings.model_copy(
        update={
            "retrieval": n3_settings.retrieval.model_copy(
                update={
                    "online_calibration": True,
                    "bandit_state_path": str(state_file),
                }
            )
        }
    )

    with MemorySystem.from_settings(cfg, http_client=fake_api.client()) as ms1:
        assert ms1.learned is not None and ms1.calibrator is not None
        features: dict[str, Any] = {name: 0.0 for name in ms1.learned.model.features}
        features["c_pronoun"] = 1.0
        recall_l0 = Recall(
            level="l0",
            view=MemoryView(rounds=[], facts=[], core=None),
            decision=None,
            router="learned",
            probe_features=features,
        )
        p_before = ms1.learned.gate(features)
        for _ in range(5):
            ms1.record_implicit_feedback(
                recall_l0, needed_memory=True, weight=1.5, fallback_triggered=True
            )
        p_after = ms1.learned.gate(features)
        assert p_after < p_before
        assert state_file.is_file()
        stats1 = ms1.calibration_stats()
        assert stats1 is not None
        assert stats1["updates"] == 5
        assert stats1["l0_fallbacks"] == 5
        assert stats1["state_path"] == str(state_file)

    # 重启新实例，应自动加载持久化的 Bandit 状态并保持一致的门控输出
    with MemorySystem.from_settings(cfg, http_client=fake_api.client()) as ms2:
        assert ms2.learned is not None and ms2.calibrator is not None
        stats2 = ms2.calibration_stats()
        assert stats2 is not None
        assert stats2["updates"] == 5
        assert stats2["l0_fallbacks"] == 5
        assert abs(ms2.learned.gate(features) - p_after) < 1e-5
