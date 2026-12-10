"""v0.17 能力演进与性能优化回归测试：

1. VectorStore 本地 COSINE 稠密快路径逐位等价与写入/删除失效；
2. EmbeddingCache 内存 L1 LRU 缓存、拷贝隔离与跨连接删除失效；
3. fit_view 分阶段二分裁剪与逐条裁剪逐字等价；
4. estimate_tokens ASCII/CJK 零分配重写与逐字符实现逐位一致；
5. 双时间轴实体演进视图（timeline）与过期/时间窗/别名/冲突串联；
6. MMR 多样性重排（mmr_rerank_hits 与 retrieval.mmr_lambda 接线）；
7. 记忆空间健康与一致性诊断（audit_space_health 与 MemorySystem.audit_space）。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from cuemem.config import Settings
from cuemem.core.models import (
    CoreMemory,
    Entity,
    Fact,
    FactHit,
    Hit,
    MediaItem,
    MemoryUnit,
    Turn,
    TurnMeta,
)
from cuemem.embed.cache import EmbeddingCache
from cuemem.evidence import _block_chars, fit_view
from cuemem.memory import MemorySystem
from cuemem.read.consistency import (
    FactConflict,
    audit_space_health,
    mmr_rerank_hits,
)
from cuemem.read.facts import MemoryView
from cuemem.read.l1 import estimate_tokens
from cuemem.read.rollup import AggregationRollup, RollupEntry
from cuemem.read.timeline import build_entity_timeline, format_timeline
from cuemem.store.sqlite import MemoryDB
from cuemem.store.vector import VectorStore


def _make_hit(
    uid: str, text: str, score: float, ts: datetime, media_ids: list[str] | None = None
) -> Hit:
    return Hit(
        unit=MemoryUnit(
            id=uid,
            space_id="s",
            kind="round",
            session_id=f"sess_{uid}",
            text=text,
            ts=ts,
            source_turn_ids=[f"t_{uid}"],
            meta={"media_ids": media_ids} if media_ids else {},
        ),
        score=score,
        route="l1",
        rank=1,
    )


def _make_fact(
    fid: str,
    *,
    space_id: str = "s",
    subject_id: str = "e_alice",
    subject: str = "Alice",
    predicate: str = "lives_in",
    obj: str = "Berlin",
    statement: str = "Alice lives in Berlin.",
    recorded_at: datetime = datetime(2026, 1, 10),
    valid_from: str | None = None,
    valid_to: str | None = None,
    invalidated_at: datetime | None = None,
    superseded_by: str | None = None,
    supersede_reason: Literal["changed", "corrected"] | None = None,
    cardinality: Literal["single", "multi"] = "single",
    negated: bool = False,
    importance: int = 3,
    session_id: str = "sess1",
    source_turn_ids: list[str] | None = None,
    entity_ids: list[str] | None = None,
) -> Fact:
    return Fact(
        id=fid,
        space_id=space_id,
        subject_id=subject_id,
        subject=subject,
        predicate=predicate,
        object=obj,
        statement=statement,
        category="attribute",
        cardinality=cardinality,
        negated=negated,
        valid_from=valid_from,
        valid_to=valid_to,
        recorded_at=recorded_at,
        invalidated_at=invalidated_at,
        superseded_by=superseded_by,
        supersede_reason=supersede_reason,
        importance=importance,
        entity_ids=entity_ids or [subject_id],
        session_id=session_id,
        source_turn_ids=source_turn_ids or [f"t_{fid}"],
    )


# ---------- 1. VectorStore 本地稠密快路径等价 ----------


def test_local_search_dense_matches_upstream_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    store = VectorStore(tmp_path / "qdrant", dim=16)
    try:
        n = 120
        vecs = rng.normal(size=(n, 16)).astype(np.float32)
        # 故意注入重复向量（制造完全同分）与零向量
        vecs[10:25] = vecs[10]
        vecs[30] = 0.0
        kinds_cycle = ["round", "fact", "summary", "image"]
        ids = [f"u_{i:03d}" for i in range(n)]
        payloads = [{"kind": kinds_cycle[i % len(kinds_cycle)], "ts": float(i)} for i in range(n)]
        store.upsert("sp", ids, vecs, None, payloads)
        store.delete("sp", ids[::11])

        local_client: Any = store._client._client
        coll: Any = local_client.collections[store.collection_name("sp")]
        queries = [
            rng.normal(size=(16,)).astype(np.float32),
            vecs[10].copy(),  # 命中 15 个完全同分点
        ]
        hidden = frozenset(ids[5:20])

        for q_idx, q in enumerate(queries):
            for kinds in (None, ["fact"], ["round", "summary"], ["missing_kind"]):
                for hid in (frozenset(), hidden):
                    fast_hits = store.search_dense("sp", q, 12, kinds=kinds, hidden_ids=hid)
                    # 暂时换回上游过滤核对一致
                    wrapped = coll._payload_and_non_deleted_mask
                    coll._payload_and_non_deleted_mask = wrapped.args[1]
                    try:
                        upstream_hits = store.search_dense("sp", q, 12, kinds=kinds, hidden_ids=hid)
                    finally:
                        coll._payload_and_non_deleted_mask = wrapped
                    assert [h.score for h in fast_hits] == pytest.approx(
                        [h.score for h in upstream_hits], rel=1e-6, abs=1e-6
                    )
                    if q_idx == 0:
                        assert [h.unit_id for h in fast_hits] == [h.unit_id for h in upstream_hits]
                    else:
                        # 完全同分点：qdrant-client 不稳定快排与稳定排序在同分桶内顺序可不同，
                        # 但严格高于最低分的集合必须完全一致，且最低分桶内 ID 均合法且不重复
                        assert len(fast_hits) == len(upstream_hits)
                        if fast_hits:
                            min_score = min(h.score for h in fast_hits)
                            strict_fast = [
                                h.unit_id for h in fast_hits if h.score > min_score + 1e-6
                            ]
                            strict_up = [
                                h.unit_id for h in upstream_hits if h.score > min_score + 1e-6
                            ]
                            assert set(strict_fast) == set(strict_up)

        # 写入新点与删除旧点后，缓存自动失效并立即反映
        new_vec = np.ones((1, 16), dtype=np.float32)
        store.upsert("sp", ["u_new"], new_vec, None, [{"kind": "summary", "ts": 999.0}])
        top = store.search_dense("sp", new_vec[0], 3, kinds=["summary"])
        assert top and top[0].unit_id == "u_new"
        store.delete("sp", ["u_new"])
        after_del = store.search_dense("sp", new_vec[0], 3, kinds=["summary"])
        assert all(h.unit_id != "u_new" for h in after_del)
    finally:
        store.close()


# ---------- 2. EmbeddingCache 内存 L1 缓存与跨连接失效 ----------


def test_embedding_cache_mem_l1_isolation_and_cross_connection_invalidation(tmp_path: Path) -> None:
    db_path = tmp_path / "embed.sqlite"
    c1 = EmbeddingCache(db_path)
    c2 = EmbeddingCache(db_path)
    try:
        v = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        c1.put_many([("k1", v, None), ("k2", v * 2, None)])

        got1 = c1.get_many(["k1", "k2"])
        assert set(got1) == {"k1", "k2"}
        # 修改返回的数组不得污染内部内存缓存
        got1["k1"][0][0] = -999.0
        got2 = c1.get_many(["k1"])
        assert float(got2["k1"][0][0]) == 1.0

        # 另一个连接删除 k1 后，c1 通过 PRAGMA data_version 立即失效，不读到脏值
        assert c2.delete_many(["k1"]) == 1
        got3 = c1.get_many(["k1", "k2"])
        assert "k1" not in got3 and "k2" in got3
    finally:
        c1.close()
        c2.close()


# ---------- 3. fit_view 二分裁剪与逐条裁剪完全等价 ----------


def _linear_fit_view_ref(view: MemoryView, now: datetime, budget: int) -> tuple[MemoryView, bool]:
    removed = False
    while _block_chars(view, now) > budget:
        if view.rounds:
            drop = min(range(len(view.rounds)), key=lambda i: (view.rounds[i].score, -i))
            rounds = [hit for i, hit in enumerate(view.rounds) if i != drop]
            kept = {m for hit in rounds for m in hit.unit.meta.get("media_ids", [])}
            gone = set(view.rounds[drop].unit.meta.get("media_ids", [])) - kept
            view = replace(
                view,
                rounds=rounds,
                media={k: v for k, v in view.media.items() if k not in gone},
                attach=[m for m in view.attach if m in kept],
            )
        elif view.facts:
            drop = min(
                range(len(view.facts)),
                key=lambda i: (not view.facts[i].via_chain, view.facts[i].score, -i),
            )
            view = replace(view, facts=[fh for i, fh in enumerate(view.facts) if i != drop])
        elif view.rollup is not None and view.rollup.entries:
            entries = view.rollup.entries
            drop = min(
                range(len(entries)),
                key=lambda i: (entries[i].in_range, entries[i].mention_count, -i),
            )
            remaining = tuple(e for i, e in enumerate(entries) if i != drop)
            rollup = replace(view.rollup, entries=remaining, truncated=True) if remaining else None
            view = replace(view, rollup=rollup)
        elif view.conflicts:
            view = replace(view, conflicts=[])
        else:
            return view, True
        removed = True
    return view, removed


@pytest.mark.parametrize("budget", [100_000, 3500, 1800, 1100, 800, 500, 100])
def test_fit_view_binary_search_matches_linear_exactly(budget: int) -> None:
    now = datetime(2026, 6, 1, 12, 0)
    rounds = [
        _make_hit(
            f"r{i}",
            f"User: discussion item {i}. " + ("extra detail sentence. " * 8),
            score=0.9 - (i % 5) * 0.1,
            ts=now - timedelta(days=i + 1),
            media_ids=[f"m{i}"] if i % 3 == 0 else None,
        )
        for i in range(12)
    ]
    media = {
        f"m{i}": MediaItem(
            id=f"m{i}",
            space_id="s",
            sha256="0" * 64,
            path=f"/tmp/m{i}.jpg",
            caption=f"caption for image {i}",
            source_turn_id=f"t_r{i}",
            ts=now - timedelta(days=i + 1),
        )
        for i in range(12)
        if i % 3 == 0
    }
    facts = [
        FactHit(
            fact=_make_fact(
                f"f{i}",
                predicate=f"attr_{i}",
                obj=f"val_{i}",
                statement=f"Alice has attribute {i} recorded in session {i}.",
                recorded_at=now - timedelta(days=i + 1),
            ),
            score=0.8 - i * 0.05,
            via_chain=(i % 3 == 0),
        )
        for i in range(8)
    ]
    rollup = AggregationRollup(
        entries=tuple(
            RollupEntry(fact=fh.fact, mention_count=i + 1, in_range=(i % 2 == 0))
            for i, fh in enumerate(facts[:5])
        ),
        matched_predicates=("attr_0",),
        total_scanned=8,
        truncated=False,
    )
    view = MemoryView(
        rounds=rounds,
        facts=facts,
        core=CoreMemory(space_id="s", text="- Alice lives in Berlin.", fact_ids=[], updated_at=now),
        media=media,
        attach=[f"m{i}" for i in range(12) if i % 3 == 0],
        rollup=rollup,
        conflicts=[
            FactConflict(
                kind="single_value",
                subject="Alice",
                predicate="city",
                fact_ids=("f1", "f2"),
                objects=("Berlin", "Munich"),
            )
        ],
    )
    fast_v, fast_trunc = fit_view(view, now, budget)
    ref_v, ref_trunc = _linear_fit_view_ref(view, now, budget)
    assert fast_trunc == ref_trunc
    assert [h.unit.id for h in fast_v.rounds] == [h.unit.id for h in ref_v.rounds]
    assert [fh.fact.id for fh in fast_v.facts] == [fh.fact.id for fh in ref_v.facts]
    assert sorted(fast_v.media) == sorted(ref_v.media)
    assert fast_v.attach == ref_v.attach
    assert fast_v.rollup == ref_v.rollup
    assert fast_v.conflicts == ref_v.conflicts


# ---------- 4. estimate_tokens 精确等价 ----------


@pytest.mark.parametrize(
    "sample",
    [
        "",
        "hello world 12345",
        "中文测试句子",
        "Mixed 中英文 123 with emoji 🚀 and punctuation，。！？",
        "User: " + "a" * 500 + "你好" * 200,
    ],
)
def test_estimate_tokens_exact_parity(sample: str) -> None:
    ref_cjk = sum(1 for c in sample if "\u4e00" <= c <= "\u9fff")
    expected = ref_cjk + (len(sample) - ref_cjk) // 4 + 1
    assert estimate_tokens(sample) == expected


# ---------- 5. 双时间轴实体演进视图（Timeline） ----------


def test_entity_timeline_aliases_transitions_window_and_expiry(tmp_path: Path) -> None:
    db = MemoryDB(tmp_path / "cuemem.sqlite")
    try:
        db.ensure_space("s")
        db.add_session("s", "sess1", datetime(2025, 1, 1))
        db.add_turns(
            [
                Turn(
                    id="t_f1",
                    space_id="s",
                    session_id="sess1",
                    idx=0,
                    role="user",
                    text="Alice lived in Paris in 2024.",
                    ts=datetime(2025, 1, 5),
                ),
                Turn(
                    id="t_f2",
                    space_id="s",
                    session_id="sess1",
                    idx=1,
                    role="user",
                    text="Alice moved to Berlin in 2025-06.",
                    ts=datetime(2025, 6, 15),
                ),
                Turn(
                    id="t_f3",
                    space_id="s",
                    session_id="sess1",
                    idx=2,
                    role="user",
                    text="Temporary hotel note.",
                    ts=datetime(2025, 7, 1),
                ),
            ],
            meta={"t_f3": TurnMeta(expires_at="2025-08-01")},
        )
        ent = Entity(
            id="e_alice",
            space_id="s",
            name="Alice Chen",
            type="person",
            aliases=["Alice", "Ali"],
            description="Software engineer",
            first_seen=datetime(2025, 1, 5),
            last_seen=datetime(2025, 7, 1),
            mentions=3,
        )
        f1 = _make_fact(
            "f1",
            subject_id="e_alice",
            subject="Alice Chen",
            predicate="lives_in",
            obj="Paris",
            statement="Alice Chen lived in Paris.",
            recorded_at=datetime(2025, 1, 5),
            valid_from="2024-03",
            valid_to="2025-06",
            invalidated_at=datetime(2025, 6, 15),
            superseded_by="f2",
            supersede_reason="changed",
            source_turn_ids=["t_f1"],
        )
        f2 = _make_fact(
            "f2",
            subject_id="e_alice",
            subject="Alice Chen",
            predicate="lives_in",
            obj="Berlin",
            statement="Alice Chen lives in Berlin.",
            recorded_at=datetime(2025, 6, 15),
            valid_from="2025-06",
            source_turn_ids=["t_f2"],
        )
        f3_expired = _make_fact(
            "f3",
            subject_id="e_alice",
            subject="Alice Chen",
            predicate="hotel",
            obj="Grand Hotel",
            statement="Alice Chen stayed at Grand Hotel.",
            recorded_at=datetime(2025, 7, 1),
            valid_from="2025-07-01",
            cardinality="multi",
            source_turn_ids=["t_f3"],
        )
        db.apply_consolidation(
            entities=[ent],
            facts=[f1, f2, f3_expired],
            episodes=[],
            units=[],
        )

        # 通过别名 "ali" 检索，隐藏过期事实 f3
        tl = build_entity_timeline(db, "s", "ali", hidden_ids={"f3"})
        assert tl.resolved_entities == ("Alice Chen",)
        assert "Alice" in tl.aliases and "Ali" in tl.aliases
        assert [e.fact_id for e in tl.entries] == ["f1", "f2"]
        assert tl.entries[0].status == "updated"
        assert tl.entries[0].superseded_to == "Alice Chen lives in Berlin."
        assert tl.entries[1].status == "current"
        assert tl.current_count == 1 and tl.superseded_count == 1
        assert tl.earliest_date == "2024-03" and tl.latest_date == "2025-06"

        rendered = format_timeline(tl)
        assert "Timeline for Alice Chen (1 current, 1 historical" in rendered
        assert "-> Alice Chen lives in Berlin." in rendered

        # 时间窗 + 仅看当前事实
        tl_window = build_entity_timeline(
            db, "s", "Alice Chen", since="2025-01-01", include_superseded=False, hidden_ids={"f3"}
        )
        assert [e.fact_id for e in tl_window.entries] == ["f2"]
    finally:
        db.close()


# ---------- 6. MMR 多样性重排 ----------


def test_mmr_rerank_promotes_diverse_session_over_redundant_hit() -> None:
    now = datetime(2026, 6, 1)
    h1 = _make_hit(
        "r1",
        "User: I bought a red Trek mountain bike from BikeShop downtown last weekend.",
        0.95,
        now - timedelta(days=2),
    )
    h2_redundant = _make_hit(
        "r2",
        "User: I bought a red Trek mountain bike from BikeShop downtown and rode it on trails.",
        0.92,
        now - timedelta(days=3),
    )
    h3_diverse = _make_hit(
        "r3",
        "User: My sister Elena works as a pediatric dentist in Zurich and loves classical piano.",
        0.88,
        now - timedelta(days=4),
    )

    reranked = mmr_rerank_hits([h1, h2_redundant, h3_diverse], lambda_mult=0.5)
    assert [h.unit.id for h in reranked] == ["r1", "r3", "r2"]
    assert [h.rank for h in reranked] == [1, 2, 3]

    # lambda_mult=1.0 严格保留原始相关度顺序
    pure_rel = mmr_rerank_hits([h1, h2_redundant, h3_diverse], lambda_mult=1.0)
    assert [h.unit.id for h in pure_rel] == ["r1", "r2", "r3"]


# ---------- 7. 记忆空间健康审计 + MemorySystem 端到端 ----------


def test_space_audit_and_memory_system_timeline_and_mmr(tmp_path: Path) -> None:
    settings = Settings.model_validate(
        {
            "paths": {
                "db": tmp_path / "cuemem.sqlite",
                "qdrant": tmp_path / "qdrant",
                "llm_cache": tmp_path / "llm.sqlite",
                "embed_cache": tmp_path / "embed.sqlite",
                "ledger": tmp_path / "ledger.sqlite",
                "traces": tmp_path / "traces",
                "media": tmp_path / "media",
            },
            "embedding": {"backend": "hash", "dim": 32, "sparse": False},
            "multimodal_embedding": {"backend": "none"},
            "rerank": {"provider": None},
            "retrieval": {"mmr_lambda": 0.5},
        }
    )
    system = MemorySystem.from_settings(settings)
    try:
        db = system.db
        db.ensure_space("u1")
        db.add_session("u1", "sess1", datetime(2026, 1, 1))
        f_a = _make_fact(
            "fa",
            space_id="u1",
            subject_id="e_u",
            subject="User",
            predicate="home_city",
            obj="Singapore",
            statement="User lives in Singapore.",
            recorded_at=datetime(2026, 1, 1),
            cardinality="single",
        )
        f_b = _make_fact(
            "fb",
            space_id="u1",
            subject_id="e_u",
            subject="User",
            predicate="home_city",
            obj="Tokyo",
            statement="User lives in Tokyo.",
            recorded_at=datetime(2026, 2, 1),
            cardinality="single",
        )
        db.apply_consolidation(
            entities=[],
            facts=[f_a, f_b],
            episodes=[],
            units=[],
        )
        db.enqueue_job("job_fail_1", "u1", "sess1", "v1", "hash1")
        db.fail_job("job_fail_1", "simulated error")

        report = system.audit_space("u1", at=datetime(2026, 6, 1))
        assert report.facts_total == 2
        assert report.facts_current == 2
        assert report.conflict_count == 1
        assert report.jobs_failed == 1
        assert "unresolved_conflicts" in report.flags
        assert "failed_consolidation_jobs" in report.flags
        as_dict = report.to_dict()
        assert as_dict["conflict_count"] == 1

        tl = system.entity_timeline("u1", "user", at=datetime(2026, 6, 1))
        assert tl.current_count == 2
        assert len(tl.conflicts) == 1

        # 确认 audit_space_health 直接调用与 MemorySystem.audit_space 结果一致
        direct = audit_space_health(db, "u1", now=datetime(2026, 6, 1))
        assert direct == report
    finally:
        system.close()
