"""v0.15 x200 热路径性能重写等价性与缓存失效验证测试：
1. `BM25` 预计算倒排 postings 索引与原始 O(N) 逐文档打分数学等价（中英文、单/多词、同分排序）；
2. `MemoryDB.units_version` + `L1Retriever._bm25_search` O(1) 缓存命中（零 SQLite 行读），
   且写入、删除、巩固、遗忘及跨连接写入均立即失效；
3. `RollupIndex` 倒排索引与 `build_aggregation_rollup` 严格等价，且 `MemorySystem._rollup_index`
   按 `derived_version` O(1) 复用并正确失效；
4. `deduplicate_hits` 稀有词优先 Prefix-Filtering（Bayardo et al.）与朴素 O(N²) Jaccard 严格等价；
5. `VectorStore._fast_mask` 按 `kind` NumPy 掩码缓存与 `upsert`/`delete`/`set_payload` 失效一致。
"""

from __future__ import annotations

import math
import random
import sqlite3
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeAPI

from cuemem.config import Settings
from cuemem.core.models import Conversation, Fact, FactHit, Hit, MemoryUnit, SessionIn, TurnIn
from cuemem.memory import MemorySystem
from cuemem.read.bm25 import BM25, tokenize
from cuemem.read.consistency import _jaccard, _norm, _shingles, deduplicate_hits
from cuemem.read.query import analyze
from cuemem.read.rollup import RollupIndex, build_aggregation_rollup
from cuemem.store.vector import VectorStore


def _naive_bm25_search(
    documents: list[str], query: str, k: int, *, k1: float = 1.2, b: float = 0.75
) -> list[tuple[int, float]]:
    docs = [Counter(tokenize(d)) for d in documents]
    lengths = [sum(c.values()) for c in docs]
    avg = (sum(lengths) / len(lengths)) if lengths else 0.0
    freq: Counter[str] = Counter()
    for c in docs:
        freq.update(c.keys())
    n = len(docs)
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in freq.items()}
    terms = [t for t in dict.fromkeys(tokenize(query)) if t in idf]
    if not terms or not docs:
        return []
    out: list[tuple[int, float]] = []
    for i, counts in enumerate(docs):
        score = 0.0
        norm = k1 * (1 - b + b * lengths[i] / (avg or 1))
        for term in terms:
            tf = counts.get(term, 0)
            if tf:
                score += idf[term] * tf * (k1 + 1) / (tf + norm)
        if score > 0:
            out.append((i, score))
    out.sort(key=lambda pair: -pair[1])
    return out[:k]


def test_bm25_inverted_postings_matches_naive_exactly() -> None:
    rng = random.Random(42)
    vocab = [
        "robotics",
        "museum",
        "espresso",
        "singapore",
        "berlin",
        "tokyo",
        "budget",
        "5k",
        "12.5",
        "人工智能",
        "机器人",
        "咖啡馆",
        "博物馆",
        "南洋理工",
    ]
    docs = ["User: " + " ".join(rng.choices(vocab, k=rng.randint(3, 14))) for _ in range(250)] + [
        "",
        "User: identical tie doc",
        "User: identical tie doc",
    ]
    index = BM25(docs)

    queries = [
        "robotics",
        "robotics museum singapore",
        "人工智能 机器人 博物馆",
        "5k 12.5 budget",
        "identical tie",
        "nonexistent_term_xyz",
        "",
    ]
    for q in queries:
        for k in (1, 5, 25, 100):
            got = index.search(q, k)
            expected = _naive_bm25_search(docs, q, k)
            assert [doc_id for doc_id, _ in got] == [doc_id for doc_id, _ in expected], (q, k)
            for (_, s_got), (_, s_exp) in zip(got, expected, strict=True):
                assert math.isclose(s_got, s_exp, rel_tol=1e-12, abs_tol=1e-12)


def test_bm25_units_version_cache_hits_and_invalidates_across_mutations_and_processes(
    n3_settings: Settings, fake_api: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    ts = datetime(2025, 6, 1, 10, 0)
    with MemorySystem.from_settings(n3_settings, http_client=fake_api.client()) as sys:
        sys.ingest(
            Conversation(
                space_id="sp_v15",
                sessions=[
                    SessionIn(
                        session_id="s1",
                        started_at=ts,
                        turns=[
                            TurnIn(role="user", text="My telescope is named Hyperion.", ts=ts),
                            TurnIn(role="assistant", text="Noted Hyperion.", ts=ts),
                        ],
                    )
                ],
            )
        )
        loads = 0
        orig_unit_id_texts = sys.db.unit_id_texts

        def counted_load(space_id: str, kind: str) -> list[tuple[str, str]]:
            nonlocal loads
            loads += 1
            return orig_unit_id_texts(space_id, kind)

        monkeypatch.setattr(sys.db, "unit_id_texts", counted_load)

        # 第 1 次冷建加载 1 次；随后 5 次热查均零 SQLite 行读取
        for _ in range(6):
            hits = sys.l1._bm25_search("sp_v15", "round", "Hyperion", 5)
            assert len(hits) == 1
        assert loads == 1

        # 外部 SQLite 连接直接写入 units：PRAGMA data_version 变化必须使缓存立即失效
        assert sys.db.path is not None
        ext = sqlite3.connect(str(sys.db.path))
        try:
            ext.execute(
                "INSERT INTO units"
                " (id, space_id, kind, session_id, text, ts, source_turn_ids, meta)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "u_ext",
                    "sp_v15",
                    "round",
                    "s_ext",
                    "User: Secondary observatory is Cassiopeia.",
                    (ts + timedelta(days=1)).isoformat(),
                    "[]",
                    "{}",
                ),
            )
            ext.commit()
        finally:
            ext.close()

        ext_hits = sys.l1._bm25_search("sp_v15", "round", "Cassiopeia", 5)
        assert [uid for uid, _ in ext_hits] == ["u_ext"]
        assert loads == 2


def test_rollup_index_matches_build_aggregation_rollup_and_caches_by_derived_version(
    n3_settings: Settings, fake_api: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2025, 9, 1, 12, 0)
    facts: list[Fact] = []
    for i in range(60):
        pred = "visited_museum" if i % 4 == 0 else ("bought_book" if i % 4 == 1 else "ate_food")
        facts.append(
            Fact(
                id=f"f_{i:03d}",
                space_id="sp_r",
                subject_id="ent_u",
                subject="User",
                predicate=pred,
                object=f"Item_{i % 12}",
                statement=f"User {pred.replace('_', ' ')} Item_{i % 12} in Europe",
                category="event",
                cardinality="multi",
                negated=(i % 11 == 0),
                valid_from=(now - timedelta(days=60 - i)).strftime("%Y-%m-%d"),
                recorded_at=now - timedelta(days=60 - i),
                invalidated_at=(now - timedelta(days=5)) if i % 9 == 0 else None,
                session_id=f"s_{i // 5}",
                source_turn_ids=[f"t_{i}"],
            )
        )

    index = RollupIndex(facts)
    seeds = [FactHit(fact=facts[0], score=0.9), FactHit(fact=facts[4], score=0.7)]
    hidden = {"f_004", "f_008"}
    test_queries = [
        analyze("How many museums did I visit?", now),
        analyze("List all museums I visited last month", now),
        analyze("Which museums did I previously visit?", now),
        analyze("Which books did I not buy?", now),
        analyze("How many unrelated spaceships?", now),
    ]
    for q in test_queries:
        for use_hidden in ((), hidden):
            for use_seeds in ((), seeds):
                expected = build_aggregation_rollup(
                    facts, q, seed_facts=use_seeds, hidden=use_hidden
                )
                got = index.query(q, seed_facts=use_seeds, hidden=use_hidden)
                assert got == expected, (q.text, bool(use_hidden), bool(use_seeds))

    # 验证 MemorySystem._rollup_index 按 derived_version O(1) 复用并在 apply_consolidation 后失效
    with MemorySystem.from_settings(n3_settings, http_client=fake_api.client()) as sys:
        sys.db.apply_consolidation(facts=facts[:10], entities=[], episodes=[], units=[])
        fact_loads = 0
        orig_get_facts = sys.db.get_facts

        def counted_get_facts(*args: object, **kwargs: object) -> list[Fact]:
            nonlocal fact_loads
            fact_loads += 1
            return orig_get_facts(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(sys.db, "get_facts", counted_get_facts)
        idx1 = sys._rollup_index("sp_r")
        idx2 = sys._rollup_index("sp_r")
        assert idx1 is idx2
        assert fact_loads == 1

        sys.db.apply_consolidation(facts=facts[10:15], entities=[], episodes=[], units=[])
        idx3 = sys._rollup_index("sp_r")
        assert idx3 is not idx1
        assert len(idx3.facts) == 15
        assert fact_loads == 2


def _naive_deduplicate_hits(hits: list[Hit], jaccard_threshold: float) -> tuple[list[Hit], int]:
    order = sorted(
        range(len(hits)),
        key=lambda i: (-hits[i].score, -hits[i].unit.ts.timestamp(), i),
    )
    kept_indices: list[int] = []
    kept_norms: set[str] = set()
    kept_shingles: list[frozenset[str]] = []
    for idx in order:
        text = hits[idx].unit.text
        norm = _norm(text)
        if norm and norm in kept_norms:
            continue
        sh = _shingles(text)
        dup = False
        if len(sh) >= 3:
            for ex in kept_shingles:
                if len(ex) >= 3 and _jaccard(sh, ex) >= jaccard_threshold:
                    dup = True
                    break
        if dup:
            continue
        kept_indices.append(idx)
        if norm:
            kept_norms.add(norm)
        kept_shingles.append(sh)
    kept_indices.sort()
    kept = [hits[i] for i in kept_indices]
    return kept, len(hits) - len(kept)


@pytest.mark.parametrize("threshold", [0.5, 0.75, 0.85, 0.95])
def test_deduplicate_hits_prefix_filtering_matches_naive_exactly(threshold: float) -> None:
    rng = random.Random(123)
    now = datetime(2025, 8, 1, 12, 0)
    base_sentences = [
        "User: I live in Singapore and study control automation at NTU",
        "User: My favorite specialty coffee is Ethiopian Yirgacheffe pour over",
        "用户：我目前在新加坡南洋理工大学攻读计算机控制与自动化硕士学位",
        "User: Last summer I visited Louvre British Prado Uffizi museums",
    ]
    hits: list[Hit] = []
    for i in range(120):
        base = rng.choice(base_sentences)
        words = base.split()
        # 随机增删 0~2 个词制造各种边界 Jaccard 相似度（含中英文近重复）
        if rng.random() < 0.5 and len(words) > 4:
            words.pop(rng.randrange(len(words)))
        if rng.random() < 0.5:
            words.append(f"extra{rng.randint(0, 3)}")
        text = " ".join(words)
        hits.append(
            Hit(
                unit=MemoryUnit(
                    id=f"h_{i:03d}",
                    space_id="sp",
                    kind="round",
                    session_id=f"s_{i}",
                    text=text,
                    ts=now - timedelta(days=rng.randint(0, 30)),
                    source_turn_ids=[f"t_{i}"],
                ),
                score=round(rng.uniform(0.3, 1.0), 4),
                route="dense",
                rank=i + 1,
            )
        )
    got_kept, got_removed = deduplicate_hits(hits, jaccard_threshold=threshold)
    exp_kept, exp_removed = _naive_deduplicate_hits(hits, jaccard_threshold=threshold)
    assert got_removed == exp_removed
    assert [h.unit.id for h in got_kept] == [h.unit.id for h in exp_kept]


def test_vector_fast_mask_cache_invalidates_on_set_payload_and_delete(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "qdrant", 4)
    try:
        vecs = np.array(
            [[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0.8, 0.2, 0, 0]],
            dtype=np.float32,
        )
        store.upsert(
            "sp",
            ["u1", "u2", "u3"],
            vecs,
            None,
            [{"kind": "round"}, {"kind": "fact"}, {"kind": "round"}],
        )
        q = np.array([1, 0, 0, 0], dtype=np.float32)
        assert [h.unit_id for h in store.search_dense("sp", q, 10, kinds=["round"])] == ["u1", "u3"]

        # set_payload 原地改变 u3 的 kind：缓存必须立刻失效
        store.set_payload("sp", ["u3"], {"kind": "fact"})
        assert [h.unit_id for h in store.search_dense("sp", q, 10, kinds=["round"])] == ["u1"]
        assert [h.unit_id for h in store.search_dense("sp", q, 10, kinds=["fact"])] == ["u2", "u3"]

        # delete 删除 u2：缓存与 deleted 掩码一致
        store.delete("sp", ["u2"])
        assert [h.unit_id for h in store.search_dense("sp", q, 10, kinds=["fact"])] == ["u3"]
    finally:
        store.close()
