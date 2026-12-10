"""v0.16 热路径性能与缓存一致性测试：

覆盖：
1. MemoryGraph `_AliasMatcher` 与正则逐字等价（含长短别名重叠、标点、汉字边界、非词首与 ß）；
2. L2Retriever `_graph` 按 `graph_version` 缓存（命中跳过建图、同数量就地更新失效、跨连接失效）；
3. Probe `_entity_hits` 与 `memory()`（`space_stats`）按版本缓存与失效；
4. expiry `expired_ids` 按 `(space_version, [prev_cutoff, next_cutoff))` 缓存与时间推进/回退失效；
5. VectorStore `_local_dense_vectors` 与上游 `retrieve` 逐位一致（含删除与缺失 ID）；
6. EntityState 连续向量缓冲区与 `EntityResolver._similar` 等价性（含扩容、类型升级与阈值截断）。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from cuemem.core.models import Entity, Fact, MediaItem, MemoryUnit, Turn, TurnMeta
from cuemem.expiry import expired_ids
from cuemem.read.graph import GraphConfig, MemoryGraph, _alias_pattern, _AliasMatcher
from cuemem.read.l2 import L2Retriever
from cuemem.read.probe import Probe
from cuemem.store.sqlite import MemoryDB
from cuemem.store.vector import VectorStore
from cuemem.write.entities import EntityResolver, EntityState

BASE = datetime(2025, 6, 1, 12, 0, 0)


# ---------- 1. MemoryGraph _AliasMatcher & PPR ----------


def test_alias_matcher_matches_regex_across_edge_cases() -> None:
    aliases = {
        "linda woo": "e1",
        "linda": "e2",
        "c++ club": "e3",
        "c++": "e4",
        "dr. who": "e5",
        "a.b": "e6",
        "new york": "e7",
        "york city": "e8",
        "林晓明": "e9",
        "小林子": "e10",
    }
    matcher = _AliasMatcher(aliases)
    pattern = _alias_pattern(aliases)
    assert pattern is not None

    samples = [
        "I met Linda Woo and Linda at the C++ Club yesterday.",
        "c++x is not c++ but C++ works; Dr. Who visited a.b and axb.",
        "She moved to New York City last summer.",
        "问问 林晓明 和小林子吧",
        "Check Straße with Linda Woo in Germany.",
        "Nothing matches here at all.",
    ]
    for text in samples:
        expected = {m.casefold() for m in pattern.findall(text)}
        assert matcher.find(text) == expected, f"mismatch on {text!r}"

    # 含非 \w 开头别名（如 "(ok)"）时自动走正则回退，结果同样一致
    with_punct = {**aliases, "(ok)": "e11"}
    matcher_p = _AliasMatcher(with_punct)
    pattern_p = _alias_pattern(with_punct)
    assert pattern_p is not None
    sample_p = "Say (ok) to Linda Woo and a.b!"
    assert matcher_p.find(sample_p) == {m.casefold() for m in pattern_p.findall(sample_p)}


def test_memory_graph_build_and_cached_ppr_with_dangling_nodes(tmp_path: Path) -> None:
    db = MemoryDB(tmp_path / "memory.sqlite")
    vectors = VectorStore(None, dim=8)
    space = "g1"

    e1 = Entity(
        id="e1",
        space_id=space,
        name="Linda Woo",
        type="person",
        aliases=["Linda"],
        first_seen=BASE,
        last_seen=BASE,
    )
    e2 = Entity(
        id="e2",
        space_id=space,
        name="Kyoto",
        type="place",
        aliases=[],
        first_seen=BASE,
        last_seen=BASE,
    )
    r1 = MemoryUnit(
        id="r1",
        space_id=space,
        kind="round",
        session_id="s1",
        text="User: Linda Woo went to Kyoto.",
        ts=BASE,
        source_turn_ids=["t1"],
    )
    r_isolated = MemoryUnit(
        id="r_iso",
        space_id=space,
        kind="round",
        session_id="s2",
        text="User: Just saying hello with no entities.",
        ts=BASE + timedelta(hours=1),
        source_turn_ids=["t2"],
    )
    f1 = Fact(
        id="f1",
        space_id=space,
        subject_id="e1",
        subject="Linda Woo",
        predicate="visited",
        object="Kyoto",
        statement="Linda Woo visited Kyoto",
        category="event",
        cardinality="multi",
        recorded_at=BASE,
        importance=3,
        entity_ids=["e2"],
        session_id="s1",
        source_turn_ids=["t1"],
    )
    f2 = Fact(
        id="f2",
        space_id=space,
        subject_id="e1",
        subject="Linda Woo",
        predicate="enjoyed",
        object="Kyoto temples",
        statement="Linda Woo enjoyed Kyoto temples",
        category="event",
        cardinality="multi",
        recorded_at=BASE + timedelta(minutes=5),
        importance=3,
        entity_ids=["e2"],
        session_id="s1",
        source_turn_ids=["t1"],
    )
    db.add_units([r1, r_isolated])
    db.apply_consolidation(facts=[f1, f2], entities=[e1, e2], episodes=[], units=[])

    # 两条高度相近的事实向量 -> 应建立 fact_fact 边
    v1 = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    v2 = np.array([0.99, 0.14, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    v2 /= np.linalg.norm(v2)
    vectors.upsert(
        space,
        ["f1", "f2"],
        np.vstack([v1, v2]),
        None,
        [{"kind": "fact", "ts": BASE.timestamp()}, {"kind": "fact", "ts": BASE.timestamp()}],
    )

    cfg = GraphConfig()
    graph = MemoryGraph.build(db, vectors, space, cfg)
    assert graph.stats["fact_fact"] == 1
    assert graph.stats["entity_round"] == 2
    assert graph.link_entities(["Where did Linda Woo travel?"]) == pytest.approx(
        {"e1": 1.0 / np.log2(2 + 2)}
    )
    # 从孤立轮和连接节点各跑一遍 PPR，总和保持 1.0
    s_conn = graph.personalized_pagerank({"e1": 1.0}, cfg)
    assert sum(s_conn.values()) == pytest.approx(1.0)
    assert s_conn["r1"] > 0
    s_iso = graph.personalized_pagerank({"r_iso": 1.0}, cfg)
    assert s_iso == {"r_iso": pytest.approx(1.0)}


# ---------- 2. L2Retriever._graph 版本缓存与就地更新失效 ----------


def test_l2_graph_cache_invalidates_on_in_place_update_and_other_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.sqlite"
    db = MemoryDB(db_path)
    vectors = VectorStore(None, dim=4)
    space = "g2"

    def make_entity(name: str) -> Entity:
        return Entity(
            id="e1",
            space_id=space,
            name=name,
            type="person",
            first_seen=BASE,
            last_seen=BASE,
        )

    db.add_units(
        [
            MemoryUnit(
                id="r1",
                space_id=space,
                kind="round",
                session_id="s1",
                text="User: Met Alice and Bob.",
                ts=BASE,
                source_turn_ids=["t1"],
            )
        ]
    )
    db.apply_consolidation(facts=[], entities=[make_entity("Alice")], episodes=[], units=[])

    builds = 0
    orig_build = MemoryGraph.build

    def counting_build(
        cls: type[MemoryGraph], db_: MemoryDB, vec_: VectorStore, sp_: str, cfg_: GraphConfig
    ) -> MemoryGraph:
        nonlocal builds
        builds += 1
        return orig_build(db_, vec_, sp_, cfg_)

    monkeypatch.setattr(MemoryGraph, "build", classmethod(counting_build))

    l2 = L2Retriever(db, vectors, cast(Any, None), cast(Any, None), cast(Any, None))
    cfg = GraphConfig()

    g1 = l2._graph(space, cfg)
    g2 = l2._graph(space, cfg)
    assert g1 is g2
    assert builds == 1
    assert "alice" in g1.alias_to_entity

    # 同数量就地替换实体名（旧版 len 计数缓存会漏判，v0.16 的 graph_version 必须立刻失效）
    db.apply_consolidation(facts=[], entities=[make_entity("Bob")], episodes=[], units=[])
    g3 = l2._graph(space, cfg)
    assert g3 is not g1
    assert builds == 2
    assert "bob" in g3.alias_to_entity and "alice" not in g3.alias_to_entity

    # 另一个进程/连接提交写入 -> PRAGMA data_version 变化，同样立刻失效
    other = MemoryDB(db_path)
    try:
        other.apply_consolidation(facts=[], entities=[make_entity("Clara")], episodes=[], units=[])
    finally:
        other.close()
    g4 = l2._graph(space, cfg)
    assert g4 is not g3
    assert builds == 3
    assert "clara" in g4.alias_to_entity
    db.close()


# ---------- 3. Probe 缓存与失效 ----------


def test_probe_caches_entity_index_and_space_stats_with_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.sqlite"
    db = MemoryDB(db_path)
    space = "p1"
    db.add_session(space, "s1", BASE)
    db.add_turns(
        [Turn(id="t1", space_id=space, session_id="s1", idx=0, role="user", text="hi", ts=BASE)]
    )
    db.add_units(
        [
            MemoryUnit(
                id="r1",
                space_id=space,
                kind="round",
                session_id="s1",
                text="User: hi",
                ts=BASE,
                source_turn_ids=["t1"],
            )
        ]
    )
    db.apply_consolidation(
        facts=[],
        entities=[
            Entity(
                id="e1",
                space_id=space,
                name="Alice",
                type="person",
                aliases=["Dr. Alice"],
                first_seen=BASE,
                last_seen=BASE,
            )
        ],
        episodes=[],
        units=[],
    )

    entity_calls = 0
    stats_calls = 0
    orig_entity_names = db.entity_names
    orig_space_stats = db.space_stats

    def wrapped_names(sp: str) -> list[tuple[str, list[str]]]:
        nonlocal entity_calls
        entity_calls += 1
        return orig_entity_names(sp)

    def wrapped_stats(sp: str) -> dict[str, int]:
        nonlocal stats_calls
        stats_calls += 1
        return orig_space_stats(sp)

    monkeypatch.setattr(db, "entity_names", wrapped_names)
    monkeypatch.setattr(db, "space_stats", wrapped_stats)

    probe = Probe(db, cast(Any, None))
    assert probe._entity_hits(space, "Where is Dr. Alice?") == 1
    assert probe._entity_hits(space, "Did Alice call?") == 1
    assert entity_calls == 1

    m1 = probe.memory(space)
    m2 = probe.memory(space)
    assert m1 == m2
    assert stats_calls == 1

    # 写入新实体与新图片后，两份缓存必须同步失效
    db.apply_consolidation(
        facts=[],
        entities=[
            Entity(
                id="e2",
                space_id=space,
                name="Bob",
                type="person",
                first_seen=BASE,
                last_seen=BASE,
            )
        ],
        episodes=[],
        units=[],
    )
    db.add_media(
        [
            MediaItem(
                id="img1",
                space_id=space,
                sha256="abc",
                path="/tmp/a.png",
                source_turn_id="t1",
                ts=BASE,
            )
        ]
    )
    assert probe._entity_hits(space, "Alice and Bob") == 2
    assert entity_calls == 2
    m3 = probe.memory(space)
    assert m3["m_media"] > m1["m_media"]
    assert stats_calls == 2
    db.close()


# ---------- 4. expiry.expired_ids 版本 + 时间窗口缓存 ----------


def test_expired_ids_cache_respects_time_window_and_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "memory.sqlite"
    db = MemoryDB(db_path)
    space = "exp1"

    t_past = BASE - timedelta(days=1)
    t_future = BASE + timedelta(days=5)
    db.add_session(space, "s1", BASE)
    db.add_turns(
        [
            Turn(id="t1", space_id=space, session_id="s1", idx=0, role="user", text="old", ts=BASE),
            Turn(
                id="t2",
                space_id=space,
                session_id="s1",
                idx=1,
                role="user",
                text="later",
                ts=BASE,
            ),
        ],
        meta={
            "t1": TurnMeta(expires_at=t_past.isoformat()),
            "t2": TurnMeta(expires_at=t_future.isoformat()),
        },
    )
    db.add_units(
        [
            MemoryUnit(
                id="u1",
                space_id=space,
                kind="round",
                session_id="s1",
                text="old",
                ts=BASE,
                source_turn_ids=["t1"],
            ),
            MemoryUnit(
                id="u2",
                space_id=space,
                kind="round",
                session_id="s1",
                text="later",
                ts=BASE,
                source_turn_ids=["t2"],
            ),
        ]
    )

    scans = 0
    orig_expiring = db.expiring_turns

    def counting_expiring(sp: str) -> dict[str, str]:
        nonlocal scans
        scans += 1
        return orig_expiring(sp)

    monkeypatch.setattr(db, "expiring_turns", counting_expiring)

    # 窗口 [t_past, t_future) 内反复查询直接命中缓存
    assert expired_ids(db, space, BASE) == frozenset({"u1"})
    assert expired_ids(db, space, BASE + timedelta(days=2)) == frozenset({"u1"})
    assert scans == 1

    # 跨过 next_cutoff（t_future）：立刻失效并包含 u2
    assert expired_ids(db, space, t_future + timedelta(seconds=1)) == frozenset({"u1", "u2"})
    assert scans == 2

    # 时间倒回 prev_cutoff（t_past）之前：立刻失效并返回空集合
    assert expired_ids(db, space, t_past - timedelta(seconds=1)) == frozenset()
    assert scans == 3

    # 写入新单元（space_version 变化）同样立刻失效
    db.add_units(
        [
            MemoryUnit(
                id="u3",
                space_id=space,
                kind="round",
                session_id="s1",
                text="old copy",
                ts=BASE,
                source_turn_ids=["t1"],
            )
        ]
    )
    assert expired_ids(db, space, BASE) == frozenset({"u1", "u3"})
    assert scans == 4

    # 跨进程写入（PRAGMA data_version 变化）同样立刻失效
    other = MemoryDB(db_path)
    try:
        other.add_units(
            [
                MemoryUnit(
                    id="u4",
                    space_id=space,
                    kind="round",
                    session_id="s1",
                    text="cross proc",
                    ts=BASE,
                    source_turn_ids=["t1"],
                )
            ]
        )
    finally:
        other.close()
    assert expired_ids(db, space, BASE) == frozenset({"u1", "u3", "u4"})
    assert scans == 5
    db.close()


# ---------- 5. VectorStore._local_dense_vectors 逐位等价 ----------


def test_local_dense_vectors_matches_qdrant_retrieve(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = VectorStore(None, dim=8)
    space = "vec1"
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((10, 8)).astype(np.float32)
    ids = [f"u{i}" for i in range(10)]
    vectors.upsert(space, ids, arr, None, [{"kind": "fact", "ts": float(i)} for i in range(10)])
    vectors.delete(space, ["u2", "u7"])

    query = ["u0", "u2", "u5", "u7", "u9", "missing"]
    fast = vectors.dense_vectors(space, query)

    monkeypatch.setattr(vectors, "_local_dense_vectors", lambda *_a, **_k: None)
    upstream = vectors.dense_vectors(space, query)

    assert set(fast) == set(upstream) == {"u0", "u5", "u9"}
    for uid in fast:
        np.testing.assert_allclose(fast[uid], upstream[uid], rtol=0.0, atol=0.0)


# ---------- 6. EntityState 向量缓存与 _similar 等价性 ----------


def test_entity_state_vector_matrix_and_similar_equivalence() -> None:
    rng = np.random.default_rng(123)
    state = EntityState(space_id="s")
    # 超过初始容量 32，验证翻倍扩容与类型升级（other -> person）及外部写 state.vectors 的同步
    for i in range(50):
        etype = "other" if i % 5 == 0 else ("person" if i % 2 == 0 else "place")
        ent = Entity(
            id=f"e{i}",
            space_id="s",
            name=f"Name{i}",
            type=cast(Any, etype),
            first_seen=BASE,
            last_seen=BASE,
        )
        vec = rng.standard_normal(16).astype(np.float32)
        vec /= np.linalg.norm(vec)
        state.add(ent, vec)

    # 覆盖 e0 类型从 other -> place，并覆盖其向量
    promoted = state.entities["e0"].model_copy(update={"type": "place"})
    new_vec = rng.standard_normal(16).astype(np.float32)
    new_vec /= np.linalg.norm(new_vec)
    state.add(promoted, new_vec)

    q = state.vectors["e4"].copy()
    resolver = EntityResolver(cast(Any, None))
    got_full = resolver._similar(state, "person", q)
    got_filtered = resolver._similar(state, "person", q, min_score=0.5, limit=3)

    # 暴力参考
    compat = [
        (eid, float(state.vectors[eid] @ q))
        for eid, ent in state.entities.items()
        if eid in state.vectors and (ent.type == "person" or ent.type == "other")
    ]
    compat.sort(key=lambda item: -item[1])
    assert [eid for eid, _ in got_full] == [eid for eid, _ in compat]
    assert [eid for eid, _ in got_filtered] == [eid for eid, score in compat if score >= 0.5][:3]
    # 外部直接删除向量也能自动重建同步
    del state.vectors["e4"]
    got_after = resolver._similar(state, "person", q)
    assert all(eid != "e4" for eid, _ in got_after)
    assert len(got_after) == len(compat) - 1
