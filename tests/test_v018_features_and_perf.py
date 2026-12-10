"""v0.18 新能力与性能优化验证：

1. SQLite 零校验直构读路径与标准 Pydantic 构造逐字段等价；
2. BM25 混合 NumPy 向量化检索与原生参考实现在单/多词、中英文及边界平局下逐位等价；
3. ResponseCache 内存 L1 LRU：隔离拷贝、recording() 命中记录与跨连接失效；
4. 实体 1-hop / 2-hop 关系图谱探索（explore_entity_relations / related_entities）；
5. 多查询批量召回（retrieve_many）：N 次查询合并为 1 次批量向量化，结果一致；
6. 按语义类别分组的结构化用户画像（build_structured_profile / structured_profile）。
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from cuemem.config import Settings
from cuemem.core.models import (
    Conversation,
    Entity,
    Episode,
    Fact,
    MediaItem,
    MemoryUnit,
    SessionIn,
    Turn,
    TurnIn,
    TurnMeta,
)
from cuemem.embed.base import EmbeddingBatch, EmbedKind, TextEmbedder
from cuemem.llm.cache import ResponseCache
from cuemem.memory import MemorySystem
from cuemem.read.bm25 import BM25, tokenize
from cuemem.read.l1 import L1Config
from cuemem.read.relations import explore_entity_relations, format_relations
from cuemem.store.sqlite import MemoryDB
from cuemem.write.profile import build_structured_profile


def _make_system(tmp_path: Path) -> MemorySystem:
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
        }
    )
    return MemorySystem.from_settings(settings)


class _CountingEmbedder(TextEmbedder):
    def __init__(self, inner: TextEmbedder) -> None:
        self._inner = inner
        self.calls: list[tuple[list[str], EmbedKind]] = []

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def supports_sparse(self) -> bool:
        return self._inner.supports_sparse

    def embed(self, texts: Sequence[str], kind: EmbedKind = "document") -> EmbeddingBatch:
        batch_list = list(texts)
        self.calls.append((batch_list, kind))
        return self._inner.embed(batch_list, kind)


def test_sqlite_fast_row_construction_matches_pydantic_exactly(tmp_path: Path) -> None:
    base = datetime(2026, 2, 1, 10, 0, 0)
    db = MemoryDB(tmp_path / "parity.db")
    try:
        turn = Turn(
            id="t1",
            space_id="sp",
            session_id="s1",
            idx=0,
            role="user",
            text="hello",
            ts=base,
            media_ids=[],
            speaker="Alice",
        )
        turn2 = Turn(
            id="t2",
            space_id="sp",
            session_id="s1",
            idx=1,
            role="assistant",
            text="hi",
            ts=base + timedelta(seconds=5),
            media_ids=["m1"],
            speaker=None,
        )
        db.add_turns([turn, turn2])

        unit = MemoryUnit(
            id="u1",
            space_id="sp",
            kind="round",
            session_id="s1",
            text="User: hello\nAssistant: hi",
            ts=base,
            source_turn_ids=["t1", "t2"],
            meta={},
        )
        ent = Entity(
            id="e1",
            space_id="sp",
            name="Alice",
            type="person",
            aliases=["Ally"],
            description="Engineer",
            first_seen=base,
            last_seen=base + timedelta(days=1),
            mentions=3,
        )
        fact = Fact(
            id="f1",
            space_id="sp",
            subject_id="e1",
            subject="Alice",
            predicate="lives_in",
            object="Singapore",
            statement="Alice lives in Singapore.",
            category="attribute",
            cardinality="single",
            negated=False,
            valid_from="2025-08",
            valid_to=None,
            recorded_at=base,
            invalidated_at=None,
            superseded_by=None,
            supersede_reason=None,
            importance=5,
            entity_ids=["e1"],
            session_id="s1",
            source_turn_ids=["t1"],
        )
        ep = Episode(
            id="ep1",
            space_id="sp",
            session_id="s1",
            start_ts=base,
            end_ts=base + timedelta(minutes=1),
            summary="Intro",
            turn_ids=["t1", "t2"],
        )
        db.apply_consolidation(facts=[fact], entities=[ent], episodes=[ep], units=[unit])

        media = MediaItem(
            id="m1",
            space_id="sp",
            sha256="abc123",
            path="/tmp/a.png",
            caption="cup of coffee",
            ocr_text="",
            tags=["coffee"],
            entity_ids=[],
            source_turn_id="t1",
            ts=base,
            caption_iso="coffee",
            width=640,
            height=480,
        )
        db.add_media([media])

        got_turns = db.get_turns("sp")
        assert got_turns == [turn, turn2]
        assert got_turns[0].model_dump() == turn.model_dump()
        assert got_turns[0].model_dump_json() == turn.model_dump_json()

        got_units = db.list_units("sp")
        assert got_units == [unit]
        assert got_units[0].model_dump() == unit.model_dump()

        got_ents = db.get_entities("sp")
        assert got_ents == [ent]
        assert got_ents[0].descriptor == ent.descriptor

        got_facts = db.get_facts("sp")
        assert got_facts == [fact]
        assert got_facts[0].is_current is True
        assert got_facts[0].model_dump_json() == fact.model_dump_json()

        # Mutating one returned instance must not share __pydantic_fields_set__ with another
        got_facts_2 = db.get_facts("sp")
        got_facts[0].importance = 1
        assert got_facts_2[0].importance == 5
        assert got_facts[0].__pydantic_fields_set__ is not got_facts_2[0].__pydantic_fields_set__

        got_eps = db.get_episodes("sp")
        assert got_eps == [ep]

        got_media = db.get_media("sp")
        assert got_media == [media]
    finally:
        db.close()


def _naive_bm25_search(docs: list[str], query: str, k: int) -> list[tuple[int, float]]:
    n = len(docs)
    counters = [Counter(tokenize(d)) for d in docs]
    lengths = [sum(c.values()) for c in counters]
    avg_len = (sum(lengths) / n) if n else 0.0
    freq: Counter[str] = Counter()
    for c in counters:
        freq.update(c.keys())
    idf = {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in freq.items()}
    q_terms = list(dict.fromkeys(tokenize(query)))
    scored: list[tuple[int, float]] = []
    for i, c in enumerate(counters):
        s = 0.0
        norm = 1.2 * (0.25 + 0.75 * lengths[i] / (avg_len or 1.0))
        for t in q_terms:
            tf = c.get(t, 0)
            if tf and t in idf:
                s += idf[t] * tf * 2.2 / (tf + norm)
        if s > 0.0:
            scored.append((i, s))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:k]


def test_bm25_vectorized_search_matches_naive_on_dense_sparse_and_ties() -> None:
    # Build >60 docs so common terms cross _DENSE_POSTING_MIN=32, including exact tie groups
    docs: list[str] = []
    for _ in range(50):
        docs.append("User: marathon espresso session\nAssistant: daily coffee log")
    for i in range(20):
        docs.append(f"User: 新加坡南洋理工大学向量检索与记忆系统 第{i % 5}轮\nAssistant: 明白。")
    docs.append("rarekeyword uniqueitem 42.5")

    index = BM25(docs)
    for query in [
        "marathon",  # single dense term with 50 exact ties
        "marathon espresso",  # multi dense terms with 50 exact ties
        "rarekeyword",  # single sparse term
        "marathon rarekeyword",  # mixed dense + sparse terms
        "南洋理工大学 向量检索",  # CJK bigrams + ties
        "nonexistent_xyz",
    ]:
        for k in (1, 5, 15, 60):
            got = index.search(query, k)
            expected = _naive_bm25_search(docs, query, k)
            assert [idx for idx, _ in got] == [idx for idx, _ in expected], (query, k)
            for (_, s_got), (_, s_exp) in zip(got, expected, strict=True):
                assert s_got == pytest.approx(s_exp, rel=1e-12, abs=1e-12)


def test_response_cache_l1_lru_isolation_recording_and_invalidation(tmp_path: Path) -> None:
    db_path = tmp_path / "llm.db"
    c1 = ResponseCache(db_path)
    c2 = ResponseCache(db_path)
    try:
        c1.put("k1", "m", {"content": "hello", "nested": {"items": [1, 2]}}, scope="s1")
        c1.put("k2", "m", {"content": "world"}, scope="s1")

        # 1. Mutation isolation on memory L1 cache hit
        first = c1.get("k1")
        assert first is not None
        first["nested"]["items"].append(999)
        second = c1.get("k1")
        assert second is not None
        assert second["nested"]["items"] == [1, 2]

        # 2. recording() captures keys even when served from memory L1 cache
        with c1.recording() as hits:
            assert c1.get("k1") is not None
        assert hits == {"k1"}

        # 3. settle() evicts unkept keys from L1 cache as well as SQLite
        c1.hold("s1")
        deleted = c1.settle("s1", kept={"k1"})
        assert deleted == 1
        assert c1.get("k2") is None
        assert c1.get("k1") is not None

        # 4. Cross-connection delete_scope invalidates c1's L1 cache via PRAGMA data_version
        assert c2.delete_scope("s1") == 1
        assert c1.get("k1") is None
    finally:
        c1.close()
        c2.close()


def test_entity_relations_1hop_2hop_aliases_and_expiry(tmp_path: Path) -> None:
    base = datetime(2026, 3, 1, 10, 0, 0)
    system = _make_system(tmp_path)
    try:
        sp = "rel-space"
        # Add turns (t_exp has an already-expired timestamp)
        t_live = Turn(
            id="t_live", space_id=sp, session_id="s1", idx=0, role="user", text="live", ts=base
        )
        t_exp = Turn(
            id="t_exp", space_id=sp, session_id="s2", idx=0, role="user", text="exp", ts=base
        )
        system.db.add_turns(
            [t_live, t_exp],
            meta={"t_exp": TurnMeta(expires_at="2025-01-01")},
        )
        alice = Entity(
            id="e_alice",
            space_id=sp,
            name="Alice",
            type="person",
            aliases=["Ally"],
            first_seen=base,
            last_seen=base,
            mentions=5,
        )
        acme = Entity(
            id="e_acme",
            space_id=sp,
            name="Acme Labs",
            type="organization",
            aliases=["Acme"],
            first_seen=base,
            last_seen=base,
            mentions=4,
        )
        bob = Entity(
            id="e_bob",
            space_id=sp,
            name="Bob",
            type="person",
            aliases=[],
            first_seen=base,
            last_seen=base,
            mentions=3,
        )
        secret_co = Entity(
            id="e_secret",
            space_id=sp,
            name="SecretCorp",
            type="organization",
            aliases=[],
            first_seen=base,
            last_seen=base,
            mentions=1,
        )
        old_city = Entity(
            id="e_old",
            space_id=sp,
            name="Boston",
            type="place",
            aliases=[],
            first_seen=base,
            last_seen=base,
            mentions=1,
        )
        facts = [
            Fact(
                id="f_work",
                space_id=sp,
                subject_id="e_alice",
                subject="Alice",
                predicate="works_at",
                object="Acme Labs",
                statement="Alice works at Acme Labs.",
                category="attribute",
                importance=5,
                recorded_at=base,
                entity_ids=["e_alice", "e_acme"],
                session_id="s1",
                source_turn_ids=["t_live"],
            ),
            # Fact connecting Bob to Acme via object name resolution alone
            Fact(
                id="f_bob",
                space_id=sp,
                subject_id="e_bob",
                subject="Bob",
                predicate="leads_team_at",
                object="Acme",
                statement="Bob leads a team at Acme.",
                category="attribute",
                importance=4,
                recorded_at=base + timedelta(days=1),
                entity_ids=["e_bob"],
                session_id="s1",
                source_turn_ids=["t_live"],
            ),
            # Historical superseded fact
            Fact(
                id="f_old_city",
                space_id=sp,
                subject_id="e_alice",
                subject="Alice",
                predicate="lived_in",
                object="Boston",
                statement="Alice used to live in Boston.",
                category="attribute",
                importance=3,
                recorded_at=base - timedelta(days=30),
                invalidated_at=base - timedelta(days=5),
                superseded_by="f_work",
                supersede_reason="changed",
                entity_ids=["e_alice", "e_old"],
                session_id="s1",
                source_turn_ids=["t_live"],
            ),
            # Expired fact linking Alice to SecretCorp
            Fact(
                id="f_exp",
                space_id=sp,
                subject_id="e_alice",
                subject="Alice",
                predicate="interviewed_at",
                object="SecretCorp",
                statement="Alice interviewed at SecretCorp.",
                category="event",
                importance=4,
                recorded_at=base,
                entity_ids=["e_alice", "e_secret"],
                session_id="s2",
                source_turn_ids=["t_exp"],
            ),
        ]
        system.db.apply_consolidation(
            facts=facts,
            entities=[alice, acme, bob, secret_co, old_city],
            episodes=[],
            units=[],
        )

        # Resolve by alias "ally", 2-hop, hiding expired facts
        hood = system.related_entities(sp, "ally", max_hops=2, hide_expired=True, at=base)
        assert hood.entity is not None
        assert hood.entity.id == "e_alice"
        by_name = {n.entity.name: n for n in hood.neighbors}
        assert "SecretCorp" not in by_name, "expired fact must be hidden"
        assert by_name["Acme Labs"].hops == 1
        assert by_name["Acme Labs"].predicates == ("works_at",)
        assert by_name["Boston"].hops == 1
        assert by_name["Boston"].historical_fact_count == 1
        assert by_name["Bob"].hops == 2
        assert by_name["Bob"].via == ("Acme Labs",)

        # current_only=True excludes Boston (superseded)
        cur_only = explore_entity_relations(
            system.db, sp, "Alice", max_hops=1, current_only=True, hidden_ids={"f_exp"}
        )
        assert [n.entity.name for n in cur_only.neighbors] == ["Acme Labs"]

        rendered = format_relations(hood)
        assert "Relations for Alice [person] (aliases: Ally)" in rendered
        assert "[2-hop via Acme Labs] Bob" in rendered
    finally:
        system.close()


def test_retrieve_many_batches_embeddings_and_matches_single_retrieve(tmp_path: Path) -> None:
    system = _make_system(tmp_path)
    counting = _CountingEmbedder(system.embedder)
    system.embedder = counting
    system.l1.embedder = counting
    try:
        sp = "batch-space"
        base = datetime(2026, 4, 1, 9, 0, 0)
        sessions = [
            SessionIn(
                session_id="s1",
                started_at=base,
                turns=[
                    TurnIn(role="user", text="I love pour-over Ethiopian coffee every morning."),
                    TurnIn(role="assistant", text="Great choice!"),
                ],
            ),
            SessionIn(
                session_id="s2",
                started_at=base + timedelta(days=1),
                turns=[
                    TurnIn(role="user", text="My marathon PB is 3 hours 40 minutes in Tokyo."),
                    TurnIn(role="assistant", text="Congrats on the marathon PB!"),
                ],
            ),
            SessionIn(
                session_id="s3",
                started_at=base + timedelta(days=2),
                turns=[
                    TurnIn(role="user", text="I use Neovim and Rust for systems programming."),
                    TurnIn(role="assistant", text="Nice toolchain!"),
                ],
            ),
        ]
        system.ingest(Conversation(space_id=sp, sessions=sessions))

        cfg = L1Config(k=3, sparse="bm25")
        queries = [
            "What coffee do I drink?",
            "What is my marathon PB?",
            "What editor do I use?",
            "What coffee do I drink?",  # duplicate query deduplicated in batch embed
        ]
        counting.calls.clear()
        batched = system.retrieve_many(sp, queries, question_time=base, mode="l1", l1=cfg)
        assert len(batched) == 4
        assert len(counting.calls) == 1, f"expected 1 batched embed call, got {counting.calls}"
        assert counting.calls[0][0] == queries[:3]
        assert counting.calls[0][1] == "query"

        # Compare each batched result against individual retrieve()
        for q, got in zip(queries, batched, strict=True):
            single = system.retrieve(sp, q, question_time=base, mode="l1", l1=cfg)
            assert [h.unit.id for h in got.view.rounds] == [h.unit.id for h in single.view.rounds]
            assert [round(h.score, 9) for h in got.view.rounds] == [
                round(h.score, 9) for h in single.view.rounds
            ]

        # Empty list and L0 mode issue zero embed calls
        counting.calls.clear()
        assert system.retrieve_many(sp, []) == []
        l0_res = system.retrieve_many(sp, ["hi", "hello"], mode="l0")
        assert [r.level for r in l0_res] == ["l0", "l0"]
        assert counting.calls == []
    finally:
        system.close()


def test_structured_profile_groups_categories_dates_and_hides_expired(tmp_path: Path) -> None:
    base = datetime(2026, 5, 1, 12, 0, 0)
    system = _make_system(tmp_path)
    try:
        sp = "prof-space"
        t_live = Turn(id="t1", space_id=sp, session_id="s1", idx=0, role="user", text="a", ts=base)
        t_exp = Turn(id="t2", space_id=sp, session_id="s2", idx=0, role="user", text="b", ts=base)
        system.db.add_turns([t_live, t_exp], meta={"t2": TurnMeta(expires_at="2026-04-01")})

        user = Entity(
            id="e_u", space_id=sp, name="User", type="person", first_seen=base, last_seen=base
        )
        facts = [
            Fact(
                id="f_attr",
                space_id=sp,
                subject_id="e_u",
                subject="User",
                predicate="lives_in",
                object="Singapore",
                statement="User lives in Singapore.",
                category="attribute",
                valid_from="2025-08",
                importance=5,
                recorded_at=base,
                session_id="s1",
                source_turn_ids=["t1"],
            ),
            Fact(
                id="f_pref",
                space_id=sp,
                subject_id="e_u",
                subject="User",
                predicate="likes",
                object="oolong tea",
                statement="User prefers oolong tea.",
                category="preference",
                importance=4,
                recorded_at=base,
                session_id="s1",
                source_turn_ids=["t1"],
            ),
            Fact(
                id="f_plan",
                space_id=sp,
                subject_id="e_u",
                subject="User",
                predicate="plans_to",
                object="visit Kyoto",
                statement="User plans to visit Kyoto.",
                category="plan",
                valid_from="2026-11",
                valid_to="2026-12",
                importance=4,
                recorded_at=base,
                session_id="s1",
                source_turn_ids=["t1"],
            ),
            Fact(
                id="f_low",
                space_id=sp,
                subject_id="e_u",
                subject="User",
                predicate="ate",
                object="toast",
                statement="User ate toast.",
                category="event",
                importance=1,
                recorded_at=base,
                session_id="s1",
                source_turn_ids=["t1"],
            ),
            Fact(
                id="f_exp",
                space_id=sp,
                subject_id="e_u",
                subject="User",
                predicate="hotel_code",
                object="9999",
                statement="Temporary hotel code is 9999.",
                category="other",
                importance=5,
                recorded_at=base,
                session_id="s2",
                source_turn_ids=["t2"],
            ),
        ]
        system.db.apply_consolidation(facts=facts, entities=[user], episodes=[], units=[])

        prof = system.structured_profile(sp, min_importance=3, hide_expired=True, at=base)
        assert [s.category for s in prof.sections] == ["attribute", "preference", "plan"]
        assert "f_exp" not in prof.fact_ids
        assert "f_low" not in prof.fact_ids
        assert "### Attributes\n- [since 2025-08] User lives in Singapore." in prof.text
        assert "### Preferences\n- User prefers oolong tea." in prof.text
        assert "### Plans\n- [2026-11..2026-12] User plans to visit Kyoto." in prof.text

        # Tight max_chars budget keeps highest-importance fact first without exceeding budget
        tight = build_structured_profile(sp, facts[:3], max_chars=70, min_importance=3, now=base)
        assert tight.fact_ids == ("f_attr",)
        assert len(tight.text) <= 70
    finally:
        system.close()
