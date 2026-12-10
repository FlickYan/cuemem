"""L1 快速召回（不调用 LLM）：多粒度混合检索 + 时间感知 + 打分重排（设计文档 §6.4）。

一次查询向量化之后，所有步骤都在本地完成：

1. **多粒度、多路召回**：轮、事实、会话摘要三种单元，各走 dense 与 sparse 两路（sparse 可选
   text-embedding-v4 的词项权重或 BM25），每路取前 pool 条；
2. **加权 RRF 融合到"轮"**：轮自己的两路排名直接参与；事实的两路排名按"键—值"映射成它的来源轮
   （事实增强键，N3）；会话摘要给它所在会话的轮加一个会话先验；
3. **时间感知**：问题里有时间表达时（"两周前""上周六"），落在该区间的轮（或来源事实的事件时间
   落在区间内的轮）加分；问"最近 / 现在"时新的优先，问"第一次 / 最早"时旧的优先；
4. 按 token 预算从高分到低分装入轮（不设预算时取前 k 轮）；事实单独按两路 RRF 排序，
   沿版本链补齐。

各项权重在开发集上用纯检索指标（不调用 reader）调好，见 scripts/tune_l1.py。

图片（N6）：图片描述也是一种"键"，命中时把分数交给图片所在的轮（与事实增强键相同）；
可选一路"以文搜图"（问题与图片在同一个图文向量空间里比较）。图片按相关度排序，供回答时
挑几张原图"再看一眼"。
打分（candidates）与打包（pack_rounds）分开：L2 对多个子查询分别打分、融合后再打包（read/l2.py）。

exclude（N8）：Agent 的工作记忆（当前会话最近几轮）已经原样放在上下文里，检索时排除这些轮与其中的
图片，召回的名额留给上下文里没有的记忆。各路先取前 pool 条、再去掉它们（N8 是这样量的，不改）。

hidden（第七轮体检 P5）：过期的记忆（MemorySystem.retrieve 的 hide_expired）。与 exclude 不同，它们
在各路检索里就排除（向量库的过滤条件、BM25 多取几条再去掉），前 pool 条都是别的记忆：以前过期的
记忆照样占着名额，过期的近似说法一多，有效的记忆就挤不进候选。为空时请求与结果与以前完全相同。
"""

from __future__ import annotations

import re
import time
from collections import OrderedDict, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Literal

from cuemem.core.models import CoreMemory, Fact, FactHit, Hit, MediaItem, MemoryUnit
from cuemem.core.timeutil import partial_date_start
from cuemem.core.trace import span
from cuemem.embed.base import FloatArray, SparseVector, TextEmbedder
from cuemem.embed.multimodal import ImageEmbedder
from cuemem.read.bm25 import BM25
from cuemem.read.facts import choose_facts
from cuemem.read.query import QueryInfo, analyze
from cuemem.store.sqlite import MemoryDB
from cuemem.store.vector import VectorStore

SparseRoute = Literal["v4", "bm25", "none"]
KINDS = ("round", "fact", "summary")
_BM25_CACHE_MAX = 128  # 防止多租户场景下空间 BM25 缓存无限增长


@dataclass(frozen=True)
class L1Config:
    k: int = 10  # 放进上下文的轮数（设了 budget_tokens 时是上限）
    # 按 token 预算打包：按分数从高到低取轮，直到预算用完（至少 1 轮，最多 max_rounds 轮）。
    # 一"轮"的长度因数据集而异（LongMemEval 约 490 tokens，LoCoMo 的一句话约 40 tokens），
    # 固定条数会让不同数据集拿到的上下文量差十几倍；为空表示按条数（k）
    budget_tokens: int | None = 4000  # dev100 与 LoCoMo 上最稳的预算（D-029）
    max_rounds: int = 40
    fact_k: int = 10  # 放进上下文的事实条数（不含沿版本链补进来的）
    pool: int = 30  # 每一路召回的候选数
    # N5 复议后默认不用稀疏路（D-026 修订）：换用 qwen3.7 后 BM25 在 4k / 6k 预算下都降低召回，
    # 重排也救不回来；N4 的 B4 仍用 BM25（评测方法里显式指定）
    sparse: SparseRoute = "none"
    # modality：先在 dense、sparse 各自内部按分数把轮与事实键取最大值，再在两种模态之间做 RRF；
    # kind：轮、事实、摘要各自排名后全部做 RRF（对照用：丢掉分数大小，效果明显更差）
    fusion: Literal["modality", "kind"] = "modality"
    rrf_k: int = 60
    sparse_weight: float = 0.5  # modality 融合时 sparse 模态的权重（dev100 网格搜索）
    round_weight: float = 1.0  # 轮自己的排名在融合里的权重
    fact_weight: float = 1.0  # 事实增强键的权重
    summary_weight: float = 0.0  # 会话摘要给所在会话的先验（dev100 上有害，默认关闭）
    time_weight: float = 1.0  # 落在问题时间区间内的加分（以"某一路排第 1"的分数为单位）
    order_weight: float = 0.0  # 问"最近 / 最早"时按新旧加分（dev100 上有害，默认关闭）
    chain: bool = True  # 事实沿版本链补齐
    # 图片（N6）：用哪一种描述作检索键与证据——上下文感知（image）、孤立（image_iso），
    # 或不用描述（None：只把图片当作 "[image]" 占位，即纯文本记忆）
    image_kind: Literal["image", "image_iso"] | None = "image"
    image_weight: float = 1.0  # 图片描述键的权重
    # 以文搜图这一路在模态间 RRF 里的权重（0 = 不用）。MemLens dev100 上让关键图片所在轮的召回
    # 56% → 85%（D-036）；空间里没有图片时这一路自动跳过，不增加延迟与成本
    visual_weight: float = 0.5
    attach_images: int = 0  # 回答时附上几张原图（再感知）；0 = 只用描述


@dataclass
class L1Result:
    query: QueryInfo
    rounds: list[Hit]
    facts: list[FactHit]
    core: CoreMemory | None
    timings_ms: dict[str, float] = field(default_factory=dict)
    debug: dict[str, object] = field(default_factory=dict)
    media: dict[str, MediaItem] = field(default_factory=dict)  # 装入的轮里的图片
    attach: list[str] = field(default_factory=list)  # 要附上原图的图片 ID（按相关度）


@dataclass(frozen=True)
class RecallKey:
    """一次文本多路召回的全部输入。两次相同（索引期间没有变）时，各路结果也相同。"""

    text: str
    dtype: str  # dense 查询向量的类型与字节：逐位比较
    vector: bytes
    pool: int
    sparse: str  # 实际走的稀疏路：v4（有词项权重时）、bm25 或 none
    kinds: tuple[str, ...]  # 检索了哪几种单元
    exclude: frozenset[str]
    hidden: frozenset[str] = frozenset()  # 在检索里就排除的（过期的记忆，见模块说明）


@dataclass
class L1Candidates:
    """一次查询的全部候选（打包之前）：按分数排好的轮，以及事实的分数。"""

    query: QueryInfo
    ranked: list[tuple[str, float]]  # 轮 ID 与分数，从高到低
    round_units: dict[str, MemoryUnit]
    facts: dict[str, Fact]
    fact_score: dict[str, float]
    fact_rounds: dict[str, list[str]]  # 事实 → 来源轮
    timings_ms: dict[str, float] = field(default_factory=dict)
    debug: dict[str, object] = field(default_factory=dict)
    media_score: dict[str, float] = field(default_factory=dict)  # 图片 ID → 相关度（RRF 分）
    # 各路召回的原始结果（单元 ID 与分数，从高到低），键是（单元类型，模态）；探针从这里取分数分布
    routes: dict[tuple[str, str], list[tuple[str, float]]] = field(default_factory=dict)
    recall_key: RecallKey | None = None  # routes 里文本各路的输入（candidates 的 reuse 用）


class L1Retriever:
    def __init__(
        self,
        db: MemoryDB,
        vectors: VectorStore,
        embedder: TextEmbedder,
        *,
        image_embedder: ImageEmbedder | None = None,
    ) -> None:
        self.db = db
        self.vectors = vectors
        self.embedder = embedder
        self.image_embedder = image_embedder  # 以文搜图用；为空时没有这一路
        # BM25 倒排索引按 (space, kind) LRU 缓存（v0.15）：通过 db.units_version(space_id)
        # 在 O(1) 内校验版本（跳过全表读取、JSON 解析、Pydantic 构造与内容哈希），冷建时仅读
        # (id, text) 两列并限制最多缓存 _BM25_CACHE_MAX 项
        self._bm25: OrderedDict[tuple[str, str], tuple[tuple[int, ...], BM25, list[str]]] = (
            OrderedDict()
        )

    def search(
        self,
        space_id: str,
        question: str,
        question_time: datetime,
        cfg: L1Config,
        *,
        dense_vec: FloatArray | None = None,
        sparse_vec: SparseVector | None = None,
        exclude: Collection[str] = (),
        hidden: Collection[str] = (),
    ) -> L1Result:
        cands = self.candidates(
            space_id,
            question,
            question_time,
            cfg,
            dense_vec=dense_vec,
            sparse_vec=sparse_vec,
            exclude=exclude,
            hidden=hidden,
        )
        return self.pack(space_id, cands, cfg)

    def pack(self, space_id: str, cands: L1Candidates, cfg: L1Config) -> L1Result:
        """把一次打分的候选按预算装入。控制器先用探针看过候选、决定走 L1 时，直接接着打包。"""
        started = time.perf_counter()
        with span("pack", route="l1", budget=cfg.budget_tokens) as record:
            rounds = pack_rounds(cands.ranked, cands.round_units, cfg)
            facts = choose_facts(
                self.db,
                space_id,
                cands.facts,
                cands.fact_score,
                cfg.fact_k,
                current_only=False,
                chain=cfg.chain,
            )
            record["hits"] = [[h.unit.id, round(h.score, 5)] for h in rounds]
            record["facts"] = [[fh.fact.id, round(fh.score, 5)] for fh in facts]
            media, attach = collect_media(
                self.db, space_id, rounds, cands.media_score, cfg.attach_images
            )
            if attach:
                record["attach"] = attach
        timings = dict(cands.timings_ms)
        timings["total"] += (time.perf_counter() - started) * 1000
        return L1Result(
            query=cands.query,
            rounds=rounds,
            facts=facts,
            core=self.db.get_core_memory(space_id),
            timings_ms=timings,
            debug=cands.debug,
            media=media,
            attach=attach,
        )

    def candidates(
        self,
        space_id: str,
        question: str,
        question_time: datetime,
        cfg: L1Config,
        *,
        query: QueryInfo | None = None,
        dense_vec: FloatArray | None = None,
        sparse_vec: SparseVector | None = None,
        exclude: Collection[str] = (),
        hidden: Collection[str] = (),
        probe: bool = False,
        reuse: L1Candidates | None = None,
    ) -> L1Candidates:
        """一次查询的候选与分数（不打包）。

        query 可以传入改写过的问题分析（L2 用查询规划给出的时间区间替换规则解析的结果）；
        dense_vec / sparse_vec 是已经算好的查询向量（L2 或 retrieve_many 批量向量化）；
        exclude 是不参与检索的轮与图片的 ID（已经在上下文里的），各路取完前 pool 条再去掉；
        hidden 是过期的记忆，在各路检索里就排除（见模块说明）。

        probe：探针要看会话摘要这一路的分数（p_summary_*），summary_weight 为 0 时也检索摘要。
        其他时候权重为 0 就不检索：摘要只给所在会话的轮加 summary_weight × 先验，乘 0 不改分数。

        reuse：同一个问题之前的一次候选（探针的）。文本各路的输入（RecallKey：问题、逐位相同的
        查询向量、每路条数、稀疏路、排除的 ID）相同、这次要的几种单元它都检索过时，直接用它的
        各路结果，只按这次的问题分析与配置重新打分；以文搜图这一路照常向量化、检索。
        """
        timings: dict[str, float] = {}
        started = time.perf_counter()
        query = query or analyze(question, question_time)
        with span("retrieve", route="l1", k=cfg.k, sparse=cfg.sparse) as record:
            if dense_vec is None:
                batch = self.embedder.embed([question], "query")
                dense_vec = batch.dense[0]
                sparse_vec = batch.sparse[0] if batch.sparse is not None else None
            timings["embed"] = (time.perf_counter() - started) * 1000
            kinds = [*KINDS, cfg.image_kind] if cfg.image_kind else list(KINDS)
            if cfg.summary_weight == 0 and not probe:
                kinds.remove("summary")
            v4 = cfg.sparse == "v4" and sparse_vec is not None and len(sparse_vec) > 0
            recall = RecallKey(
                text=question,
                dtype=str(dense_vec.dtype),
                vector=dense_vec.tobytes(),
                pool=cfg.pool,
                sparse="v4" if v4 else "bm25" if cfg.sparse == "bm25" else "none",
                kinds=tuple(kinds),
                exclude=frozenset(exclude),
                hidden=frozenset(hidden),
            )
            routes = _reusable_routes(reuse, recall)
            if routes is None:
                routes = self._text_routes(space_id, dense_vec, sparse_vec, recall)
            if (
                cfg.visual_weight > 0
                and self.image_embedder is not None
                and self._has_images(space_id)
            ):
                vector = self.image_embedder.embed_texts([question])[0]
                hits = self.vectors.search_images(
                    space_id, vector, cfg.pool, hidden_ids=recall.hidden
                )
                routes[("media", "visual")] = [(h.unit_id, h.score) for h in hits]
            timings["recall"] = (time.perf_counter() - started) * 1000 - timings["embed"]
            # hidden 已经在检索里排除了；事实、图片映射回来的轮可能是过期的，打分后与 exclude
            # 一起再去一遍
            skip = set(exclude) | recall.hidden
            if skip:  # 打分前从各路召回里去掉；事实、图片映射回来的分数在打分后再去一遍
                routes = {
                    key: [(uid, score) for uid, score in hits if uid not in skip]
                    for key, hits in routes.items()
                }
                record["excluded"] = len(skip)

            cands = self._score(space_id, query, routes, cfg)
            cands.routes = routes
            cands.recall_key = recall
            if skip:
                cands.ranked = [(rid, score) for rid, score in cands.ranked if rid not in skip]
                cands.media_score = {
                    mid: score for mid, score in cands.media_score.items() if mid not in skip
                }
            record["candidates"] = len(cands.ranked)
            record["time_range"] = query.time_range.expr if query.time_range else None
        timings["total"] = (time.perf_counter() - started) * 1000
        cands.timings_ms = timings
        return cands

    def _text_routes(
        self,
        space_id: str,
        dense_vec: FloatArray,
        sparse_vec: SparseVector | None,
        key: RecallKey,
    ) -> dict[tuple[str, str], list[tuple[str, float]]]:
        """轮、事实、摘要与图片描述各自的 dense（与 sparse）召回。

        本地 Qdrant 每次按类型过滤的检索都要给整个集合打分、逐点判断类型；空间里没有这种图片
        描述（纯文字空间）时结果一定是空的，就不检索，直接记一个空列表。"""
        routes: dict[tuple[str, str], list[tuple[str, float]]] = {}
        for kind in key.kinds:
            if kind not in KINDS and not self.db.has_units(space_id, [kind]):
                routes[(kind, "dense")] = []
                if key.sparse != "none":
                    routes[(kind, "sparse")] = []
                continue
            hits = self.vectors.search_dense(
                space_id, dense_vec, key.pool, kinds=[kind], hidden_ids=key.hidden
            )
            routes[(kind, "dense")] = [(h.unit_id, h.score) for h in hits]
            if key.sparse == "v4" and sparse_vec is not None:
                hits = self.vectors.search_sparse(
                    space_id, sparse_vec, key.pool, kinds=[kind], hidden_ids=key.hidden
                )
                routes[(kind, "sparse")] = [(h.unit_id, h.score) for h in hits]
            elif key.sparse == "bm25":
                routes[(kind, "sparse")] = self._bm25_search(
                    space_id, kind, key.text, key.pool, key.hidden
                )
        return routes

    # ---------- 融合与重排 ----------

    def _score(
        self,
        space_id: str,
        query: QueryInfo,
        routes: dict[tuple[str, str], list[tuple[str, float]]],
        cfg: L1Config,
    ) -> L1Candidates:
        unit_ids = list(
            dict.fromkeys(
                uid for (kind, _), hits in routes.items() if kind != "media" for uid, _ in hits
            )
        )
        units = {u.id: u for u in self.db.get_units(space_id, unit_ids)}
        fact_ids = [uid for uid in unit_ids if units.get(uid) and units[uid].kind == "fact"]
        facts = {f.id: f for f in self.db.get_facts(space_id, ids=fact_ids)}
        image_units = {uid: u for uid, u in units.items() if u.kind in ("image", "image_iso")}
        visual = routes.get(("media", "visual"), [])
        visual_media = {m.id: m for m in self.db.get_media(space_id, ids=[i for i, _ in visual])}

        # 事实、图片 → 来源轮：载入它们所在会话的全部轮
        sessions = sorted(
            {f.session_id for f in facts.values()} | {u.session_id for u in image_units.values()}
        )
        round_units = {uid: u for uid, u in units.items() if u.kind == "round"}
        for unit in self.db.list_units(space_id, kinds=["round"], session_ids=sessions):
            round_units.setdefault(unit.id, unit)
        if visual_media:  # 以文搜图命中的图片可能在任何会话里：按发言找到所在的轮
            wanted = sorted({m.source_turn_id for m in visual_media.values()})
            # 只取这几句发言（以前载入整个空间的原始日志，1.6 万轮时约 250 毫秒）
            turn_sessions = {t.id: t.session_id for t in self.db.get_turns(space_id, ids=wanted)}
            extra = sorted(set(turn_sessions.values()) - set(sessions))
            for unit in self.db.list_units(space_id, kinds=["round"], session_ids=extra):
                round_units.setdefault(unit.id, unit)
        turn_to_round = {t: u.id for u in round_units.values() for t in u.source_turn_ids}
        fact_rounds = {
            fid: list(
                dict.fromkeys(turn_to_round[t] for t in f.source_turn_ids if t in turn_to_round)
            )
            for fid, f in facts.items()
        }
        image_rounds = {
            uid: [turn_to_round[t] for t in u.source_turn_ids if t in turn_to_round]
            for uid, u in image_units.items()
        }

        unit_rank = 1.0 / (cfg.rrf_k + 1)  # 某一路排第 1 的分数，作为各项加分的单位
        round_score: dict[str, float] = defaultdict(float)
        for modality in ("dense", "sparse"):
            round_hits = [
                (u, x) for u, x in routes.get(("round", modality), []) if u in round_units
            ]
            fact_hits = routes.get(("fact", modality), [])
            image_hits = routes.get((cfg.image_kind, modality), []) if cfg.image_kind else []
            if cfg.fusion == "kind":
                # 对照方案：轮与事实键各自排名，全部做 RRF
                for rank, (uid, _) in enumerate(round_hits, start=1):
                    round_score[uid] += cfg.round_weight / (cfg.rrf_k + rank)
                for keys, key_rounds, weight in (
                    (fact_hits, fact_rounds, cfg.fact_weight),
                    (image_hits, image_rounds, cfg.image_weight),
                ):
                    mapped: list[str] = []
                    for key, _ in keys:
                        for rid in key_rounds.get(key, []):
                            if rid not in mapped:
                                mapped.append(rid)
                    for rank, rid in enumerate(mapped, start=1):
                        round_score[rid] += weight / (cfg.rrf_k + rank)
                continue
            # 默认方案：同一模态内按分数取最大值（轮自己的分数 vs 它来源事实、图片描述的分数），
            # 保留"一条很强的直接命中"；sparse 分数在各个索引里尺度不同，先各自归一化
            best: dict[str, float] = {}
            for uid, score in _normalized(round_hits, modality):
                best[uid] = max(best.get(uid, float("-inf")), cfg.round_weight * score)
            for fid, score in _normalized(fact_hits, modality):
                for rid in fact_rounds.get(fid, []):
                    best[rid] = max(best.get(rid, float("-inf")), cfg.fact_weight * score)
            for iid, score in _normalized(image_hits, modality):
                for rid in image_rounds.get(iid, []):
                    best[rid] = max(best.get(rid, float("-inf")), cfg.image_weight * score)
            weight = 1.0 if modality == "dense" else cfg.sparse_weight
            ranked_ids = sorted(best, key=lambda rid: (-best[rid], rid))
            for rank, rid in enumerate(ranked_ids, start=1):
                round_score[rid] += weight / (cfg.rrf_k + rank)

        # 以文搜图：第三种模态，按图片所在轮的名次参与 RRF
        media_score: dict[str, float] = defaultdict(float)
        if visual:
            visual_rounds: list[str] = []
            for rank, (media_id, _) in enumerate(visual, start=1):
                media_score[media_id] += 1.0 / (cfg.rrf_k + rank)
                item = visual_media.get(media_id)
                owner = turn_to_round.get(item.source_turn_id) if item else None
                if owner is not None and owner not in visual_rounds:
                    visual_rounds.append(owner)
            for rank, owner in enumerate(visual_rounds, start=1):
                round_score[owner] += cfg.visual_weight / (cfg.rrf_k + rank)
        # 图片描述键的名次也算进图片的相关度（挑原图时用）
        for modality in ("dense", "sparse"):
            hits = routes.get((cfg.image_kind, modality), []) if cfg.image_kind else []
            for rank, (iid, _) in enumerate(hits, start=1):
                linked = image_units[iid].meta.get("media_id") if iid in image_units else None
                if linked:
                    media_score[str(linked)] += 1.0 / (cfg.rrf_k + rank)

        # 会话摘要：给所在会话的轮加会话先验（只给已经进入候选的轮）
        session_score: dict[str, float] = defaultdict(float)
        for route in ("dense", "sparse"):
            for rank, (uid, _) in enumerate(routes.get(("summary", route), []), start=1):
                summary = units.get(uid)
                if summary is not None:
                    session_score[summary.session_id] += 1.0 / (cfg.rrf_k + rank)
        for rid in list(round_score):
            round_score[rid] += cfg.summary_weight * session_score.get(
                round_units[rid].session_id, 0.0
            )

        # 时间感知：落在问题时间区间内的轮加分；来源事实的事件时间落在区间内也算
        in_range: set[str] = set()
        if query.time_range is not None:
            for rid in round_score:
                if query.time_range.contains(round_units[rid].ts):
                    in_range.add(rid)
            for fid, fact in facts.items():
                moment = _fact_moment(fact)
                if moment is not None and query.time_range.contains(moment):
                    in_range.update(rid for rid in fact_rounds.get(fid, []) if rid in round_score)
            # 按区间宽度打折："上周六"全额加分，"过去两个月""去年"这种宽区间几乎不加——
            # 宽区间会覆盖大半历史，加分只会打乱排序
            specificity = min(1.0, 14 / max(1.0, query.time_range.days))
            for rid in in_range:
                round_score[rid] += cfg.time_weight * specificity * unit_rank

        # 问"最近 / 现在"时新的优先，问"第一次 / 最早"时旧的优先
        if (query.wants_latest or query.wants_first) and round_score:
            stamps = {rid: round_units[rid].ts.timestamp() for rid in round_score}
            low, high = min(stamps.values()), max(stamps.values())
            span_s = (high - low) or 1.0
            for rid, stamp in stamps.items():
                position = (stamp - low) / span_s
                bonus = position if query.wants_latest else 1.0 - position
                round_score[rid] += cfg.order_weight * unit_rank * bonus

        # 事实：自己的两路 RRF，时间区间内的加分
        fact_score: dict[str, float] = defaultdict(float)
        for route in ("dense", "sparse"):
            for rank, (fid, _) in enumerate(routes.get(("fact", route), []), start=1):
                if fid in facts:
                    fact_score[fid] += 1.0 / (cfg.rrf_k + rank)
        if query.time_range is not None:
            specificity = min(1.0, 14 / max(1.0, query.time_range.days))
            for fid, fact in facts.items():
                moment = _fact_moment(fact)
                if moment is not None and query.time_range.contains(moment):
                    fact_score[fid] += cfg.time_weight * specificity * unit_rank

        ranked = sorted(round_score.items(), key=lambda item: (-item[1], item[0]))
        return L1Candidates(
            query=query,
            ranked=ranked,
            round_units=round_units,
            facts=facts,
            fact_score=dict(fact_score),
            fact_rounds=fact_rounds,
            debug={"in_time_range": len(in_range), "candidates": len(round_score)},
            media_score=dict(media_score),
        )

    def _has_images(self, space_id: str) -> bool:
        return self.db.has_media(space_id)

    def _bm25_search(
        self, space_id: str, kind: str, query: str, k: int, hidden: frozenset[str] = frozenset()
    ) -> list[tuple[str, float]]:
        """hidden：多取 len(hidden) 条、去掉它们再取前 k 条（结果已经按分数排好，与排除之后的
        前 k 条相同）。"""
        version = self.db.units_version(space_id)
        cache_key = (space_id, kind)
        cached = self._bm25.get(cache_key)
        if cached is not None and cached[0] == version:
            self._bm25.move_to_end(cache_key)
        else:
            pairs = self.db.unit_id_texts(space_id, kind)
            unit_ids = [uid for uid, _ in pairs]
            cached = (version, BM25([text for _, text in pairs]), unit_ids)
            self._bm25[cache_key] = cached
            self._bm25.move_to_end(cache_key)
            while len(self._bm25) > _BM25_CACHE_MAX:
                self._bm25.popitem(last=False)
        _, index, unit_ids = cached
        if not hidden:
            return [(unit_ids[i], score) for i, score in index.search(query, k)]
        found = index.search(query, k + len(hidden))
        return [(unit_ids[i], score) for i, score in found if unit_ids[i] not in hidden][:k]


def collect_media(
    db: MemoryDB,
    space_id: str,
    rounds: Sequence[Hit],
    media_score: dict[str, float],
    attach: int,
) -> tuple[dict[str, MediaItem], list[str]]:
    """装入的轮里的图片（回答时把描述填回原位），以及要附上原图的前 attach 张。

    附图优先选相关度高的（描述键或以文搜图命中过的），不够时按轮的名次补。
    """
    ids = [m for h in rounds for m in h.unit.meta.get("media_ids", [])]
    if not ids:
        return {}, []
    media = {m.id: m for m in db.get_media(space_id, ids=ids)}
    if attach <= 0:
        return media, []
    order = {media_id: i for i, media_id in enumerate(ids)}
    ranked = sorted(media, key=lambda m: (-media_score.get(m, 0.0), order[m]))
    return media, ranked[:attach]


def pack_rounds(
    ranked: list[tuple[str, float]],
    round_units: dict[str, MemoryUnit],
    cfg: L1Config,
    *,
    route: str = "l1",
) -> list[Hit]:
    """按分数从高到低装入轮：设了 token 预算时装到预算用完（至少 1 轮，最多 max_rounds 轮），
    否则取前 k 轮。放不下的轮跳过，后面更短的轮可能还放得下。"""
    if cfg.budget_tokens is None:
        chosen = ranked[: cfg.k]
    else:
        chosen, used = [], 0
        for rid, score in ranked[: cfg.max_rounds]:
            cost = estimate_tokens(round_units[rid].text)
            if chosen and used + cost > cfg.budget_tokens:
                continue
            chosen.append((rid, score))
            used += cost
    return [
        Hit(unit=round_units[rid], score=score, route=route, rank=rank)
        for rank, (rid, score) in enumerate(chosen, start=1)
    ]


def _reusable_routes(
    reuse: L1Candidates | None, key: RecallKey
) -> dict[tuple[str, str], list[tuple[str, float]]] | None:
    """reuse 的文本各路结果能不能直接用：输入相同，且这次要的几种单元它都检索过（探针多检索
    摘要）。能用时返回其中这次要的几路，顺序与检索时相同；以文搜图那一路不在其中。"""
    old = reuse.recall_key if reuse is not None else None
    if reuse is None or old is None or not set(key.kinds) <= set(old.kinds):
        return None
    if replace(old, kinds=key.kinds) != key:
        return None
    return {
        (kind, modality): list(hits)
        for (kind, modality), hits in reuse.routes.items()
        if kind in key.kinds
    }


def _normalized(hits: list[tuple[str, float]], modality: str) -> list[tuple[str, float]]:
    """dense 的余弦相似度在各类单元间本来可比，原样返回；sparse 分数按本列表最大值归一化。"""
    if modality == "dense" or not hits:
        return hits
    top = max(score for _, score in hits) or 1.0
    return [(uid, score / top) for uid, score in hits]


def _fact_moment(fact: Fact) -> datetime | None:
    """事实发生的时间：有事件时间用事件时间的起点，否则没有（说出的时间由所在轮的时间代表）。"""
    if fact.valid_from:
        try:
            return partial_date_start(fact.valid_from)
        except ValueError:
            return None
    return None


_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def estimate_tokens(text: str) -> int:
    """粗略估计 token 数：汉字约 1 个 token 一个字，其他文字约 4 个字符一个 token。"""
    if text.isascii():
        return len(text) // 4 + 1
    non_cjk = len(_CJK_RUN_RE.sub("", text))
    cjk = len(text) - non_cjk
    return cjk + non_cjk // 4 + 1
