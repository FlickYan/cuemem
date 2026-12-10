"""记忆图与个性化 PageRank（L2 的图扩散，设计文档 §6.5，借鉴 HippoRAG）。

节点是实体、事实和轮，边有四种：

- 事实—实体：事实的主语，以及抽取时消歧过的、事实里提到的实体；
- 事实—轮：事实的来源（溯源关系）；
- 实体—轮：实体的名字或别名出现在这一轮的原话里。抽取只把少数关系记成了事实，原话里提到得更多；
- 事实—事实：语义相近的事实（向量余弦不低于阈值，每条最多连 k 个邻居）。它把散落在不同会话、
  说的是同一类事情的事实连起来（"买了耳环""奶奶送的项链"），相当于结构化的伪相关反馈。

只用抽取出的实体建图几乎没有边可走：dev100 的空间平均约 230 条事实、150 个实体，"用户"本人连着
约 95% 的事实，其余实体的中位度数是 1。所以补了后两种边，并把枢纽实体（连着的事实超过总数一定
比例的，例如"用户"、LoCoMo 里的两位说话人）排除在图外：经过它们的扩散等于把分数均匀撒开。

个性化 PageRank：r = (1 − d)·s + d·Pᵀr，s 是种子分布（问题里点名的实体、第一轮检索排在前面的
事实与轮），d 越小越集中在种子附近（d = 0.5 时一半的分数留在种子上，四分之一到一跳邻居）。
用 scipy.sparse 迭代求解，几百个节点只要几毫秒。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from cuemem.store.sqlite import MemoryDB
from cuemem.store.vector import VectorStore
from cuemem.write.entities import is_generic, normalize_name

if TYPE_CHECKING:  # 建图时才导入 scipy（图扩散默认关闭）：打开记忆系统时少约 0.2 秒
    from scipy import sparse

NodeKind = str  # "entity" / "fact" / "round"

_WORD_RUN = re.compile(r"\w+")
_WORD_CHAR = re.compile(r"\w")
_LEADING_WORD = re.compile(r"^\w+")


class _AliasMatcher:
    """基于首词倒排的最长优先别名扫描器（v0.16）。

    语义与 `re.compile(rf"(?<![\\w])(?:{body})(?![\\w])", re.IGNORECASE).findall(text)` 完全等价
    （长别名优先、从左到右不重叠消费），但将单次文本扫描从 O(文本长度 × 别名数) 的 NFA 回溯
    降至 O(文本词数) 的哈希查表。遇到非 `\\w` 开头别名或 `casefold()` 改变长度的罕见文本时自动
    退回正则，保证 100% 边界等价。
    """

    def __init__(self, aliases: Mapping[str, str]) -> None:
        self._aliases = dict(aliases)
        self._by_first: dict[str, list[tuple[str, int, bool]]] = defaultdict(list)
        self._fallback: re.Pattern[str] | None = None
        if not aliases:
            return
        has_special = False
        for alias in aliases:
            m = _LEADING_WORD.match(alias)
            if m is None or len(alias.casefold()) != len(alias):
                has_special = True
                break
            first = m.group(0)
            self._by_first[first].append((alias, len(alias), len(first) == len(alias)))
        if has_special:
            self._by_first.clear()
            self._fallback = _alias_pattern(self._aliases)
        else:
            for bucket in self._by_first.values():
                if len(bucket) > 1:
                    bucket.sort(key=lambda item: item[1], reverse=True)

    def find(self, text: str) -> set[str]:
        if not self._aliases:
            return set()
        if self._fallback is not None:
            return {m.casefold() for m in self._fallback.findall(text)}
        folded = text.casefold()
        if len(folded) != len(text):
            if self._fallback is None:
                self._fallback = _alias_pattern(self._aliases)
            return {m.casefold() for m in self._fallback.findall(text)} if self._fallback else set()
        found: set[str] = set()
        n = len(folded)
        cursor = 0
        by_first = self._by_first
        for match in _WORD_RUN.finditer(folded):
            start = match.start()
            if start < cursor:
                continue
            bucket = by_first.get(match.group(0))
            if bucket is None:
                continue
            tok_end = match.end()
            for alias, alen, single in bucket:
                if single:
                    found.add(alias)
                    cursor = tok_end
                    break
                end = start + alen
                if (
                    end <= n
                    and folded.startswith(alias, start)
                    and (end == n or _WORD_CHAR.match(folded, end) is None)
                ):
                    found.add(alias)
                    cursor = end
                    break
        return found


@dataclass(frozen=True)
class GraphConfig:
    damping: float = 0.5  # 继续沿边走的概率；1 − damping 回到种子
    iterations: int = 50
    tolerance: float = 1e-8
    hub_ratio: float = 0.2  # 连着的事实超过总数这个比例（且至少 10 条）的实体视为枢纽，不进图
    mention_edges: bool = True  # 实体—轮：名字出现在原话里
    similar_edges: bool = True  # 事实—事实：语义相近
    similar_threshold: float = 0.8
    similar_k: int = 5
    min_alias_chars: int = 3  # 太短的名字（"Al""Jo"）在原话里误匹配太多，不用来连边


@dataclass
class MemoryGraph:
    ids: list[str]
    kinds: list[NodeKind]
    transition: sparse.csr_matrix  # 按行归一化的转移矩阵 P
    index: dict[str, int]
    alias_pattern: re.Pattern[str] | None
    alias_to_entity: dict[str, str]
    entity_degree: dict[str, int]
    hubs: set[str]
    stats: dict[str, int] = field(default_factory=dict)
    _alias_matcher: _AliasMatcher | None = field(default=None, repr=False, compare=False)
    _transition_t: sparse.csr_matrix | None = field(default=None, repr=False, compare=False)
    _dangling: np.ndarray | None = field(default=None, repr=False, compare=False)
    _has_dangling: bool | None = field(default=None, repr=False, compare=False)

    @classmethod
    def build(
        cls, db: MemoryDB, vectors: VectorStore, space_id: str, cfg: GraphConfig
    ) -> MemoryGraph:
        fact_rows, entity_rows, round_rows = db.graph_rows(space_id)

        degree: dict[str, int] = defaultdict(int)
        fact_entities: list[list[str]] = []
        for _, subject_id, entity_ids, _ in fact_rows:
            eids = _unique_eids(subject_id, entity_ids)
            fact_entities.append(eids)
            for eid in eids:
                degree[eid] += 1
        hub_limit = max(10, cfg.hub_ratio * len(fact_rows))
        hubs = {eid for eid, n in degree.items() if n > hub_limit}
        kept = [(eid, name, aliases) for eid, name, aliases in entity_rows if eid not in hubs]

        ids = (
            [eid for eid, _, _ in kept]
            + [fid for fid, _, _, _ in fact_rows]
            + [rid for rid, _, _ in round_rows]
        )
        kinds = ["entity"] * len(kept) + ["fact"] * len(fact_rows) + ["round"] * len(round_rows)
        index = {node: i for i, node in enumerate(ids)}
        edges: dict[tuple[int, int], float] = {}

        def connect(a: str, b: str, weight: float = 1.0) -> None:
            ia = index.get(a)
            ib = index.get(b)
            if ia is not None and ib is not None and ia != ib:
                key = (ia, ib) if ia < ib else (ib, ia)
                prev = edges.get(key)
                if prev is None or weight > prev:
                    edges[key] = weight

        turn_to_round = {t: rid for rid, _, turn_ids in round_rows for t in turn_ids}
        for (fid, _, _, source_turn_ids), eids in zip(fact_rows, fact_entities, strict=True):
            for eid in eids:
                connect(fid, eid)
            for turn_id in source_turn_ids:
                rid = turn_to_round.get(turn_id)
                if rid is not None:
                    connect(fid, rid)
        stats = {"fact_entity_or_round": len(edges)}

        alias_to_entity = _alias_map_rows(kept, cfg.min_alias_chars)
        matcher = _AliasMatcher(alias_to_entity) if alias_to_entity else None
        if cfg.mention_edges and matcher is not None:
            before = len(edges)
            for rid, text, _ in round_rows:
                for alias in matcher.find(text):
                    mentioned = alias_to_entity.get(alias)
                    if mentioned is not None:
                        connect(mentioned, rid)
            stats["entity_round"] = len(edges) - before

        if cfg.similar_edges and len(fact_rows) > 1:
            before = len(edges)
            fact_ids = [fid for fid, _, _, _ in fact_rows]
            for a, b, weight in _similar_pairs(vectors, space_id, fact_ids, cfg):
                connect(a, b, weight)
            stats["fact_fact"] = len(edges) - before

        from scipy import sparse

        n = len(ids)
        rows = [i for i, _ in edges] + [j for _, j in edges]
        cols = [j for _, j in edges] + [i for i, _ in edges]
        data = list(edges.values()) * 2
        adjacency = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)
        out_weight = np.asarray(adjacency.sum(axis=1)).ravel()
        inverse = np.divide(1.0, out_weight, out=np.zeros_like(out_weight), where=out_weight > 0)
        transition = sparse.csr_matrix(sparse.diags(inverse) @ adjacency)
        transition_t = transition.T.tocsr()
        dangling = out_weight == 0
        has_dangling = bool(dangling.any())
        stats.update(
            nodes=n,
            edges=len(edges),
            entities=len(kept),
            facts=len(fact_rows),
            rounds=len(round_rows),
        )
        return cls(
            ids=ids,
            kinds=kinds,
            transition=transition,
            index=index,
            alias_pattern=None,
            alias_to_entity=alias_to_entity,
            entity_degree=dict(degree),
            hubs=hubs,
            stats=stats,
            _alias_matcher=matcher,
            _transition_t=transition_t,
            _dangling=dangling,
            _has_dangling=has_dangling,
        )

    def link_entities(self, texts: Sequence[str]) -> dict[str, float]:
        """在问题与规划出的实体名里找出图中的实体。越专指（连着的事实越少）的实体权重越高。"""
        matcher = self._alias_matcher
        pattern = self.alias_pattern
        if matcher is None and pattern is None:
            return {}
        found: dict[str, float] = {}
        for text in texts:
            aliases = (
                matcher.find(text)
                if matcher is not None
                else {m.casefold() for m in pattern.findall(text)}
                if pattern is not None
                else set()
            )
            for alias in aliases:
                eid = self.alias_to_entity.get(alias)
                if eid is not None and eid in self.index:
                    found[eid] = 1.0 / math.log2(2 + self.entity_degree.get(eid, 0))
        return found

    def personalized_pagerank(self, seeds: dict[str, float], cfg: GraphConfig) -> dict[str, float]:
        """以 seeds（节点 ID → 权重）为重启分布的 PageRank，返回各节点的分数（总和为 1）。"""
        start = np.zeros(len(self.ids))
        for node, weight in seeds.items():
            idx = self.index.get(node)
            if idx is not None and weight > 0:
                start[idx] += weight
        total = start.sum()
        if total == 0:
            return {}
        start /= total
        if self._transition_t is None:
            self._transition_t = self.transition.T.tocsr()
        if self._dangling is None:
            self._dangling = np.asarray(self.transition.sum(axis=1)).ravel() == 0
            self._has_dangling = bool(self._dangling.any())
        transposed = self._transition_t
        dangling = self._dangling
        has_dangling = bool(self._has_dangling)
        damping = cfg.damping
        restart = (1.0 - damping) * start
        scores = start.copy()
        for _ in range(cfg.iterations):
            # 没有出边的节点（孤立的轮）把分数交回种子分布，保证总和不变
            spread = transposed @ scores
            if has_dangling:
                spread = spread + scores[dangling].sum() * start
            updated = restart + damping * spread
            if np.abs(updated - scores).sum() < cfg.tolerance:
                scores = updated
                break
            scores = updated
        return {self.ids[i]: float(scores[i]) for i in np.flatnonzero(scores)}

    def ranked(self, scores: dict[str, float], kind: NodeKind) -> list[tuple[str, float]]:
        """某一类节点按 PageRank 分数从高到低排列。"""
        items = [
            (node, score)
            for node, score in scores.items()
            if score > 0 and self.kinds[self.index[node]] == kind
        ]
        return sorted(items, key=lambda item: (-item[1], item[0]))


def _unique_eids(subject_id: str, entity_ids: Sequence[str]) -> list[str]:
    if not entity_ids:
        return [subject_id]
    return list(dict.fromkeys([subject_id, *entity_ids]))


def _alias_map_rows(
    entities: Sequence[tuple[str, str, list[str]]], min_chars: int
) -> dict[str, str]:
    """名字与别名（小写）→ 实体 ID。泛称（"my dog""那只金毛"）与太短的名字不用。

    同一个名字对应多个实体时（两个不同的 "Sarah"），按出现顺序保留第一个。
    """
    out: dict[str, str] = {}
    for entity_id, name, aliases in entities:
        for raw in (name, *aliases):
            key = raw.strip().casefold()
            if len(key) < min_chars or is_generic(raw) or not normalize_name(raw):
                continue
            out.setdefault(key, entity_id)
    return out


def _alias_pattern(aliases: Mapping[str, str]) -> re.Pattern[str] | None:
    if not aliases:
        return None
    ordered = sorted(aliases, key=len, reverse=True)  # 长名字优先："Linda Woo" 先于 "Linda"
    body = "|".join(re.escape(a) for a in ordered)
    return re.compile(rf"(?<![\w])(?:{body})(?![\w])", re.IGNORECASE)


def _similar_pairs(
    vectors: VectorStore, space_id: str, fact_ids: Sequence[str], cfg: GraphConfig
) -> list[tuple[str, str, float]]:
    stored = vectors.dense_vectors(space_id, fact_ids)
    ids = [fid for fid in fact_ids if fid in stored]
    if len(ids) < 2:
        return []
    matrix = np.vstack([stored[i] for i in ids]).astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = (matrix / norms).astype(np.float32, copy=False)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -1.0)
    rows_above, cols_above = np.nonzero(similarity >= cfg.similar_threshold)
    if rows_above.size == 0:
        return []
    k = min(cfg.similar_k, len(ids) - 1)
    pairs: list[tuple[str, str, float]] = []
    splits = np.flatnonzero(np.diff(rows_above)) + 1
    starts = np.empty(splits.size + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = splits
    ends = np.empty(splits.size + 1, dtype=np.intp)
    ends[:-1] = splits
    ends[-1] = rows_above.size
    for s, e in zip(starts, ends, strict=True):
        r = int(rows_above[s])
        cols = cols_above[s:e]
        if cols.size > k:
            vals = similarity[r, cols]
            cols = cols[np.argpartition(-vals, k - 1)[:k]]
        src = ids[r]
        for c in cols:
            ci = int(c)
            pairs.append((src, ids[ci], float(similarity[r, ci])))
    return pairs
