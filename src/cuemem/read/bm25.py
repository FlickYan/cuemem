"""BM25 关键词检索：混合检索里 sparse 路的另一种实现，与 text-embedding-v4 的词项权重对比（N4）。

分词针对对话记忆做了几处处理：
- 去掉每轮开头的 "User:" "Assistant:" 角色标签（每一轮都有，只会稀释分数）；多人对话里的
  说话人名字保留（"Caroline 说了什么"时有用）；
- 数字整体保留（"8000"、"12.5"、"5k"），不拆成单个数字；
- 中文按单字 + 相邻二字组切分，不依赖分词词典。

v0.15 性能优化：改用预计算倒排 postings 索引 + `heapq.nsmallest`，建索引时直接算好每个
`(term, doc_id)` 的 BM25 贡献权重；查询时只访问真正包含查询词的文档，避免 O(N) 全库扫描，
结果与原逐文档打分逐位一致。

v0.18 性能优化：
- `tokenize()` 增加角色标签快速守卫与纯 ASCII 快速路径（跳过无用的正则替换与 CJK bigram 扫描）；
- `BM25.__init__()` 直接以词长计数并免去 `(doc_idx, weight)` 元组分配，高频词条（长度 >= 32）
  自动转为连续 NumPy `(int32, float64)` 数组；
- `BM25.search()` 对高频词命中自动启用向量化 `scores[ids] += weights` + 严格保持 `(-score, doc_idx)`
  同分平局顺序的 `np.partition` 截断，与原实现保持 IEEE-754 逐位一致。
"""

from __future__ import annotations

import heapq
import itertools
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

_ROLE_LABEL = re.compile(r"^(?:User|Assistant):\s*", re.MULTILINE)
_ASCII_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*|[\u4e00-\u9fff]")
_DENSE_POSTING_MIN = 32  # 高频倒排链转为 NumPy 连续数组的阈值
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have he her his how
    i if in into is it its just me my of on or our she so than that the their them then there these
    they this to too us was we were what when where which who whom why will with would you your
    yours i'm i've i'd don't didn't can't it's that's there's what's""".split()  # noqa: SIM905
)


def tokenize(text: str) -> list[str]:
    if "User:" in text or "Assistant:" in text:
        text = _ROLE_LABEL.sub("", text)
    cleaned = text.lower()
    stopwords = STOPWORDS
    if cleaned.isascii():
        return [t for t in _ASCII_TOKEN.findall(cleaned) if t not in stopwords]
    tokens = [t for t in _TOKEN.findall(cleaned) if t not in stopwords]
    bigrams = [
        a + b
        for a, b in itertools.pairwise(tokens)
        if len(a) == 1 and len(b) == 1 and "\u4e00" <= a <= "\u9fff" and "\u4e00" <= b <= "\u9fff"
    ]
    if bigrams:
        tokens.extend(bigrams)
    return tokens


def _is_cjk(token: str) -> bool:
    return "\u4e00" <= token <= "\u9fff"


def _top_k_dense(
    scores: NDArray[np.float64], k: int, doc_ids: NDArray[np.int32] | None = None
) -> list[tuple[int, float]]:
    """从按文档下标严格升序排列的 float64 分数数组中精确取前 k 项（同分按 doc_idx 升序）。"""
    if doc_ids is None:
        n = scores.size
        if n > k:
            kth = float(np.partition(scores, n - k)[n - k])
            if kth > 0.0:
                gt = np.flatnonzero(scores > kth)
                need = k - gt.size
                if need > 0:
                    eq = np.flatnonzero(scores == kth)[:need]
                    pick = np.concatenate((gt, eq))
                else:
                    pick = gt
                pairs = [(int(i), float(scores[i])) for i in pick.tolist()]
                pairs.sort(key=lambda pair: (-pair[1], pair[0]))
                return pairs
        nz = np.flatnonzero(scores > 0.0)
        if nz.size == 0:
            return []
        pairs = [(int(i), float(scores[i])) for i in nz.tolist()]
        pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        return pairs[:k]
    vals = scores
    ids = doc_ids
    m = vals.size
    if m <= k:
        pairs = [(int(i), float(s)) for i, s in zip(ids.tolist(), vals.tolist(), strict=True)]
        pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        return pairs
    kth = float(np.partition(vals, m - k)[m - k])
    gt = np.flatnonzero(vals > kth)
    need = k - gt.size
    if need > 0:
        eq = np.flatnonzero(vals == kth)[:need]
        pick = np.concatenate((gt, eq))
    else:
        pick = gt
    pairs = [(int(ids[p]), float(vals[p])) for p in pick.tolist()]
    pairs.sort(key=lambda pair: (-pair[1], pair[0]))
    return pairs


class BM25:
    def __init__(self, documents: Sequence[str], *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        n = len(documents)
        self.doc_count = n
        doc_counters: list[Counter[str]] = []
        lengths: list[int] = []
        frequency: dict[str, int] = {}
        tok_fn = tokenize
        for d in documents:
            toks = tok_fn(d)
            lengths.append(len(toks))
            counts = Counter(toks)
            doc_counters.append(counts)
            for term in counts:
                frequency[term] = frequency.get(term, 0) + 1
        self.avg_length = (sum(lengths) / n) if n else 0.0
        idf = {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}
        self.idf = idf

        # 预计算倒排 postings：term -> (doc_ids, weights)，高频链转为 NumPy 连续数组加速检索
        avg_or_one = self.avg_length or 1.0
        k1_plus_1 = k1 + 1.0
        one_minus_b = 1.0 - b
        b_div_avg = b / avg_or_one
        idf_scaled = {t: val * k1_plus_1 for t, val in idf.items()}
        post_ids: dict[str, list[int]] = defaultdict(list)
        post_ws: dict[str, list[float]] = defaultdict(list)
        if k1_plus_1 > 0.0:
            for doc_idx, counts in enumerate(doc_counters):
                if not counts:
                    continue
                norm = k1 * (one_minus_b + b_div_avg * lengths[doc_idx])
                for term, tf in counts.items():
                    post_ids[term].append(doc_idx)
                    post_ws[term].append(idf_scaled[term] * tf / (tf + norm))
        else:
            for doc_idx, counts in enumerate(doc_counters):
                if not counts:
                    continue
                norm = k1 * (one_minus_b + b_div_avg * lengths[doc_idx])
                for term, tf in counts.items():
                    weight = idf_scaled[term] * tf / (tf + norm)
                    if weight > 0.0:
                        post_ids[term].append(doc_idx)
                        post_ws[term].append(weight)
        self._dense_postings: dict[str, tuple[NDArray[np.int32], NDArray[np.float64]]] = {}
        self._sparse_postings: dict[str, tuple[list[int], list[float]]] = {}
        for term, ids in post_ids.items():
            ws = post_ws[term]
            if len(ids) >= _DENSE_POSTING_MIN:
                self._dense_postings[term] = (
                    np.asarray(ids, dtype=np.int32),
                    np.asarray(ws, dtype=np.float64),
                )
            else:
                self._sparse_postings[term] = (ids, ws)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """返回 (文档下标, 分数)，按分数降序（同分按文档下标升序）；无命中文档不返回。"""
        if k <= 0 or (not self._dense_postings and not self._sparse_postings):
            return []
        dense = self._dense_postings
        sparse = self._sparse_postings
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in dense or t in sparse]
        if not terms:
            return []
        if len(terms) == 1:
            t0 = terms[0]
            if t0 in dense:
                ids_arr, ws_arr = dense[t0]
                return _top_k_dense(ws_arr, k, ids_arr)
            ids_list, ws_list = sparse[t0]
            pairs = list(zip(ids_list, ws_list, strict=True))
            if len(pairs) <= k:
                pairs.sort(key=lambda pair: (-pair[1], pair[0]))
                return pairs
            return heapq.nsmallest(k, pairs, key=lambda pair: (-pair[1], pair[0]))

        # 多词查询：当任意词命中高频倒排链时走向量化 float64 累加（逐位等价于 dict 累加）
        use_vectorized = any(t in dense for t in terms)
        if use_vectorized:
            acc = np.zeros(self.doc_count, dtype=np.float64)
            for term in terms:
                if term in dense:
                    ids_arr, ws_arr = dense[term]
                    acc[ids_arr] += ws_arr
                else:
                    ids_list, ws_list = sparse[term]
                    for doc_idx, weight in zip(ids_list, ws_list, strict=True):
                        acc[doc_idx] += weight
            return _top_k_dense(acc, k)

        scores: dict[int, float] = {}
        for term in terms:
            ids_list, ws_list = sparse[term]
            for doc_idx, weight in zip(ids_list, ws_list, strict=True):
                scores[doc_idx] = scores.get(doc_idx, 0.0) + weight
        if len(scores) <= k:
            return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return heapq.nsmallest(k, scores.items(), key=lambda pair: (-pair[1], pair[0]))
