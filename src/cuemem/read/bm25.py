"""BM25 关键词检索：混合检索里 sparse 路的另一种实现，与 text-embedding-v4 的词项权重对比（N4）。

分词针对对话记忆做了几处处理：
- 去掉每轮开头的 "User:" "Assistant:" 角色标签（每一轮都有，只会稀释分数）；多人对话里的
  说话人名字保留（"Caroline 说了什么"时有用）；
- 数字整体保留（"8000"、"12.5"、"5k"），不拆成单个数字；
- 中文按单字 + 相邻二字组切分，不依赖分词词典。

v0.15 性能优化：改用预计算倒排 postings 索引 + `heapq.nsmallest`，建索引时直接算好每个
`(term, doc_id)` 的 BM25 贡献权重；查询时只访问真正包含查询词的文档，避免 O(N) 全库扫描，
结果与原逐文档打分逐位一致。
"""

from __future__ import annotations

import heapq
import itertools
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

_ROLE_LABEL = re.compile(r"^(?:User|Assistant):\s*", re.MULTILINE)
_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*|[\u4e00-\u9fff]")
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have he her his how
    i if in into is it its just me my of on or our she so than that the their them then there these
    they this to too us was we were what when where which who whom why will with would you your
    yours i'm i've i'd don't didn't can't it's that's there's what's""".split()  # noqa: SIM905
)


def tokenize(text: str) -> list[str]:
    cleaned = _ROLE_LABEL.sub("", text).lower()
    tokens = [t for t in _TOKEN.findall(cleaned) if t not in STOPWORDS]
    bigrams = [
        a + b
        for a, b in itertools.pairwise(tokens)
        if len(a) == 1 and len(b) == 1 and _is_cjk(a) and _is_cjk(b)
    ]
    return tokens + bigrams


def _is_cjk(token: str) -> bool:
    return "\u4e00" <= token <= "\u9fff"


class BM25:
    def __init__(self, documents: Sequence[str], *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        n = len(documents)
        self.doc_count = n
        doc_counters = [Counter(tokenize(d)) for d in documents]
        lengths = [sum(c.values()) for c in doc_counters]
        self.avg_length = (sum(lengths) / n) if n else 0.0
        frequency: Counter[str] = Counter()
        for counts in doc_counters:
            frequency.update(counts.keys())
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}

        # 预计算倒排 postings：term -> [(doc_idx, idf * tf * (k1 + 1) / (tf + norm))]
        avg_or_one = self.avg_length or 1.0
        k1_plus_1 = k1 + 1.0
        one_minus_b = 1.0 - b
        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        idf = self.idf
        for doc_idx, counts in enumerate(doc_counters):
            if not counts:
                continue
            norm = k1 * (one_minus_b + b * lengths[doc_idx] / avg_or_one)
            for term, tf in counts.items():
                weight = idf[term] * tf * k1_plus_1 / (tf + norm)
                if weight > 0.0:
                    postings[term].append((doc_idx, weight))
        self.postings: dict[str, list[tuple[int, float]]] = dict(postings)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """返回 (文档下标, 分数)，按分数降序（同分按文档下标升序）；无命中文档不返回。"""
        if k <= 0 or not self.postings:
            return []
        postings = self.postings
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in postings]
        if not terms:
            return []
        if len(terms) == 1:
            hits = postings[terms[0]]
            if len(hits) <= k:
                return sorted(hits, key=lambda pair: (-pair[1], pair[0]))
            return heapq.nsmallest(k, hits, key=lambda pair: (-pair[1], pair[0]))
        scores: dict[int, float] = {}
        for term in terms:
            for doc_idx, weight in postings[term]:
                scores[doc_idx] = scores.get(doc_idx, 0.0) + weight
        if len(scores) <= k:
            return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
        return heapq.nsmallest(k, scores.items(), key=lambda pair: (-pair[1], pair[0]))
