"""结构化实体-类别聚合视图（Hindsight Reflect 思想的零 LLM 读取侧实现，v0.12）。

解决三大基准错误分析中的 Top-2 顽疾——计数 / 求和 / 列举漏数（LongMemEval 9/38、
LoCoMo 10/40、MemLens 6/40）：

- 稠密向量 Top-K 天然偏重语义最像的前几条，容易漏掉分散在十几个会话里的第 4 场婚礼、
  第 6 座博物馆或第 5 笔开销；
- 在 `query.aggregation` 为真且开启 `retrieval.aggregation_rollup` 时，从本地 SQLite
  扫描空间内全部有效事实，结合问题关键词与种子召回事实的 `(subject, predicate)` 桶，
  拉出跨全会话的完整时间线条目并按 `(subject, predicate, normalized_object)` 去重，
  以紧凑的账本视图（每条 ~15 tokens）附入 `MemoryView.rollup`，零额外 LLM 调用。
"""

from __future__ import annotations

import functools
import re
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime

from cuemem.core.models import Fact, FactHit
from cuemem.core.timeutil import day, partial_date_start
from cuemem.read.query import QueryInfo, TimeRange, cue_text

_EN_WORD = re.compile(r"[a-z0-9]{3,}")
_ZH_RUN = re.compile(r"[\u4e00-\u9fff]{2,}")
_NON_ALNUM = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")

_EN_STOP = frozenset(
    {
        "about",
        "after",
        "all",
        "altogether",
        "and",
        "any",
        "are",
        "before",
        "been",
        "combined",
        "count",
        "did",
        "does",
        "each",
        "every",
        "for",
        "from",
        "had",
        "has",
        "have",
        "her",
        "his",
        "how",
        "into",
        "its",
        "list",
        "many",
        "more",
        "most",
        "much",
        "now",
        "our",
        "out",
        "over",
        "she",
        "some",
        "sum",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "time",
        "times",
        "total",
        "user",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "you",
        "your",
    }
)

_ZH_STOP = frozenset(
    {
        "一共",
        "总共",
        "多少",
        "几次",
        "几个",
        "几种",
        "哪些",
        "所有",
        "分别",
        "全部",
        "用户",
        "请问",
        "以前",
        "之前",
        "现在",
        "目前",
        "最近",
        "一下",
    }
)

_NEGATION_QUERY = re.compile(
    r"\b(not|never|stopped|quit|no longer|without|except|haven't|didn't)\b"
    r"|不再|没去|没有|停止|戒掉|除了",
    re.I,
)

# 常见英文动词/名词的轻量词干归一化，帮助 "spent" 对齐 "spend"/"expense"、"museums" 对齐 "museum"
_STEM_MAP = {
    "spent": "spend",
    "spending": "spend",
    "expenses": "expense",
    "bought": "buy",
    "buying": "buy",
    "purchased": "purchase",
    "purchases": "purchase",
    "visited": "visit",
    "visiting": "visit",
    "visits": "visit",
    "attended": "attend",
    "attending": "attend",
    "went": "go",
    "traveled": "travel",
    "travelled": "travel",
    "traveling": "travel",
    "watched": "watch",
    "watching": "watch",
    "read": "read",
    "reading": "read",
    "cities": "city",
    "countries": "country",
    "movies": "movie",
    "parties": "party",
    "hobbies": "hobby",
    "activities": "activity",
}

ROLLUP_HEADER = (
    "Structured aggregation ledger (deduplicated facts across all sessions; use this complete "
    "list together with the excerpts below when counting, summing, or listing items):"
)


@dataclass(frozen=True)
class RollupEntry:
    """去重后的一条结构化聚合事实。"""

    fact: Fact
    mention_count: int = 1
    in_range: bool = False


@dataclass(frozen=True)
class AggregationRollup:
    """面向聚合题（计数/求和/列举）的完整时间线账本视图。"""

    entries: tuple[RollupEntry, ...]
    matched_predicates: tuple[str, ...]
    total_scanned: int
    truncated: bool = False


def _stem_en(word: str) -> str:
    if word in _STEM_MAP:
        return _STEM_MAP[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in ("s", "x", "z", "h"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    if len(word) > 5 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    return word


@functools.lru_cache(maxsize=2048)
def _pred_tokens(predicate: str) -> frozenset[str]:
    """缓存谓词词元集（单空间几千条事实往往只共享几十个谓词，避免重复正则分词）。"""
    return frozenset(_tokens(predicate.replace("_", " ")))


def _tokens(text: str) -> set[str]:
    norm = cue_text(text.lower())
    out: set[str] = set()
    for w in _EN_WORD.findall(norm):
        if w in _EN_STOP:
            continue
        stemmed = _stem_en(w)
        if stemmed not in _EN_STOP and len(stemmed) >= 2:
            out.add(stemmed)
    for run in _ZH_RUN.findall(norm):
        if len(run) <= 4 and run not in _ZH_STOP:
            out.add(run)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _ZH_STOP:
                out.add(bg)
    return out


def _norm_key(text: str) -> str:
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def _estimate_tokens(text: str) -> int:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return max(1, cjk + (len(text) - cjk + 3) // 4)


def _fact_moment(fact: Fact) -> datetime:
    if fact.valid_from:
        try:
            return partial_date_start(fact.valid_from)
        except ValueError:
            pass
    return fact.recorded_at.replace(tzinfo=None)


class RollupIndex:
    """空间级结构化聚合倒排索引（v0.15）：按 `derived_version` 缓存复用。

    建索引时预计算每条事实的 `(subject_lower, predicate_lower)` 桶、谓词词元倒排与正文词元倒排；
    查询时只访问词面命中或展开桶内的少量候选事实（例如 5,000 条中仅 20–50 条），避免每次
    查询重复从 SQLite 构造全部 Pydantic `Fact` 并全表正则分词。
    """

    def __init__(self, facts: Sequence[Fact]) -> None:
        self.facts: tuple[Fact, ...] = tuple(facts)
        buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
        pred_token_to_buckets: dict[str, set[tuple[str, str]]] = defaultdict(set)
        body_postings: dict[str, list[int]] = defaultdict(list)
        pred_tokens_by_idx: list[frozenset[str]] = []
        body_tokens_by_idx: list[frozenset[str]] = []
        buckets_by_idx: list[tuple[str, str]] = []
        norm_obj_by_idx: list[str] = []
        moment_by_idx: list[datetime] = []

        for idx, fact in enumerate(self.facts):
            bucket = (fact.subject.lower(), fact.predicate.lower())
            buckets[bucket].append(idx)
            buckets_by_idx.append(bucket)
            ptoks = _pred_tokens(fact.predicate)
            pred_tokens_by_idx.append(ptoks)
            for tok in ptoks:
                pred_token_to_buckets[tok].add(bucket)
            btoks = frozenset(_tokens(f"{fact.object} {fact.statement}"))
            body_tokens_by_idx.append(btoks)
            for tok in btoks:
                body_postings[tok].append(idx)
            norm_obj_by_idx.append(_norm_key(fact.object) or _norm_key(fact.statement))
            moment_by_idx.append(_fact_moment(fact))

        self._buckets: dict[tuple[str, str], tuple[int, ...]] = {
            k: tuple(v) for k, v in buckets.items()
        }
        self._pred_token_to_buckets: dict[str, frozenset[tuple[str, str]]] = {
            k: frozenset(v) for k, v in pred_token_to_buckets.items()
        }
        self._body_postings: dict[str, tuple[int, ...]] = {
            k: tuple(v) for k, v in body_postings.items()
        }
        self._pred_tokens = tuple(pred_tokens_by_idx)
        self._body_tokens = tuple(body_tokens_by_idx)
        self._buckets_by_idx = tuple(buckets_by_idx)
        self._norm_obj = tuple(norm_obj_by_idx)
        self._moments = tuple(moment_by_idx)
        self._current_non_neg = sum(1 for f in self.facts if f.is_current and not f.negated)
        self._current_all = sum(1 for f in self.facts if f.is_current)
        self._all_non_neg = sum(1 for f in self.facts if not f.negated)

    def _eligible(self, fact: Fact, *, wants_history: bool, wants_neg: bool) -> bool:
        return (wants_history or fact.is_current) and (wants_neg or not fact.negated)

    def query(
        self,
        query: QueryInfo,
        *,
        seed_facts: Sequence[FactHit] = (),
        hidden: Collection[str] = (),
        max_items: int = 40,
        max_tokens: int = 900,
    ) -> AggregationRollup | None:
        if not self.facts:
            return None
        hidden_set = frozenset(hidden) if hidden else frozenset()
        wants_neg = bool(_NEGATION_QUERY.search(query.text))
        wants_history = query.wants_history

        if not hidden_set:
            if wants_history:
                total_scanned = len(self.facts) if wants_neg else self._all_non_neg
            else:
                total_scanned = self._current_all if wants_neg else self._current_non_neg
        else:
            total_scanned = sum(
                1
                for f in self.facts
                if f.id not in hidden_set
                and self._eligible(f, wants_history=wants_history, wants_neg=wants_neg)
            )
        if total_scanned == 0:
            return None

        q_tokens = _tokens(query.text)
        if not q_tokens and not seed_facts:
            return None

        expanded_buckets: set[tuple[str, str]] = set()
        matched_predicates: set[str] = set()

        for tok in q_tokens:
            for bucket in self._pred_token_to_buckets.get(tok, ()):
                # 至少有一条有效事实在该桶中才展开
                for idx in self._buckets[bucket]:
                    fact = self.facts[idx]
                    if fact.id not in hidden_set and self._eligible(
                        fact, wants_history=wants_history, wants_neg=wants_neg
                    ):
                        expanded_buckets.add(bucket)
                        matched_predicates.add(fact.predicate)
                        break

        for rank, fh in enumerate(seed_facts):
            fact = fh.fact
            if fact.id in hidden_set:
                continue
            bucket = (fact.subject.lower(), fact.predicate.lower())
            seed_tokens = _tokens(
                f"{fact.predicate.replace('_', ' ')} {fact.object} {fact.statement}"
            )
            if seed_tokens & q_tokens:
                expanded_buckets.add(bucket)
                matched_predicates.add(fact.predicate)
            elif rank < 2 and fh.score >= 0.45:
                b_indices = self._buckets.get(bucket, ())
                eligible_in_bucket = 0
                for idx in b_indices:
                    bf = self.facts[idx]
                    if bf.id not in hidden_set and self._eligible(
                        bf, wants_history=wants_history, wants_neg=wants_neg
                    ):
                        eligible_in_bucket += 1
                        if eligible_in_bucket >= 2:
                            expanded_buckets.add(bucket)
                            matched_predicates.add(fact.predicate)
                            break

        # 仅收集可能得分 > 0 的候选下标（展开桶 ∪ 正文词元倒排）
        candidate_indices: set[int] = set()
        for bucket in expanded_buckets:
            candidate_indices.update(self._buckets.get(bucket, ()))
        for tok in q_tokens:
            candidate_indices.update(self._body_postings.get(tok, ()))

        if not candidate_indices:
            return None

        seed_ids = {fh.fact.id for fh in seed_facts} if seed_facts else set()
        scored: list[tuple[float, int]] = []
        for idx in candidate_indices:
            fact = self.facts[idx]
            if fact.id in hidden_set or not self._eligible(
                fact, wants_history=wants_history, wants_neg=wants_neg
            ):
                continue
            bucket = self._buckets_by_idx[idx]
            score = 2.5 if bucket in expanded_buckets else 0.0
            pred_overlap = len(self._pred_tokens[idx] & q_tokens)
            body_overlap = len(self._body_tokens[idx] & q_tokens)
            score += 1.5 * pred_overlap + 1.0 * body_overlap
            if fact.id in seed_ids and score > 0.0:
                score += 0.5
            if score > 0.0:
                scored.append((score, idx))
                if pred_overlap > 0 or bucket in expanded_buckets:
                    matched_predicates.add(fact.predicate)

        if not scored:
            return None

        # 3. 跨会话去重：相同 (subject, predicate, normalized_object) 合并为一条并记提及次数
        dedup: dict[tuple[str, str, str], tuple[float, int, int]] = {}
        for score, idx in scored:
            fact = self.facts[idx]
            key = (self._buckets_by_idx[idx][0], self._buckets_by_idx[idx][1], self._norm_obj[idx])
            prev = dedup.get(key)
            if prev is None:
                dedup[key] = (score, idx, 1)
            else:
                prev_score, prev_idx, count = prev
                prev_fact = self.facts[prev_idx]
                keep_idx = prev_idx
                if (self._moments[idx], fact.recorded_at, fact.id) < (
                    self._moments[prev_idx],
                    prev_fact.recorded_at,
                    prev_fact.id,
                ):
                    keep_idx = idx
                dedup[key] = (max(prev_score, score), keep_idx, count + 1)

        ranked = sorted(
            dedup.values(),
            key=lambda item: (-item[0], self._moments[item[1]], self.facts[item[1]].id),
        )
        truncated = len(ranked) > max_items
        selected = ranked[:max_items]

        budgeted: list[tuple[int, int]] = []
        used_tokens = _estimate_tokens(ROLLUP_HEADER)
        for _score, idx, count in selected:
            fact = self.facts[idx]
            line_cost = _estimate_tokens(
                f"[r1] ({day(fact.recorded_at)}; {fact.predicate}) {fact.statement}"
            )
            if budgeted and used_tokens + line_cost > max_tokens:
                truncated = True
                break
            budgeted.append((idx, count))
            used_tokens += line_cost

        budgeted.sort(
            key=lambda pair: (
                self._moments[pair[0]],
                self.facts[pair[0]].recorded_at,
                self.facts[pair[0]].id,
            )
        )
        entries = tuple(
            RollupEntry(
                fact=self.facts[idx],
                mention_count=count,
                in_range=query.time_range is not None
                and query.time_range.contains(self._moments[idx]),
            )
            for idx, count in budgeted
        )
        return AggregationRollup(
            entries=entries,
            matched_predicates=tuple(sorted(matched_predicates)),
            total_scanned=total_scanned,
            truncated=truncated,
        )


def build_aggregation_rollup(
    facts: Sequence[Fact],
    query: QueryInfo,
    *,
    seed_facts: Sequence[FactHit] = (),
    hidden: Collection[str] = (),
    max_items: int = 40,
    max_tokens: int = 900,
) -> AggregationRollup | None:
    """为聚合类问题从空间全部事实里构建去重后的完整结构化账本。

    返回 None 表示空间里没有匹配的聚合事实（避免向非相关问题塞噪声）。
    """
    if not facts:
        return None
    hidden_set = set(hidden)
    wants_neg = bool(_NEGATION_QUERY.search(query.text))
    pool = [
        f
        for f in facts
        if f.id not in hidden_set
        and (query.wants_history or f.is_current)
        and (wants_neg or not f.negated)
    ]
    if not pool:
        return None

    q_tokens = _tokens(query.text)
    if not q_tokens and not seed_facts:
        return None

    # 统计 (subject, predicate) 桶大小，同时一次遍历完成谓词词面匹配（谓词经 LRU 缓存）
    bucket_counts: dict[tuple[str, str], int] = defaultdict(int)
    expanded_buckets: set[tuple[str, str]] = set()
    matched_predicates: set[str] = set()
    for f in pool:
        bucket = (f.subject.lower(), f.predicate.lower())
        bucket_counts[bucket] += 1
        if _pred_tokens(f.predicate) & q_tokens:
            expanded_buckets.add(bucket)
            matched_predicates.add(f.predicate)

    for rank, fh in enumerate(seed_facts):
        fact = fh.fact
        if fact.id in hidden_set:
            continue
        bucket = (fact.subject.lower(), fact.predicate.lower())
        seed_tokens = _tokens(f"{fact.predicate.replace('_', ' ')} {fact.object} {fact.statement}")
        # 种子事实与问题有词面重合，或 top-2 高分种子属于多值桶（>=2 条事实）时展开整个桶
        if (seed_tokens & q_tokens) or (
            rank < 2 and fh.score >= 0.45 and bucket_counts.get(bucket, 0) >= 2
        ):
            expanded_buckets.add(bucket)
            matched_predicates.add(fact.predicate)

    # 2. 对空间内全部候选事实打分：桶展开 + 谓词/宾语/陈述词面匹配
    scored: list[tuple[float, Fact]] = []
    seed_ids = {fh.fact.id for fh in seed_facts}
    for f in pool:
        bucket = (f.subject.lower(), f.predicate.lower())
        score = 2.5 if bucket in expanded_buckets else 0.0
        pred_overlap = len(_pred_tokens(f.predicate) & q_tokens)
        body_overlap = len(_tokens(f"{f.object} {f.statement}") & q_tokens)
        score += 1.5 * pred_overlap + 1.0 * body_overlap
        if f.id in seed_ids and score > 0.0:
            score += 0.5
        if score > 0.0:
            scored.append((score, f))
            if pred_overlap > 0 or bucket in expanded_buckets:
                matched_predicates.add(f.predicate)

    if not scored:
        return None

    # 3. 跨会话去重：相同 (subject, predicate, normalized_object) 合并为一条并记提及次数
    dedup: dict[tuple[str, str, str], tuple[float, Fact, int]] = {}
    for score, f in scored:
        obj_key = _norm_key(f.object) or _norm_key(f.statement)
        key = (f.subject.lower(), f.predicate.lower(), obj_key)
        prev = dedup.get(key)
        if prev is None:
            dedup[key] = (score, f, 1)
        else:
            prev_score, prev_fact, count = prev
            # 保留较早记录但优先选非空 valid_from 与较高分
            keep = prev_fact
            if (_fact_moment(f), f.recorded_at, f.id) < (
                _fact_moment(prev_fact),
                prev_fact.recorded_at,
                prev_fact.id,
            ):
                keep = f
            dedup[key] = (max(prev_score, score), keep, count + 1)

    # 按高分优先保留 Top-max_items，再按时间正序排列便于阅读器逐项计数/求和
    ranked = sorted(
        dedup.values(),
        key=lambda item: (-item[0], _fact_moment(item[1]), item[1].id),
    )
    truncated = len(ranked) > max_items
    selected = ranked[:max_items]

    # 二次按 token 预算截断（先按相关性顺序选入，保证预算内高相关事实不丢）
    budgeted: list[tuple[Fact, int]] = []
    used_tokens = _estimate_tokens(ROLLUP_HEADER)
    for _score, fact, count in selected:
        line_cost = _estimate_tokens(
            f"[r1] ({day(fact.recorded_at)}; {fact.predicate}) {fact.statement}"
        )
        if budgeted and used_tokens + line_cost > max_tokens:
            truncated = True
            break
        budgeted.append((fact, count))
        used_tokens += line_cost

    # 最终按事件/记录时间正序排布
    budgeted.sort(key=lambda pair: (_fact_moment(pair[0]), pair[0].recorded_at, pair[0].id))
    entries = tuple(
        RollupEntry(
            fact=fact,
            mention_count=count,
            in_range=query.time_range is not None and query.time_range.contains(_fact_moment(fact)),
        )
        for fact, count in budgeted
    )
    return AggregationRollup(
        entries=entries,
        matched_predicates=tuple(sorted(matched_predicates)),
        total_scanned=len(pool),
        truncated=truncated,
    )


def format_rollup(
    rollup: AggregationRollup,
    *,
    question_time: datetime | None = None,
    highlight: TimeRange | None = None,
) -> tuple[str, dict[str, str]]:
    """把聚合账本排成紧凑可读文本，返回（文本，引用编号 rN → fact.id）。"""
    refs: dict[str, str] = {}
    lines: list[str] = []
    for idx, entry in enumerate(rollup.entries, start=1):
        ref = f"r{idx}"
        fact = entry.fact
        refs[ref] = fact.id
        when = fact.valid_from or day(fact.recorded_at)
        notes = [when, fact.predicate]
        if question_time is not None:
            days = (question_time.date() - fact.recorded_at.date()).days
            notes.append(f"{days}d ago")
        if entry.mention_count > 1:
            notes.append(f"mentioned {entry.mention_count}x")
        mark = (
            " ★"
            if entry.in_range or (highlight is not None and highlight.contains(_fact_moment(fact)))
            else ""
        )
        lines.append(f"[{ref}] ({'; '.join(notes)}){mark} {fact.statement}")
    suffix = " (truncated to budget)" if rollup.truncated else ""
    header = f"{ROLLUP_HEADER}\nMatched {len(rollup.entries)} distinct item(s){suffix}:"
    return f"{header}\n" + "\n".join(lines), refs
