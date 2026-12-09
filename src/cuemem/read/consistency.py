"""读取侧证据一致性与质量遥测（零 LLM 轻量模块，v0.13）。

提供三项无额外模型调用的读取侧能力：

1. `deduplicate_hits`：合并跨会话检索召回的精确/近重复对话片段（中英文词元 Jaccard），
   保留得分最高、时间最新的代表片段，避免同一信息挤占有限的上下文预算；
2. `detect_fact_conflicts`：基于 CueMem 双时间轴 + `cardinality` + `negated` 模型，
   检测尚未完成对账的当前有效事实冲突（单值谓词多值冲突、同三元组正反极性冲突）；
3. `evidence_quality_report`：面向可观测性与集成诊断的结构化 `MemoryView` 质量摘要。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from cuemem.core.models import Fact, FactHit, Hit

if TYPE_CHECKING:
    from cuemem.read.facts import MemoryView

_NON_ALNUM = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")
_EN_WORD = re.compile(r"[a-z0-9]{2,}")
_ZH_RUN = re.compile(r"[\u4e00-\u9fff]+")

ConflictKind = Literal["single_value", "negation"]


@dataclass(frozen=True)
class FactConflict:
    """一组尚未完成对账的当前有效冲突事实。"""

    kind: ConflictKind
    subject: str
    predicate: str
    fact_ids: tuple[str, ...]
    objects: tuple[str, ...]


def _norm(text: str) -> str:
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def _shingles_from_norm(norm: str) -> frozenset[str]:
    """从已归一化文本提取中英文统一词元集（英文词 + 中文 2-gram / 单字）。"""
    if not norm:
        return frozenset()
    tokens: set[str] = set(_EN_WORD.findall(norm))
    for run in _ZH_RUN.findall(norm):
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return frozenset(tokens)


def _shingles(text: str) -> frozenset[str]:
    """提取中英文统一词元集（英文词 + 中文 2-gram / 单字），用于近重复 Jaccard 判定。"""
    return _shingles_from_norm(_norm(text))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def deduplicate_hits(
    hits: Sequence[Hit],
    *,
    jaccard_threshold: float = 0.85,
) -> tuple[list[Hit], int]:
    """去除召回对话片段中的精确与近重复条目，返回 `(保留列表, 去重条数)`。

    按 `(score 降序, ts 降序, 原顺序)` 优先保留最高质量/最新代表，再按原始顺序输出。
    v0.15 采用严格等价的 Prefix-Filtering 倒排词元索引（数学无损）：若两集合 Jaccard >= T，
    二者按字典序排列的前 `|S| - ceil(T * |S|) + 1` 个前缀词元必至少共享一个词元，
    从而将 O(N²) 两两集合并集缩减为仅检验极少数候选。
    """
    if len(hits) <= 1:
        return list(hits), 0

    order = sorted(
        range(len(hits)),
        key=lambda i: (-hits[i].score, -hits[i].unit.ts.timestamp(), i),
    )
    use_prefix = jaccard_threshold > 0.0
    # 预先提取一次归一化文本与词元集，并统计词频 df：Prefix-Filtering 按 (df 升序, tok)
    # 排序（稀有词优先，Bayardo et al.），使前缀 postings 桶长度趋近 O(1) 且严格数学等价。
    norms: list[str] = []
    shingles_list: list[frozenset[str]] = []
    df: dict[str, int] = defaultdict(int)
    for hit in hits:
        norm = _norm(hit.unit.text)
        norms.append(norm)
        sh = _shingles_from_norm(norm)
        shingles_list.append(sh)
        if use_prefix and len(sh) >= 3:
            for tok in sh:
                df[tok] += 1

    kept_indices: list[int] = []
    kept_norms: set[str] = set()
    kept_shingles: list[frozenset[str]] = []
    prefix_postings: dict[str, list[int]] = defaultdict(list)

    for idx in order:
        norm = norms[idx]
        if norm and norm in kept_norms:
            continue
        shingles = shingles_list[idx]
        n_tok = len(shingles)
        duplicate = False
        prefix_tokens: list[str] = []
        if n_tok >= 3:
            if use_prefix:
                ordered_toks = sorted(shingles, key=lambda tok: (df[tok], tok))
                # 严格前缀长度：任何满足 J(A, B) >= T 的集合必至少与前 p_len 个最稀有词元相交
                p_len = max(1, n_tok - math.ceil(jaccard_threshold * n_tok) + 1)
                prefix_tokens = ordered_toks[:p_len]
                candidates: set[int] = set()
                for tok in prefix_tokens:
                    posted = prefix_postings.get(tok)
                    if posted:
                        candidates.update(posted)
                min_len = math.ceil(jaccard_threshold * n_tok)
                max_len = math.floor(n_tok / jaccard_threshold)
                for cid in candidates:
                    existing = kept_shingles[cid]
                    e_len = len(existing)
                    if (
                        min_len <= e_len <= max_len
                        and _jaccard(shingles, existing) >= jaccard_threshold
                    ):
                        duplicate = True
                        break
            else:
                for existing in kept_shingles:
                    if len(existing) >= 3 and _jaccard(shingles, existing) >= jaccard_threshold:
                        duplicate = True
                        break
        if duplicate:
            continue
        kept_pos = len(kept_shingles)
        kept_indices.append(idx)
        if norm:
            kept_norms.add(norm)
        kept_shingles.append(shingles)
        if n_tok >= 3 and use_prefix:
            for tok in prefix_tokens:
                prefix_postings[tok].append(kept_pos)

    kept_indices.sort()
    kept = [hits[i] for i in kept_indices]
    return kept, len(hits) - len(kept)


def detect_fact_conflicts(facts: Sequence[FactHit | Fact]) -> list[FactConflict]:
    """检测当前有效事实中尚未完成对账的两类冲突：

    1. `single_value`：同一 `(subject, predicate)` 存在多条 `cardinality == "single"`、
       非否定且归一化 `object` 不同的当前有效事实；
    2. `negation`：同一 `(subject, predicate, object)` 同时存在肯定与否定两条当前有效事实。
    """
    current: list[Fact] = []
    for item in facts:
        fact = item.fact if isinstance(item, FactHit) else item
        if fact.is_current:
            current.append(fact)

    by_sp_single: dict[tuple[str, str], list[Fact]] = defaultdict(list)
    by_spo: dict[tuple[str, str, str], list[Fact]] = defaultdict(list)

    for fact in current:
        subj = _norm(fact.subject)
        pred = _norm(fact.predicate)
        obj = _norm(fact.object)
        if not subj or not pred:
            continue
        if fact.cardinality == "single" and not fact.negated and obj:
            by_sp_single[(subj, pred)].append(fact)
        if obj:
            by_spo[(subj, pred, obj)].append(fact)

    conflicts: list[FactConflict] = []

    for group in by_sp_single.values():
        distinct_objs: dict[str, str] = {}
        for fact in group:
            key = _norm(fact.object)
            distinct_objs.setdefault(key, fact.object.strip())
        if len(distinct_objs) >= 2:
            conflicts.append(
                FactConflict(
                    kind="single_value",
                    subject=group[0].subject,
                    predicate=group[0].predicate,
                    fact_ids=tuple(f.id for f in group),
                    objects=tuple(distinct_objs.values()),
                )
            )

    for group in by_spo.values():
        has_pos = any(not f.negated for f in group)
        has_neg = any(f.negated for f in group)
        if has_pos and has_neg:
            conflicts.append(
                FactConflict(
                    kind="negation",
                    subject=group[0].subject,
                    predicate=group[0].predicate,
                    fact_ids=tuple(f.id for f in group),
                    objects=(group[0].object.strip(),),
                )
            )

    return conflicts


def evidence_quality_report(view: MemoryView) -> dict[str, Any]:
    """生成 `MemoryView` 的轻量质量与遥测报告（零 LLM 调用）。"""
    total_facts = len(view.facts)
    current_facts = sum(1 for fh in view.facts if fh.fact.is_current)
    conflicts = detect_fact_conflicts(view.facts)
    rollup_items = len(view.rollup.entries) if view.rollup is not None else 0
    return {
        "rounds": len(view.rounds),
        "facts": total_facts,
        "current_facts": current_facts,
        "current_fact_ratio": round(current_facts / total_facts, 4) if total_facts else 1.0,
        "conflict_count": len(conflicts),
        "conflicts": [
            {
                "kind": c.kind,
                "subject": c.subject,
                "predicate": c.predicate,
                "fact_ids": list(c.fact_ids),
                "objects": list(c.objects),
            }
            for c in conflicts
        ],
        "rollup_items": rollup_items,
        "attached_images": len(view.attach),
        "high_res_top1": bool(view.high_res_top1),
    }


CONFLICTS_HEADER = (
    "Unresolved fact conflicts detected among current facts "
    "(prefer the most recently recorded fact and note the contradiction if relevant):"
)


def format_conflicts(conflicts: Sequence[FactConflict]) -> str:
    """将未对账冲突事实排成紧凑提示块，注入 `memory_blocks` 供 Reader/Agent 裁决。"""
    lines = [CONFLICTS_HEADER]
    for conflict in conflicts:
        ids = ", ".join(conflict.fact_ids)
        if conflict.kind == "single_value":
            vals = " | ".join(conflict.objects)
            lines.append(
                f"- {conflict.subject} · {conflict.predicate}: "
                f"conflicting current values [{vals}] (ids: {ids})"
            )
        else:
            obj = conflict.objects[0] if conflict.objects else ""
            lines.append(
                f"- {conflict.subject} · {conflict.predicate}: "
                f'both asserted and negated for "{obj}" (ids: {ids})'
            )
    return "\n".join(lines)


def apply_recency_decay(
    hits: Sequence[Hit],
    now: datetime,
    half_life_days: float,
) -> list[Hit]:
    """按指数半衰期对召回对话片段施加温和的时间新近性重排（零 LLM 调用）。

    衰减因子落在 `(0.5, 1.0]`：`score * (0.5 + 0.5 * 0.5**(age_days / half_life_days))`。
    既保证语义相关性主导排名，又让同分或相近相关度的最新对话优先排在前列；调用方应在
    非历史/非指定时间区间查询上启用。
    """
    if len(hits) <= 1 or half_life_days <= 0:
        return list(hits)
    ref = now.replace(tzinfo=None)
    rescored: list[tuple[float, float, str, Hit]] = []
    for hit in hits:
        ts = hit.unit.ts.replace(tzinfo=None)
        age_days = max(0.0, (ref - ts).total_seconds() / 86400.0)
        factor = 0.5 + 0.5 * (0.5 ** (age_days / half_life_days))
        boosted = hit.score * factor
        rescored.append((boosted, ts.timestamp(), hit.unit.id, hit))
    rescored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [
        hit.model_copy(update={"score": boosted, "rank": rank})
        for rank, (boosted, _, _, hit) in enumerate(rescored, start=1)
    ]
