"""核心记忆（用户画像）：从事实表生成，不调用 LLM。

画像是"重要且当前有效的事实"的物化视图：事实一变就重新生成，因此画像永远不会和事实表矛盾，
也不会出现 LLM 改写时编造的内容。代价是行文不如 LLM 重写的段落流畅，但对 reader 来说，
逐条的事实陈述同样好用，而且每条都能追溯到来源（D-022）。
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime

from cuemem.core.models import CoreMemory, Entity, Fact

_CATEGORY_ORDER: tuple[tuple[str, str], ...] = (
    ("attribute", "Attributes"),
    ("preference", "Preferences"),
    ("plan", "Plans"),
    ("relationship", "Relationships"),
    ("possession", "Possessions"),
    ("event", "Events"),
    ("other", "Other"),
)


@dataclass(frozen=True)
class ProfileSection:
    """结构化用户画像中的一个语义分类小节（v0.18）。"""

    category: str
    title: str
    facts: tuple[Fact, ...]


@dataclass(frozen=True)
class StructuredProfile:
    """按语义类别分组、带事件时间标注的结构化用户画像（零 LLM 调用）。"""

    space_id: str
    sections: tuple[ProfileSection, ...]
    fact_ids: tuple[str, ...]
    text: str
    updated_at: datetime


def build_core_memory(
    space_id: str,
    facts: Sequence[Fact],
    people: Sequence[Entity],
    *,
    max_chars: int = 1600,
    min_importance: int = 4,
    now: datetime | None = None,
) -> CoreMemory:
    """选出参与者（用户本人或各位说话人）的重要、当前有效的事实，按重要度和新近程度排序，
    截断到 max_chars（约 400 tokens）。多位说话人时按人分组。"""
    person_ids = [p.id for p in people]
    names = {p.id: p.name for p in people}
    chosen = [
        f
        for f in facts
        if f.is_current and f.subject_id in names and f.importance >= min_importance
    ]
    chosen.sort(key=lambda f: (-f.importance, -f.recorded_at.timestamp(), f.id))
    lines: list[str] = []
    used: list[str] = []
    size = 0
    grouped = len({f.subject_id for f in chosen}) > 1
    by_person: dict[str, list[Fact]] = {pid: [] for pid in person_ids}
    for fact in chosen:
        line = f"- {fact.statement}"
        if size + len(line) + 1 > max_chars:
            continue
        size += len(line) + 1
        by_person[fact.subject_id].append(fact)
        used.append(fact.id)
    for pid in person_ids:
        if not by_person[pid]:
            continue
        if grouped:
            lines.append(f"{names[pid]}:")
        lines.extend(f"- {f.statement}" for f in by_person[pid])
    updated_at = now or max((f.recorded_at for f in chosen), default=datetime.now())
    return CoreMemory(
        space_id=space_id, text="\n".join(lines), fact_ids=used, updated_at=updated_at
    )


def _format_profile_line(fact: Fact, *, include_dates: bool) -> str:
    if not include_dates or (not fact.valid_from and not fact.valid_to):
        return f"- {fact.statement}"
    if fact.valid_from and fact.valid_to:
        tag = f"{fact.valid_from}..{fact.valid_to}"
    elif fact.valid_from:
        tag = f"since {fact.valid_from}"
    else:
        tag = f"until {fact.valid_to}"
    return f"- [{tag}] {fact.statement}"


def format_structured_profile(
    sections: Sequence[ProfileSection], *, include_dates: bool = True
) -> str:
    """将按类别分组的画像小节渲染为紧凑 Markdown。"""
    blocks: list[str] = []
    for section in sections:
        if not section.facts:
            continue
        lines = [f"### {section.title}"]
        lines.extend(_format_profile_line(f, include_dates=include_dates) for f in section.facts)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_structured_profile(
    space_id: str,
    facts: Sequence[Fact],
    people: Sequence[Entity] = (),
    *,
    max_chars: int = 2400,
    min_importance: int = 3,
    include_dates: bool = True,
    hidden_ids: Collection[str] = (),
    now: datetime | None = None,
) -> StructuredProfile:
    """从当前有效事实按语义类别构建结构化用户画像（v0.18，零 LLM 调用）。

    与 `build_core_memory`（保持原样不变）互补：支持按属性/偏好/计划/关系/物品/事件分组、
    可选事件时间标注、自动跳过过期事实，并在字符预算内优先保留高重要度与更新的事实。
    """
    hidden = set(hidden_ids) if hidden_ids else set()
    allowed_subjects = {p.id for p in people} if people else None
    chosen = [
        f
        for f in facts
        if f.is_current
        and f.importance >= min_importance
        and (not hidden or f.id not in hidden)
        and (allowed_subjects is None or f.subject_id in allowed_subjects)
    ]
    chosen.sort(key=lambda f: (-f.importance, -f.recorded_at.timestamp(), f.id))

    known_cats = {cat for cat, _ in _CATEGORY_ORDER}
    buckets: dict[str, list[Fact]] = {cat: [] for cat, _ in _CATEGORY_ORDER}
    used_ids: list[str] = []
    size = 0
    seen_sections: set[str] = set()
    titles = dict(_CATEGORY_ORDER)
    for fact in chosen:
        cat = fact.category if fact.category in known_cats else "other"
        line = _format_profile_line(fact, include_dates=include_dates)
        # 首次开启某个类别小节时把标题开销算进字符预算
        header_cost = (len(f"### {titles[cat]}") + 3) if cat not in seen_sections else 0
        if size + header_cost + len(line) + 1 > max_chars:
            continue
        size += header_cost + len(line) + 1
        seen_sections.add(cat)
        buckets[cat].append(fact)
        used_ids.append(fact.id)

    sections = tuple(
        ProfileSection(category=cat, title=title, facts=tuple(buckets[cat]))
        for cat, title in _CATEGORY_ORDER
        if buckets[cat]
    )
    text = format_structured_profile(sections, include_dates=include_dates)
    updated_at = now or max((f.recorded_at for f in chosen), default=datetime.now())
    return StructuredProfile(
        space_id=space_id,
        sections=sections,
        fact_ids=tuple(used_ids),
        text=text,
        updated_at=updated_at,
    )
