"""双时间轴实体演进视图（零 LLM 读取侧能力，v0.17）。

面向"某个实体/主题随时间如何演变"的检索与审计需求，直接从本地 SQLite 的实体表与双时间轴
事实表重建按事件时间排列的完整时间线：

- 实体与别名解析：大小写不敏感匹配 `entities.name`、`entities.aliases` 以及 `facts.subject`；
- 双时间轴排序与演进串联：优先按 `valid_from`（缺失时用 `recorded_at` 日期）正序排布，
  区分 `current`（当前有效）、`updated`（现实变化被取代）与 `corrected`（认知更正被取代），
  并串联后继事实的陈述 `superseded_to`；
- 过期与时间窗过滤：支持 `hidden_ids`（隐藏过期记忆）与 `[since, until]` 闭区间过滤；
- 冲突叠加：自动复用 `detect_fact_conflicts` 标注该实体当前有效事实中的未对账冲突。
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

from cuemem.core.models import Fact
from cuemem.core.timeutil import day, partial_date_start
from cuemem.read.consistency import FactConflict, detect_fact_conflicts
from cuemem.store.sqlite import MemoryDB

EventStatus = Literal["current", "updated", "corrected"]


@dataclass(frozen=True)
class TimelineEvent:
    """实体时间线上的单条演进记录。"""

    fact_id: str
    event_date: str
    recorded_at: str
    valid_from: str | None
    valid_to: str | None
    subject: str
    predicate: str
    object: str
    statement: str
    category: str
    status: EventStatus
    superseded_by: str | None = None
    superseded_to: str | None = None
    negated: bool = False
    importance: int = 3
    session_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "event_date": self.event_date,
            "recorded_at": self.recorded_at,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "statement": self.statement,
            "category": self.category,
            "status": self.status,
            "superseded_by": self.superseded_by,
            "superseded_to": self.superseded_to,
            "negated": self.negated,
            "importance": self.importance,
            "session_id": self.session_id,
        }


@dataclass(frozen=True)
class EntityTimeline:
    """单个实体（或其别名集合）的完整双时间轴演进报告。"""

    query: str
    resolved_entities: tuple[str, ...]
    aliases: tuple[str, ...]
    entries: tuple[TimelineEvent, ...]
    conflicts: tuple[FactConflict, ...]
    current_count: int
    superseded_count: int
    earliest_date: str | None
    latest_date: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "resolved_entities": list(self.resolved_entities),
            "aliases": list(self.aliases),
            "entries": [entry.to_dict() for entry in self.entries],
            "conflicts": [
                {
                    "kind": c.kind,
                    "subject": c.subject,
                    "predicate": c.predicate,
                    "fact_ids": list(c.fact_ids),
                    "objects": list(c.objects),
                }
                for c in self.conflicts
            ],
            "current_count": self.current_count,
            "superseded_count": self.superseded_count,
            "earliest_date": self.earliest_date,
            "latest_date": self.latest_date,
        }


def _norm_key(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _parse_bound(bound: date | datetime | str | None, *, end: bool = False) -> datetime | None:
    if bound is None:
        return None
    if isinstance(bound, datetime):
        return bound.replace(tzinfo=None)
    if isinstance(bound, date):
        return (
            datetime(bound.year, bound.month, bound.day, 23, 59, 59)
            if end
            else datetime(bound.year, bound.month, bound.day)
        )
    text = bound.strip()
    if not text:
        return None
    if len(text) == 4 and text.isdigit():
        year = int(text)
        return datetime(year, 12, 31, 23, 59, 59) if end else datetime(year, 1, 1)
    if len(text) == 7 and text[4] == "-":
        start = partial_date_start(text)
        if not end:
            return start
        if start.month == 12:
            return datetime(start.year, 12, 31, 23, 59, 59)
        return datetime(start.year, start.month + 1, 1)
    if len(text) == 10:
        dt = partial_date_start(text)
        return dt.replace(hour=23, minute=59, second=59) if end else dt
    return datetime.fromisoformat(text).replace(tzinfo=None)


def _event_moment(fact: Fact) -> tuple[datetime, str]:
    if fact.valid_from:
        try:
            return partial_date_start(fact.valid_from), fact.valid_from
        except ValueError:
            pass
    recorded = fact.recorded_at.replace(tzinfo=None)
    return recorded, day(fact.recorded_at)


def _fact_status(fact: Fact) -> EventStatus:
    if fact.is_current:
        return "current"
    if fact.supersede_reason == "corrected":
        return "corrected"
    return "updated"


def build_entity_timeline(
    db: MemoryDB,
    space_id: str,
    entity: str,
    *,
    since: date | datetime | str | None = None,
    until: date | datetime | str | None = None,
    include_superseded: bool = True,
    hidden_ids: Collection[str] = (),
) -> EntityTimeline:
    """从本地存储重建指定实体的双时间轴演进视图（零 LLM 调用）。"""
    target = _norm_key(entity)
    if not target:
        return EntityTimeline(
            query=entity,
            resolved_entities=(),
            aliases=(),
            entries=(),
            conflicts=(),
            current_count=0,
            superseded_count=0,
            earliest_date=None,
            latest_date=None,
        )

    hidden = set(hidden_ids) if hidden_ids else set()
    since_dt = _parse_bound(since, end=False)
    until_dt = _parse_bound(until, end=True)

    entities = db.get_entities(space_id)
    matched_entity_ids: set[str] = set()
    resolved_names: list[str] = []
    aliases: list[str] = []
    name_keys: set[str] = {target}

    for ent in entities:
        keys = {_norm_key(ent.name), *(_norm_key(a) for a in ent.aliases if a.strip())}
        if target in keys:
            matched_entity_ids.add(ent.id)
            resolved_names.append(ent.name)
            name_keys.update(keys)
            for alias in ent.aliases:
                if alias.strip() and alias not in aliases and alias != ent.name:
                    aliases.append(alias)

    all_facts = db.get_facts(space_id)
    by_id = {f.id: f for f in all_facts if f.id not in hidden}

    matched_facts: list[Fact] = []
    for fact in by_id.values():
        if (
            fact.subject_id in matched_entity_ids
            or _norm_key(fact.subject) in name_keys
            or (matched_entity_ids and any(eid in matched_entity_ids for eid in fact.entity_ids))
        ):
            matched_facts.append(fact)

    if not resolved_names and matched_facts:
        for fact in matched_facts:
            if _norm_key(fact.subject) == target and fact.subject not in resolved_names:
                resolved_names.append(fact.subject)

    # 冲突检测始终基于该实体全部当前有效事实（不受 include_superseded 影响）
    current_facts = [f for f in matched_facts if f.is_current]
    conflicts = tuple(detect_fact_conflicts(current_facts))

    filtered: list[tuple[datetime, str, Fact]] = []
    for fact in matched_facts:
        if not include_superseded and not fact.is_current:
            continue
        moment, label = _event_moment(fact)
        if since_dt is not None and moment < since_dt:
            continue
        if until_dt is not None and moment > until_dt:
            continue
        filtered.append((moment, label, fact))

    filtered.sort(key=lambda item: (item[0], item[2].recorded_at, item[2].id))

    entries: list[TimelineEvent] = []
    current_count = 0
    superseded_count = 0
    for _moment, label, fact in filtered:
        status = _fact_status(fact)
        if status == "current":
            current_count += 1
        else:
            superseded_count += 1
        successor = by_id.get(fact.superseded_by) if fact.superseded_by else None
        entries.append(
            TimelineEvent(
                fact_id=fact.id,
                event_date=label,
                recorded_at=day(fact.recorded_at),
                valid_from=fact.valid_from,
                valid_to=fact.valid_to,
                subject=fact.subject,
                predicate=fact.predicate,
                object=fact.object,
                statement=fact.statement,
                category=fact.category,
                status=status,
                superseded_by=fact.superseded_by if successor is not None else None,
                superseded_to=successor.statement if successor is not None else None,
                negated=fact.negated,
                importance=fact.importance,
                session_id=fact.session_id,
            )
        )

    return EntityTimeline(
        query=entity,
        resolved_entities=tuple(resolved_names),
        aliases=tuple(aliases),
        entries=tuple(entries),
        conflicts=conflicts,
        current_count=current_count,
        superseded_count=superseded_count,
        earliest_date=entries[0].event_date if entries else None,
        latest_date=entries[-1].event_date if entries else None,
    )


def format_timeline(timeline: EntityTimeline) -> str:
    """将 `EntityTimeline` 排成紧凑、人类与 LLM 均易读的时间线文本。"""
    title = ", ".join(timeline.resolved_entities) if timeline.resolved_entities else timeline.query
    if not timeline.entries:
        return f"Timeline for {title}: no matching facts found."
    header = (
        f"Timeline for {title} "
        f"({timeline.current_count} current, {timeline.superseded_count} historical; "
        f"{timeline.earliest_date} .. {timeline.latest_date}):"
    )
    lines = [header]
    if timeline.aliases:
        lines.append(f"Aliases: {', '.join(timeline.aliases)}")
    for idx, entry in enumerate(timeline.entries, start=1):
        meta = [entry.event_date, entry.status]
        if entry.valid_to:
            meta.append(f"until {entry.valid_to}")
        suffix = f" -> {entry.superseded_to}" if entry.superseded_to else ""
        lines.append(f"[t{idx}] ({'; '.join(meta)}) {entry.statement}{suffix}")
    if timeline.conflicts:
        lines.append(f"Unresolved conflicts ({len(timeline.conflicts)}):")
        for conflict in timeline.conflicts:
            vals = " | ".join(conflict.objects)
            lines.append(f"  - {conflict.kind}: {conflict.subject} · {conflict.predicate} [{vals}]")
    return "\n".join(lines)
