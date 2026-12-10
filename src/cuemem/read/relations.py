"""实体关系与共现图谱探索（v0.18，零 LLM 调用）。

基于数据库里已抽取的实体与双时间轴事实，为指定实体重建 1-hop 直接关系邻居与可选的
2-hop 桥接关系邻居：
- 同时结合 `subject_id`、`entity_ids` 以及 `object` 名称/别名解析（避免单边缺失导致断链）；
- 区分当前有效事实与历史已取代事实，自动避开过期记忆（`hidden_ids`）；
- 完全确定性、零 LLM 调用，适合实体画像、知识图谱可视化、多跳推理辅助与运维检查。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import datetime

from cuemem.core.models import Entity, Fact
from cuemem.store.sqlite import MemoryDB


@dataclass(frozen=True)
class RelatedEntity:
    """与目标实体存在直接（1-hop）或桥接（2-hop）关联的邻居实体。"""

    entity: Entity
    hops: int
    weight: float
    shared_fact_ids: tuple[str, ...]
    current_fact_count: int
    historical_fact_count: int
    predicates: tuple[str, ...]
    shared_sessions: tuple[str, ...]
    latest_seen: datetime | None
    via: tuple[str, ...] = ()
    sample_statements: tuple[str, ...] = ()


@dataclass(frozen=True)
class EntityNeighborhood:
    """目标实体的关系邻域视图。"""

    space_id: str
    query: str
    entity: Entity | None
    neighbors: tuple[RelatedEntity, ...]
    fact_count: int
    truncated: bool = False


@dataclass
class _EdgeStats:
    weight: float = 0.0
    fact_ids: list[str] = field(default_factory=list)
    current_count: int = 0
    historical_count: int = 0
    predicates: list[str] = field(default_factory=list)
    sessions: list[str] = field(default_factory=list)
    latest_seen: datetime | None = None
    statements: list[tuple[int, float, str]] = field(default_factory=list)

    def add(self, fact: Fact) -> None:
        self.fact_ids.append(fact.id)
        if fact.is_current:
            self.current_count += 1
            base = 1.0
        else:
            self.historical_count += 1
            base = 0.4
        self.weight += base * (0.6 + 0.1 * fact.importance)
        if fact.predicate and fact.predicate not in self.predicates:
            self.predicates.append(fact.predicate)
        if fact.session_id and fact.session_id not in self.sessions:
            self.sessions.append(fact.session_id)
        if self.latest_seen is None or fact.recorded_at > self.latest_seen:
            self.latest_seen = fact.recorded_at
        self.statements.append(
            (1 if fact.is_current else 0, fact.recorded_at.timestamp(), fact.statement)
        )


def _resolve_entity(entities: list[Entity], query: str) -> Entity | None:
    needle = query.strip()
    if not needle:
        return None
    low = needle.lower()
    for ent in entities:
        if ent.id == needle:
            return ent
    exact_name = [ent for ent in entities if ent.name.strip().lower() == low]
    if exact_name:
        exact_name.sort(key=lambda e: (-e.mentions, e.first_seen, e.id))
        return exact_name[0]
    exact_alias = [ent for ent in entities if any(a.strip().lower() == low for a in ent.aliases)]
    if exact_alias:
        exact_alias.sort(key=lambda e: (-e.mentions, e.first_seen, e.id))
        return exact_alias[0]
    partial = [
        ent
        for ent in entities
        if low in ent.name.lower() or any(low in a.lower() for a in ent.aliases)
    ]
    if partial:
        partial.sort(key=lambda e: (-e.mentions, len(e.name), e.first_seen, e.id))
        return partial[0]
    return None


def _unambiguous_name_map(entities: list[Entity]) -> dict[str, str]:
    """把无歧义的小写实体名与别名映射到实体 ID，用于补全仅出现在 fact.object 中的实体引用。"""
    buckets: dict[str, set[str]] = defaultdict(set)
    for ent in entities:
        for raw in (ent.name, *ent.aliases):
            key = raw.strip().lower()
            if len(key) >= 2:
                buckets[key].add(ent.id)
    return {key: next(iter(eids)) for key, eids in buckets.items() if len(eids) == 1}


def _top_statements(items: list[tuple[int, float, str]], cap: int = 3) -> tuple[str, ...]:
    ordered = sorted(items, key=lambda row: (-row[0], -row[1], row[2]))
    out: list[str] = []
    seen: set[str] = set()
    for _, _, stmt in ordered:
        if stmt not in seen:
            seen.add(stmt)
            out.append(stmt)
            if len(out) >= cap:
                break
    return tuple(out)


def explore_entity_relations(
    db: MemoryDB,
    space_id: str,
    entity: str,
    *,
    max_hops: int = 1,
    current_only: bool = False,
    limit: int = 20,
    hidden_ids: Collection[str] = (),
) -> EntityNeighborhood:
    """探索指定实体的 1-hop / 2-hop 关系邻域（零 LLM 调用）。

    Args:
        db: 记忆数据库实例。
        space_id: 记忆空间 ID。
        entity: 实体 ID、名称或别名（大小写不敏感）。
        max_hops: 最大跳数（1 或 2；小于 1 时按 1，大于 2 时按 2）。
        current_only: 为 True 时只纳入当前有效事实，忽略已被取代的历史事实。
        limit: 最多返回的邻居实体个数。
        hidden_ids: 需要排除的过期事实 ID 集合。
    """
    hops_cap = 2 if max_hops >= 2 else 1
    entities = db.get_entities(space_id)
    target = _resolve_entity(entities, entity)
    if target is None:
        return EntityNeighborhood(
            space_id=space_id,
            query=entity,
            entity=None,
            neighbors=(),
            fact_count=0,
            truncated=False,
        )

    hidden = set(hidden_ids) if hidden_ids else set()
    facts = [
        f
        for f in db.get_facts(space_id, current_only=current_only)
        if not hidden or f.id not in hidden
    ]
    by_id = {e.id: e for e in entities}
    name_map = _unambiguous_name_map(entities)

    adj: dict[str, dict[str, _EdgeStats]] = defaultdict(dict)
    for fact in facts:
        participants: set[str] = set()
        if fact.subject_id in by_id:
            participants.add(fact.subject_id)
        for eid in fact.entity_ids:
            if eid in by_id:
                participants.add(eid)
        obj_key = fact.object.strip().lower()
        if obj_key:
            matched = name_map.get(obj_key)
            if matched is not None:
                participants.add(matched)
        if len(participants) < 2:
            continue
        ordered = sorted(participants)
        for i, left in enumerate(ordered):
            for right in ordered[i + 1 :]:
                edge_lr = adj[left].get(right)
                if edge_lr is None:
                    edge_lr = _EdgeStats()
                    adj[left][right] = edge_lr
                    adj[right][left] = edge_lr
                edge_lr.add(fact)

    results: list[RelatedEntity] = []
    direct = adj.get(target.id, {})
    for nbr_id, stats in direct.items():
        results.append(
            RelatedEntity(
                entity=by_id[nbr_id],
                hops=1,
                weight=round(stats.weight, 4),
                shared_fact_ids=tuple(dict.fromkeys(stats.fact_ids)),
                current_fact_count=stats.current_count,
                historical_fact_count=stats.historical_count,
                predicates=tuple(stats.predicates),
                shared_sessions=tuple(stats.sessions),
                latest_seen=stats.latest_seen,
                via=(),
                sample_statements=_top_statements(stats.statements),
            )
        )

    if hops_cap >= 2 and direct:
        # 2-hop 桥接聚合：target --(e1)--> mid --(e2)--> nbr
        bridge_weight: dict[str, float] = defaultdict(float)
        bridge_via: dict[str, list[tuple[float, str]]] = defaultdict(list)
        bridge_facts: dict[str, list[str]] = defaultdict(list)
        bridge_preds: dict[str, list[str]] = defaultdict(list)
        bridge_sessions: dict[str, list[str]] = defaultdict(list)
        bridge_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        bridge_latest: dict[str, datetime | None] = {}
        bridge_stmts: dict[str, list[tuple[int, float, str]]] = defaultdict(list)

        for mid_id, e1 in direct.items():
            mid_name = by_id[mid_id].name
            for nbr_id, e2 in adj.get(mid_id, {}).items():
                if nbr_id == target.id or nbr_id in direct:
                    continue
                step_w = min(e1.weight, e2.weight) * 0.5
                bridge_weight[nbr_id] += step_w
                bridge_via[nbr_id].append((step_w, mid_name))
                bridge_facts[nbr_id].extend(e2.fact_ids)
                for p in e2.predicates:
                    if p not in bridge_preds[nbr_id]:
                        bridge_preds[nbr_id].append(p)
                for s in e2.sessions:
                    if s not in bridge_sessions[nbr_id]:
                        bridge_sessions[nbr_id].append(s)
                bridge_counts[nbr_id][0] += e2.current_count
                bridge_counts[nbr_id][1] += e2.historical_count
                prev_dt = bridge_latest.get(nbr_id)
                if e2.latest_seen is not None and (prev_dt is None or e2.latest_seen > prev_dt):
                    bridge_latest[nbr_id] = e2.latest_seen
                bridge_stmts[nbr_id].extend(e2.statements)

        for nbr_id, total_w in bridge_weight.items():
            vias = tuple(
                dict.fromkeys(
                    name
                    for _, name in sorted(bridge_via[nbr_id], key=lambda item: (-item[0], item[1]))
                )
            )
            results.append(
                RelatedEntity(
                    entity=by_id[nbr_id],
                    hops=2,
                    weight=round(total_w, 4),
                    shared_fact_ids=tuple(dict.fromkeys(bridge_facts[nbr_id])),
                    current_fact_count=bridge_counts[nbr_id][0],
                    historical_fact_count=bridge_counts[nbr_id][1],
                    predicates=tuple(bridge_preds[nbr_id]),
                    shared_sessions=tuple(bridge_sessions[nbr_id]),
                    latest_seen=bridge_latest.get(nbr_id),
                    via=vias,
                    sample_statements=_top_statements(bridge_stmts[nbr_id]),
                )
            )

    results.sort(
        key=lambda item: (
            item.hops,
            -item.weight,
            -item.current_fact_count,
            item.entity.name.lower(),
            item.entity.id,
        )
    )
    cap = max(0, limit)
    truncated = len(results) > cap
    return EntityNeighborhood(
        space_id=space_id,
        query=entity,
        entity=target,
        neighbors=tuple(results[:cap]),
        fact_count=len(facts),
        truncated=truncated,
    )


def format_relations(neighborhood: EntityNeighborhood, *, max_items: int = 12) -> str:
    """将实体关系邻域格式化为紧凑易读的 Markdown 摘要。"""
    if neighborhood.entity is None:
        return f"Entity not found: {neighborhood.query}"
    ent = neighborhood.entity
    aliases = f" (aliases: {', '.join(ent.aliases)})" if ent.aliases else ""
    header = f"## Relations for {ent.name} [{ent.type}]{aliases}"
    if not neighborhood.neighbors:
        return f"{header}\n(No related entities found.)"
    lines = [header]
    shown = neighborhood.neighbors[: max(0, max_items)]
    for rel in shown:
        preds = ", ".join(rel.predicates[:4]) if rel.predicates else "co_mentioned"
        via = f" via {', '.join(rel.via[:2])}" if rel.via else ""
        counts = f"{rel.current_fact_count} current"
        if rel.historical_fact_count:
            counts += f", {rel.historical_fact_count} historical"
        sample = f" — {rel.sample_statements[0]}" if rel.sample_statements else ""
        lines.append(
            f"- [{rel.hops}-hop{via}] {rel.entity.name} ({rel.entity.type}) "
            f"[{preds}] ({counts}; score={rel.weight:.2f}){sample}"
        )
    omitted = len(neighborhood.neighbors) - len(shown)
    if omitted > 0 or neighborhood.truncated:
        lines.append("... (more related entities omitted)")
    return "\n".join(lines)
