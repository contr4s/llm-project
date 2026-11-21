"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult


def _add_node(graph: nx.DiGraph, entity: Entity, chunk_id: str) -> None:
    if entity.node_id not in graph:
        graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=[])
    sources = graph.nodes[entity.node_id]["sources"]
    if chunk_id not in sources:
        sources.append(chunk_id)


def _resolve_replacements(graph: nx.DiGraph) -> int:
    """Убирает встречные REPLACED_BY и возвращает число конфликтов."""
    pairs: dict[frozenset[str], dict[tuple[str, str], int]] = {}
    for source, target, data in list(graph.edges(data=True)):
        if data.get("type") != "REPLACED_BY":
            continue
        if not (source.startswith("Part:") and target.startswith("Part:")):
            continue
        key = frozenset((source, target))
        pairs.setdefault(key, {})[(source, target)] = int(data.get("weight", 1))

    conflicts = 0
    for directions in pairs.values():
        if len(directions) < 2:
            continue
        conflicts += 1
        (first, first_weight), (second, second_weight) = list(directions.items())[:2]
        if first_weight > second_weight:
            graph.remove_edge(*second)
        elif second_weight > first_weight:
            graph.remove_edge(*first)
        else:
            graph.remove_edge(*first)
            graph.remove_edge(*second)
    return conflicts


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    graph = nx.DiGraph(conflicts=0)
    edge_types: dict[tuple[str, str], str] = {}
    edge_sources: dict[tuple[str, str], set[str]] = {}

    for result in results:
        for entity in result.entities:
            _add_node(graph, entity, result.chunk_id)
        for relation in result.relations:
            if not relation.matches_schema():
                continue
            _add_node(graph, relation.subject, result.chunk_id)
            _add_node(graph, relation.object, result.chunk_id)
            key = (relation.subject.node_id, relation.object.node_id)
            edge_types[key] = relation.type
            edge_sources.setdefault(key, set()).add(result.chunk_id)

    for (source, target), sources in edge_sources.items():
        graph.add_edge(
            source,
            target,
            type=edge_types[(source, target)],
            weight=len(sources),
            sources=sorted(sources),
        )

    for node in graph.nodes:
        graph.nodes[node]["sources"] = sorted(set(graph.nodes[node]["sources"]))

    graph.graph["conflicts"] = _resolve_replacements(graph)
    return graph
