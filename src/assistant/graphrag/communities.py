"""Сообщества графа и их сводки. Требование FR-3."""

from collections import defaultdict

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

SEED = 42


def _label(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node].get("name") or node.split(":", 1)[-1]


def _node_type(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node].get("type") or node.split(":", 1)[0]


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    if graph.number_of_nodes() == 0:
        return []
    undirected = graph.to_undirected()
    raw = nx.community.louvain_communities(undirected, weight="weight", seed=SEED)
    ordered = sorted((sorted(nodes) for nodes in raw), key=lambda nodes: nodes[0])
    return [Community(community_id, nodes) for community_id, nodes in enumerate(ordered)]


def _community_stats(community: Community, graph: nx.DiGraph) -> str:
    nodes = [node for node in community.nodes if node in graph]
    node_set = set(nodes)
    by_type: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        by_type[_node_type(graph, node)].append(_label(graph, node))

    node_lines = [
        f"{entity_type}: {', '.join(sorted(names))}"
        for entity_type, names in sorted(by_type.items())
    ]

    edges = [
        (source, target, data)
        for source, target, data in graph.edges(data=True)
        if source in node_set and target in node_set
    ]
    ranked = sorted(edges, key=lambda item: int(item[2].get("weight", 1)), reverse=True)
    edge_lines = [
        f"{_label(graph, source)} -{data.get('type')}({data.get('weight', 1)})-> {_label(graph, target)}"
        for source, target, data in ranked[:160]
    ]

    failures = [
        (source, target, int(data.get("weight", 1)))
        for source, target, data in edges
        if data.get("type") == "FAILED"
    ]
    failures.sort(key=lambda item: item[2], reverse=True)
    failure_lines = [
        f"{_label(graph, source)} -FAILED({weight})-> {_label(graph, target)}"
        for source, target, weight in failures[:10]
    ]

    model_to_line = {
        source: target
        for source, target, data in graph.edges(data=True)
        if data.get("type") == "BELONGS_TO" and source.startswith("Model:") and target.startswith("ProductLine:")
    }
    community_lines = {model_to_line[node] for node in nodes if node in model_to_line}
    line_component: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    line_model: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for source, target, weight in (
        (source, target, int(data.get("weight", 1)))
        for source, target, data in graph.edges(data=True)
        if data.get("type") == "FAILED"
    ):
        line = model_to_line.get(source)
        if line not in community_lines:
            continue
        line_component[line][_label(graph, target)] += weight
        line_model[line][_label(graph, source)] += weight

    line_lines = []
    for line in sorted(line_component):
        components = sorted(line_component[line].items(), key=lambda item: item[1], reverse=True)
        models = sorted(line_model[line].items(), key=lambda item: item[1], reverse=True)
        line_lines.append(
            f"{line}: отказы узлов — "
            + ", ".join(f"{name}: {count}" for name, count in components[:6])
        )
        line_lines.append(
            f"{line}: отказы моделей — " + ", ".join(f"{name}: {count}" for name, count in models[:6])
        )

    models_by_part: dict[str, list[str]] = defaultdict(list)
    for source, target, data in graph.edges(data=True):
        if data.get("type") == "HAS_PART" and source.startswith("Model:"):
            models_by_part[target].append(source)
    replacement_lines = []
    for source, target, data in graph.edges(data=True):
        if data.get("type") != "REPLACED_BY":
            continue
        installed = [
            model
            for model in models_by_part.get(source, [])
            if model_to_line.get(model) in community_lines
        ]
        if not installed:
            continue
        models = ", ".join(sorted({_label(graph, model) for model in installed}))
        replacement_lines.append(f"{_label(graph, source)} -> {_label(graph, target)} (стоит в: {models})")

    blocks = [
        "Узлы сообщества:\n" + ("\n".join(node_lines) or "нет"),
        "Связи (вес — число упоминаний):\n" + ("\n".join(edge_lines) or "нет"),
        "Самые частые отказы:\n" + ("\n".join(failure_lines) or "нет"),
        "Отказы по линейкам и моделям:\n" + ("\n".join(line_lines) or "нет"),
        "Снятые с производства детали и замены:\n" + ("\n".join(replacement_lines) or "нет"),
    ]
    return "\n\n".join(blocks)


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    stats = _community_stats(community, graph)
    messages = [
        {
            "role": "system",
            "content": (
                "Ты пишешь краткую сводку сообщества графа знаний сервисной службы «ПолярТех». "
                "Используй только переданные факты и числа, ничего не выдумывай. "
                "Обязательно назови линейки, модели, для каждой линейки — самый частый отказ узла, "
                "число отказов каждой модели и снятые с производства детали, если они есть. "
                "Ответ — не длиннее 150 слов, на русском языке."
            ),
        },
        {"role": "user", "content": f"Факты сообщества:\n\n{stats}\n\nНапиши сводку."},
    ]
    response = llm.chat(messages, max_tokens=512)
    words = response.content.split()
    summary = " ".join(words[:150]).strip()
    if summary:
        return summary
    return "Сообщество объединяет узлы: " + ", ".join(sorted(community.nodes))[:500] + "."
