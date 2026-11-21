"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from collections import deque
from typing import Any

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

LOCAL_SYSTEM = (
    "Ты ассистент сервисной службы компании «ПолярТех». Отвечай только по фактам из списка ниже. "
    "Коды моделей, деталей, ошибок и регламентов пиши точно как в фактах. "
    "Если в фактах есть цепочка REPLACED_BY, назови последнюю деталь цепочки. "
    "Не добавляй факты, которых нет в списке. Если ответа в фактах нет, напиши: «в базе знаний не найдено»."
)

GLOBAL_MAP_SYSTEM = (
    "Ты отвечаешь на вопрос по одной сводке сообщества графа знаний. "
    "Используй только эту сводку. Верни JSON-объект с полями answer и score. "
    "answer — краткий ответ на вопрос или пустая строка. "
    "score — целое число от 0 до 10: насколько сводка полезна для ответа. "
    "Если в сводке нет ответа, поставь score 0."
)

GLOBAL_REDUCE_SYSTEM = (
    "Ты ассистент сервисной службы компании «ПолярТех». Ниже частичные ответы по сводкам сообществ "
    "с оценками полезности. Объедини их в один короткий ответ на вопрос. "
    "Не выдумывай факты и числа, используй только частичные ответы. "
    "Если ответа нет, напиши: «в базе знаний не найдено»."
)

REFUSAL = "В базе знаний не найдено."


def _refusal(facts: list[str] | None = None) -> Answer:
    return Answer(REFUSAL, facts=facts or [], refused=True)


def _label(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node].get("name") or node.split(":", 1)[-1]


def _anchors(question: str, kb: KnowledgeBase) -> list[str] | None:
    """Опорные узлы. None означает, что в вопросе есть код, которого нет в графе."""
    graph = kb.graph
    anchors: list[str] = []
    for code in find_codes(question):
        node = f"{code_type(code)}:{code}"
        if node not in graph:
            return None
        if node not in anchors:
            anchors.append(node)
    for entity_type, name in find_names(question, kb.vocabulary):
        node = f"{entity_type}:{name}"
        if node in graph and node not in anchors:
            anchors.append(node)
    return anchors


def _path_edges(graph: nx.DiGraph, anchors: list[str]) -> list[tuple[str, str, dict]]:
    undirected = graph.to_undirected(as_view=True)
    edges: list[tuple[str, str, dict]] = []
    seen: set[tuple[str, str]] = set()
    for index, start in enumerate(anchors):
        for target in anchors[index + 1 :]:
            if start not in undirected or target not in undirected:
                continue
            try:
                paths = nx.all_simple_paths(undirected, start, target, cutoff=3)
                for path in paths:
                    for source, node in zip(path, path[1:], strict=False):
                        if graph.has_edge(source, node):
                            edge = (source, node, graph.edges[source, node])
                        elif graph.has_edge(node, source):
                            edge = (node, source, graph.edges[node, source])
                        else:
                            continue
                        key = (edge[0], edge[1])
                        if key in seen:
                            continue
                        seen.add(key)
                        edges.append(edge)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
    return edges


def _neighbourhood_edges(graph: nx.DiGraph, anchors: list[str], depth: int = 2) -> list[tuple[str, str, dict]]:
    undirected = graph.to_undirected(as_view=True)
    visited = {anchor for anchor in anchors if anchor in undirected}
    queue = deque((anchor, 0) for anchor in visited)
    while queue:
        node, distance = queue.popleft()
        if distance >= depth:
            continue
        for neighbour in undirected.neighbors(node):
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append((neighbour, distance + 1))
    return [
        (source, target, data)
        for source, target, data in graph.edges(data=True)
        if source in visited and target in visited
    ]


def _extend_replacements(
    graph: nx.DiGraph, edges: list[tuple[str, str, dict]]
) -> list[tuple[str, str, dict]]:
    result = list(edges)
    seen = {(source, target) for source, target, _ in edges}
    parts = [source for source, _, _ in edges if source.startswith("Part:")]
    parts += [target for _, target, _ in edges if target.startswith("Part:")]
    queue = deque(parts)
    visited: set[str] = set()
    while queue:
        node = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        for _, target, data in graph.out_edges(node, data=True):
            if data.get("type") != "REPLACED_BY":
                continue
            key = (node, target)
            if key not in seen:
                seen.add(key)
                result.append((node, target, data))
            queue.append(target)
    return result


def _extend_suppliers(
    graph: nx.DiGraph, edges: list[tuple[str, str, dict]]
) -> list[tuple[str, str, dict]]:
    """Добавляет поставщиков найденных деталей, в том числе деталей из цепочки замен."""
    result = list(edges)
    seen = {(source, target) for source, target, _ in edges}
    parts = {source for source, _, _ in edges if source.startswith("Part:")}
    parts |= {target for _, target, _ in edges if target.startswith("Part:")}
    for part in sorted(parts):
        if part not in graph:
            continue
        for _, supplier, data in graph.out_edges(part, data=True):
            if data.get("type") != "SUPPLIED_BY":
                continue
            key = (part, supplier)
            if key not in seen:
                seen.add(key)
                result.append((part, supplier, data))
    return result


def _facts_and_sources(
    graph: nx.DiGraph, edges: list[tuple[str, str, dict]]
) -> tuple[list[str], list[str]]:
    facts: list[str] = []
    sources: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for source, target, data in edges:
        relation_type = data.get("type", "")
        key = (source, relation_type, target)
        if key in seen:
            continue
        seen.add(key)
        facts.append(f"{_label(graph, source)} -{relation_type}-> {_label(graph, target)}")
        chunk_ids = list(data.get("sources") or [])
        if not chunk_ids:
            chunk_ids = list(graph.nodes[source].get("sources") or [])
            chunk_ids += list(graph.nodes[target].get("sources") or [])
        for chunk_id in chunk_ids:
            document = str(chunk_id).split("#", 1)[0]
            if document not in sources:
                sources.append(document)
    return facts, sources


def _numbered_facts(facts: list[str], limit: int = 8000) -> str:
    lines: list[str] = []
    total = 0
    for number, fact in enumerate(facts, start=1):
        line = f"{number}. {fact}"
        if total + len(line) + 1 > limit:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    graph = kb.graph
    anchors = _anchors(question, kb)
    if not anchors:
        return _refusal()

    if len(anchors) >= 2:
        edges = _path_edges(graph, anchors)
        if not edges:
            edges = _neighbourhood_edges(graph, anchors)
    else:
        edges = _neighbourhood_edges(graph, anchors)

    edges = _extend_replacements(graph, edges)
    edges = _extend_suppliers(graph, edges)
    facts, sources = _facts_and_sources(graph, edges)
    if not facts:
        return _refusal()

    prompt = f"Факты:\n{_numbered_facts(facts)}\n\nВопрос: {question}"
    response = llm.chat(
        [{"role": "system", "content": LOCAL_SYSTEM}, {"role": "user", "content": prompt}],
        max_tokens=512,
    )
    text = response.content.strip()
    if not text:
        return _refusal(facts)
    return Answer(text, sources=sources, facts=facts, refused="не найдено" in text.lower())


def _parse_partial(raw: str) -> tuple[str, int] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        data: Any = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    answer = data.get("answer")
    score = data.get("score")
    if not isinstance(answer, str) or not isinstance(score, int) or isinstance(score, bool):
        return None
    if not 0 <= score <= 10:
        return None
    return answer.strip(), score


def _community_sources(graph: nx.DiGraph, communities: list) -> list[str]:
    sources: list[str] = []
    for community in communities:
        for node in community.nodes:
            if node not in graph:
                continue
            for chunk_id in graph.nodes[node].get("sources") or []:
                document = str(chunk_id).split("#", 1)[0]
                if document not in sources:
                    sources.append(document)
    return sources


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    useful: list[tuple[int, str, object]] = []
    for community in kb.communities:
        summary = community.summary.strip()
        if not summary:
            continue
        prompt = f"Вопрос: {question}\n\nСводка сообщества:\n{summary}"
        response = llm.chat(
            [{"role": "system", "content": GLOBAL_MAP_SYSTEM}, {"role": "user", "content": prompt}],
            json_schema=MAP_SCHEMA,
            max_tokens=512,
        )
        partial = _parse_partial(response.content)
        if partial is None:
            continue
        answer, score = partial
        if score > 0 and answer:
            useful.append((score, answer, community))

    if not useful:
        return _refusal()

    lines = [f"{number}. (оценка {score}) {answer}" for number, (score, answer, _) in enumerate(useful, start=1)]
    prompt = f"Вопрос: {question}\n\nЧастичные ответы:\n" + "\n".join(lines)
    response = llm.chat(
        [{"role": "system", "content": GLOBAL_REDUCE_SYSTEM}, {"role": "user", "content": prompt}],
        max_tokens=512,
    )
    text = response.content.strip()
    if not text:
        return _refusal()
    sources = _community_sources(kb.graph, [community for _, _, community in useful])
    return Answer(text, sources=sources, refused="не найдено" in text.lower())
