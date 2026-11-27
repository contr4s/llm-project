"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re
from typing import Any

from assistant.infra.config import vocabulary
from assistant.infra.grounding import (
    canonical_name,
    code_type,
    find_codes,
    normalize_code,
)
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

_DIRECTIONS = "\n".join(
    f"- {relation}: {source} -> {target}"
    for relation, (source, target) in RELATION_SIGNATURES.items()
)

_EXAMPLE = {
    "entities": [
        {"type": "Part", "name": "P-1042"},
        {"type": "Part", "name": "P-1042B"},
        {"type": "Component", "name": "пусковое реле"},
        {"type": "Supplier", "name": "ХолодКомплект"},
    ],
    "relations": [
        {
            "subject_type": "Part",
            "subject": "P-1042",
            "type": "REPLACED_BY",
            "object_type": "Part",
            "object": "P-1042B",
        },
        {
            "subject_type": "Part",
            "subject": "P-1042",
            "type": "IS_A",
            "object_type": "Component",
            "object": "пусковое реле",
        },
        {
            "subject_type": "Part",
            "subject": "P-1042B",
            "type": "SUPPLIED_BY",
            "object_type": "Supplier",
            "object": "ХолодКомплект",
        },
    ],
}

_MANUAL_EXAMPLE = {
    "entities": [
        {"type": "Model", "name": "AR-210"},
        {"type": "Part", "name": "P-1010"},
        {"type": "Component", "name": "компрессор"},
        {"type": "Supplier", "name": "КомпрессорМаш"},
    ],
    "relations": [
        {
            "subject_type": "Model",
            "subject": "AR-210",
            "type": "HAS_PART",
            "object_type": "Part",
            "object": "P-1010",
        },
        {
            "subject_type": "Part",
            "subject": "P-1010",
            "type": "IS_A",
            "object_type": "Component",
            "object": "компрессор",
        },
        {
            "subject_type": "Part",
            "subject": "P-1010",
            "type": "SUPPLIED_BY",
            "object_type": "Supplier",
            "object": "КомпрессорМаш",
        },
    ],
}


def _system_prompt(vocabulary_map: dict[str, list[str]]) -> str:
    names = "\n".join(
        f"- {entity_type}: {', '.join(values)}"
        for entity_type, values in sorted(vocabulary_map.items())
    )
    return (
        "Ты извлекаешь граф знаний из документов сервисной службы компании «ПолярТех».\n"
        "Верни только JSON-объект с полями entities и relations, без пояснений.\n\n"
        f"Типы сущностей: {', '.join(ENTITY_TYPES)}.\n"
        "Направления связей (от кого к кому):\n"
        f"{_DIRECTIONS}\n\n"
        "Правила извлечения:\n"
        "- строка списка узлов «компрессор – деталь P-1010, поставщик «КомпрессорМаш»» в руководстве "
        "модели AR-210 даёт сразу три связи: Model AR-210 -HAS_PART-> Part P-1010, "
        "Part P-1010 -IS_A-> Component компрессор, Part P-1010 -SUPPLIED_BY-> Supplier КомпрессорМаш;\n"
        "- «E-17 – нет пускового тока, отказ узла «пусковое реле»» даёт ErrorCode E-17 -INDICATES-> "
        "Component пусковое реле;\n"
        "- «устраняется по регламенту SP-104» даёт ErrorCode -FIXED_BY-> Procedure;\n"
        "- «деталь снята с производства, вместо неё P-1042B» даёт Part -REPLACED_BY-> Part;\n"
        "- «входит в линейку «Арктика»» даёт Model -BELONGS_TO-> ProductLine;\n"
        "- «отказ узла ...» в отчёте о выезде даёт Model -FAILED-> Component.\n"
        "- коды записывай канонически: AR-210, P-1042B, E-17, SP-104;\n"
        "- названия узлов — строчными буквами, как в словаре;\n"
        "- названия линеек и поставщиков — как в словаре;\n"
        "- извлекай только факты, прямо названные в тексте, не добавляй догадок;\n"
        "- каждая сущность из relations должна быть и в entities;\n"
        "- не добавляй сущности и связи из примеров, если их нет в тексте.\n\n"
        "Словарь названий:\n"
        f"{names}\n\n"
        "Пример 1. Текст «Деталь P-1042 (пусковое реле) снята с производства. "
        "Вместо неё устанавливается деталь P-1042B. Поставщик P-1042B — «ХолодКомплект».»:\n"
        f"{json.dumps(_EXAMPLE, ensure_ascii=False)}\n\n"
        "Пример 2. Текст «В AR-210 установлены следующие узлы. компрессор – деталь P-1010, "
        "поставщик «КомпрессорМаш»»:\n"
        f"{json.dumps(_MANUAL_EXAMPLE, ensure_ascii=False)}"
    )


_MANUAL_MARKERS = ("## Состав узлов", "установлены следующие узлы")

_MANUAL_PARTS_SCHEMA = {
    "type": "object",
    "properties": {
        "model": {"type": "string"},
        "line": {"type": "string"},
        "parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "component": {"type": "string"},
                    "part": {"type": "string"},
                    "supplier": {"type": "string"},
                },
                "required": ["component", "part", "supplier"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["model", "line", "parts"],
    "additionalProperties": False,
}

_MANUAL_PARTS_SYSTEM = (
    "Ты разбираешь раздел «Состав узлов» руководства по эксплуатации. "
    "Верни JSON-объект: model — код модели оборудования, line — название линейки из фразы "
    "«входит в линейку «...»», parts — массив объектов по каждой строке списка узлов, "
    "где component — название узла, part — номер детали, supplier — поставщик. "
    "Не пропускай ни одной строки списка. Не добавляй ничего, чего нет в тексте."
)


def _load_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _manual_structure(
    chunk: Chunk, llm: LLMClient, vocabulary_map: dict[str, list[str]]
) -> list[Relation]:
    """Второй узкий проход по разделу «Состав узлов».

    Общий вызов иногда теряет часть пунктов списка или фразу о линейке. Здесь модель получает
    только этот раздел и возвращает компактную таблицу «узел, деталь, поставщик», а связи
    строит код. Проход необязательный: любая ошибка означает, что остаётся результат общего вызова.
    """
    if not all(marker in chunk.text for marker in _MANUAL_MARKERS):
        return []
    try:
        response = llm.chat(
            [
                {"role": "system", "content": _MANUAL_PARTS_SYSTEM},
                {"role": "user", "content": chunk.text},
            ],
            json_schema=_MANUAL_PARTS_SCHEMA,
            max_tokens=900,
        )
        data = _load_json_object(response.content)
    except Exception:  # noqa: BLE001 - дополнительный проход не должен ломать извлечение
        return []
    if data is None:
        return []

    chunk_codes = set(find_codes(chunk.text))
    chunk_text = chunk.text.lower()

    def entity(entity_type: str, raw: object) -> Entity | None:
        if not isinstance(raw, str):
            return None
        return _canonical_entity(entity_type, raw, vocabulary_map, chunk_codes, chunk_text)

    model = entity("Model", data.get("model"))
    if model is None:
        return []

    relations: dict[tuple[str, str, str], Relation] = {}

    def add(relation: Relation) -> None:
        relations[(relation.subject.node_id, relation.type, relation.object.node_id)] = relation

    product_line = entity("ProductLine", data.get("line"))
    if product_line is not None:
        add(Relation(model, "BELONGS_TO", product_line))

    parts = data.get("parts")
    if not isinstance(parts, list):
        return list(relations.values())
    for item in parts:
        if not isinstance(item, dict):
            continue
        component = entity("Component", item.get("component"))
        part = entity("Part", item.get("part"))
        supplier = entity("Supplier", item.get("supplier"))
        if component is None or part is None or supplier is None:
            continue
        add(Relation(model, "HAS_PART", part))
        add(Relation(part, "IS_A", component))
        add(Relation(part, "SUPPLIED_BY", supplier))
    return list(relations.values())


def _merge(result: ExtractionResult, extra: list[Relation]) -> ExtractionResult:
    if not extra:
        return result
    entities = {entity.node_id: entity for entity in result.entities}
    relations = {
        (relation.subject.node_id, relation.type, relation.object.node_id): relation
        for relation in result.relations
    }
    for relation in extra:
        entities[relation.subject.node_id] = relation.subject
        entities[relation.object.node_id] = relation.object
        relations[(relation.subject.node_id, relation.type, relation.object.node_id)] = relation
    return ExtractionResult(
        chunk_id=result.chunk_id,
        doc_id=result.doc_id,
        entities=list(entities.values()),
        relations=list(relations.values()),
        dropped=result.dropped,
    )


def _parse_payload(raw: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        validated = _validate_payload(data)
        if validated is not None:
            return validated
    return None


_ENTITY_ALIASES = {name.lower(): name for name in ENTITY_TYPES}
_RELATION_ALIASES = {name.lower(): name for name in RELATION_SIGNATURES}


def _canonical_type(raw: str, aliases: dict[str, str]) -> str:
    """Приводит тип к каноническому написанию, если регистр отличается."""
    return aliases.get(raw.strip().lower(), raw.strip())


def _validate_payload(data: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Проверяет структуру ответа. Неизвестные типы не ломают ответ: их отбросит канонизация."""
    if not isinstance(data, dict):
        return None
    entities = data.get("entities")
    relations = data.get("relations")
    if not isinstance(entities, list) or not isinstance(relations, list):
        return None
    for item in entities:
        if not isinstance(item, dict):
            return None
        if not isinstance(item.get("type"), str) or not item["type"].strip():
            return None
        if not isinstance(item.get("name"), str) or not item["name"].strip():
            return None
        item["type"] = _canonical_type(item["type"], _ENTITY_ALIASES)
    for item in relations:
        if not isinstance(item, dict):
            return None
        for key in ("subject_type", "subject", "type", "object_type", "object"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                return None
        item["subject_type"] = _canonical_type(item["subject_type"], _ENTITY_ALIASES)
        item["object_type"] = _canonical_type(item["object_type"], _ENTITY_ALIASES)
        item["type"] = _canonical_type(item["type"], _RELATION_ALIASES)
    return entities, relations


def _clean_name(raw: str) -> str:
    text = raw.strip().strip("«»\"'`")
    if ":" in text:
        prefix, rest = text.split(":", 1)
        if prefix.strip() in ENTITY_TYPES:
            text = rest.strip()
    return text


def _canonical_entity(
    entity_type: str,
    raw: str,
    vocabulary_map: dict[str, list[str]],
    chunk_codes: set[str],
    chunk_text: str,
) -> Entity | None:
    name = _clean_name(raw)
    code = normalize_code(name)
    if code is None:
        found = find_codes(name)
        code = found[0] if len(found) == 1 else None
    if code is not None:
        # Тип кода однозначен: доверяем виду кода, а не типу, который назвала модель.
        if code not in chunk_codes:
            return None
        return Entity(code_type(code), code)
    canonical = canonical_name(entity_type, name, vocabulary_map)
    if canonical is None or canonical.lower() not in chunk_text:
        return None
    return Entity(entity_type, canonical)


def _build_result(
    chunk: Chunk,
    payload: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    vocabulary_map: dict[str, list[str]],
) -> ExtractionResult:
    raw_entities, raw_relations = payload
    chunk_codes = set(find_codes(chunk.text))
    chunk_text = chunk.text.lower()
    entities: dict[str, Entity] = {}
    dropped = 0

    for item in raw_entities:
        entity = _canonical_entity(item["type"], item["name"], vocabulary_map, chunk_codes, chunk_text)
        if entity is None:
            dropped += 1
        else:
            entities[entity.node_id] = entity

    relations: dict[tuple[str, str, str], Relation] = {}
    for item in raw_relations:
        if item["type"] not in RELATION_SIGNATURES:
            dropped += 1
            continue
        subject = _canonical_entity(
            item["subject_type"], item["subject"], vocabulary_map, chunk_codes, chunk_text
        )
        obj = _canonical_entity(item["object_type"], item["object"], vocabulary_map, chunk_codes, chunk_text)
        if subject is None or obj is None:
            dropped += 1
            continue
        relation_type = item["type"]
        signature = RELATION_SIGNATURES[relation_type]
        if (subject.type, obj.type) != signature:
            if (obj.type, subject.type) == signature:
                subject, obj = obj, subject
            else:
                dropped += 1
                continue
        entities[subject.node_id] = subject
        entities[obj.node_id] = obj
        relation = Relation(subject, relation_type, obj)
        relations[(subject.node_id, relation_type, obj.node_id)] = relation

    return ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=list(entities.values()),
        relations=list(relations.values()),
        dropped=dropped,
    )


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    vocabulary_map = vocabulary()
    messages = [
        {"role": "system", "content": _system_prompt(vocabulary_map)},
        {"role": "user", "content": f"Текст документа:\n\n{chunk.text}"},
    ]
    for attempt in range(2):
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=2048)
        payload = _parse_payload(response.content)
        if payload is not None:
            result = _build_result(chunk, payload, vocabulary_map)
            return _merge(result, _manual_structure(chunk, llm, vocabulary_map))
        if attempt == 0:
            messages = [
                *messages,
                {"role": "assistant", "content": response.content},
                {
                    "role": "user",
                    "content": (
                        "Ответ не соответствует схеме. Верни только корректный JSON-объект "
                        "с массивами entities и relations по заданной схеме."
                    ),
                },
            ]
    empty = ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)
    return _merge(empty, _manual_structure(chunk, llm, vocabulary_map))
