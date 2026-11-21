"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Найти факты в графе знаний: отказ узла, деталь модели, замена, регламент, поставщик.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Вопрос по документам сервисной службы."}
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_topic",
            "description": "Ответить на обзорный вопрос по сводкам сообществ: частые отказы, статистика по линейкам.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Обзорный вопрос по всему корпусу документов."}
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Узнать остаток детали на складе в ERP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Номер детали, например P-1042B."},
                    "warehouse": {
                        "type": "string",
                        "enum": WAREHOUSES,
                        "description": "Склад, на котором проверяется остаток.",
                    },
                },
                "required": ["part_id", "warehouse"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Узнать цену детали в рублях в ERP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Номер детали, например P-1042B."}
                },
                "required": ["part_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": "Создать заказ детали в ERP. Вызывать только после подтверждения человеком.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Номер детали, например P-1042B."},
                    "warehouse": {
                        "type": "string",
                        "enum": WAREHOUSES,
                        "description": "Склад, на который заказывается деталь.",
                    },
                    "qty": {"type": "integer", "minimum": 1, "description": "Количество деталей."},
                    "model": {"type": "string", "description": "Модель оборудования, например AR-210."},
                },
                "required": ["part_id", "warehouse", "qty", "model"],
            },
        },
    },
]


def _part_code(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    code = normalize_code(raw)
    if code is None:
        found = find_codes(raw)
        code = found[0] if len(found) == 1 else None
    if code is None or code_type(code) != "Part":
        return None
    return code


def _warehouse(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    for name in WAREHOUSES:
        if raw.strip().lower() == name.lower():
            return name
    return None


def _quantity(raw: object) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, float) and raw.is_integer():
        value = int(raw)
    elif isinstance(raw, str) and raw.strip().isdigit():
        value = int(raw.strip())
    else:
        return None
    return value if value > 0 else None


def _model(raw: object) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    code = normalize_code(raw)
    if code and code_type(code) == "Model":
        return code
    found = [code for code in find_codes(raw) if code_type(code) == "Model"]
    if len(found) == 1:
        return found[0]
    return raw.strip()


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """

    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "пустой вопрос"}
        answer = local_search(question.strip(), kb, llm)
        return {
            "answer": answer.text,
            "facts": answer.facts,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "пустой вопрос"}
        answer = global_search(question.strip(), kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        code = _part_code(part_id)
        if code is None:
            return {"error": "номер детали должен быть вида P-1042 или P-1042B"}
        place = _warehouse(warehouse)
        if place is None:
            return {"error": f"неизвестный склад: {warehouse}"}
        try:
            return erp.get_stock(code, place)
        except ErpNotFound as exc:
            return {"error": f"деталь {code} не найдена в ERP: {exc}"}
        except ErpRejected as exc:
            return {"error": str(exc)}

    def get_price(part_id: str) -> dict:
        code = _part_code(part_id)
        if code is None:
            return {"error": "номер детали должен быть вида P-1042 или P-1042B"}
        try:
            return erp.get_price(code)
        except ErpNotFound as exc:
            return {"error": f"деталь {code} не найдена в ERP: {exc}"}
        except ErpRejected as exc:
            return {"error": str(exc)}

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        code = _part_code(part_id)
        if code is None:
            return {"error": "номер детали должен быть вида P-1042 или P-1042B"}
        place = _warehouse(warehouse)
        if place is None:
            return {"error": f"неизвестный склад: {warehouse}"}
        quantity = _quantity(qty)
        if quantity is None:
            return {"error": "количество должно быть целым числом больше нуля"}
        equipment = _model(model)
        if equipment is None:
            return {"error": "не указана модель оборудования"}
        try:
            return erp.create_order(code, place, quantity, equipment)
        except ErpNotFound as exc:
            return {"error": f"деталь {code} не найдена в ERP: {exc}"}
        except ErpRejected as exc:
            return {"error": str(exc)}

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
