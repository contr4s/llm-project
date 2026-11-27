"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS, WAREHOUSES
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

REFUSAL = "В базе знаний не найдено."

SYSTEM = (
    "Ты ассистент диспетчера сервисной службы компании «ПолярТех». "
    "Отвечай по-русски, кратко и только по данным инструментов. "
    "Сначала собери данные инструментами и только потом отвечай: не заканчивай ответ, "
    "пока не вызвал хотя бы один инструмент по существу вопроса. "
    "Для вопросов об ошибках, моделях, деталях, заменах и регламентах сначала вызывай search_knowledge. "
    "Для обзорных вопросов о частых отказах и статистике вызывай summarize_topic. "
    "Остатки и цены бери только из check_stock и get_price. "
    "Если деталь заменена, используй последнюю деталь цепочки замен, а не промежуточную. "
    "Если инструмент отклонил аргументы, исправь их и вызови инструмент снова, не заканчивай ответ. "
    "Для заказа сначала найди номер детали через search_knowledge, затем вызывай create_service_order. "
    "create_service_order вызывай только тогда, когда пользователь просит оформить заказ "
    "и называет количество; не придумывай количество. "
    "Не выдумывай коды, цены и остатки. Если данных нет, напиши: «в базе знаний не найдено»."
)

REQUIRED_ARGS = {
    "search_knowledge": ("question",),
    "summarize_topic": ("question",),
    "check_stock": ("part_id", "warehouse"),
    "get_price": ("part_id",),
    "create_service_order": ("part_id", "warehouse", "qty", "model"),
}

WORD_NUMBERS = {
    "один": 1,
    "одна": 1,
    "одну": 1,
    "одного": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "три": 3,
    "трёх": 3,
    "трех": 3,
    "четыре": 4,
    "четырёх": 4,
    "четырех": 4,
    "пять": 5,
    "пяти": 5,
    "шесть": 6,
    "шести": 6,
    "семь": 7,
    "семи": 7,
    "восемь": 8,
    "восьми": 8,
    "девять": 9,
    "девяти": 9,
    "десять": 10,
    "десяти": 10,
}

_NUMBER = r"(?<![\w-])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?![\w-])"
_WITH_UNIT = re.compile(rf"({_NUMBER})\s*(руб|₽|шт)", re.IGNORECASE)
_STANDALONE_NUMBER = re.compile(r"(?<![\w-])\d+(?![\w-])")
_REPLACEMENT = re.compile(r"([A-Za-zА-Яа-яЁё0-9-]+)\s+-REPLACED_BY->\s+([A-Za-zА-Яа-яЁё0-9-]+)")


def _canonical_part(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    code = normalize_code(raw)
    if code is None:
        found = find_codes(raw)
        code = found[0] if len(found) == 1 else None
    if code is None or code_type(code) != "Part":
        return None
    return code


def _canonical_warehouse(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    for name in WAREHOUSES:
        if raw.strip().lower() == name.lower():
            return name
    return None


def _canonical_quantity(raw: object) -> int | None:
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


def _canonical_model(raw: object) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    code = normalize_code(raw)
    if code and code_type(code) == "Model":
        return code
    found = [code for code in find_codes(raw) if code_type(code) == "Model"]
    if len(found) == 1:
        return found[0]
    return raw.strip()


def _question_numbers(question: str) -> set[int]:
    numbers = {int(raw) for raw in _STANDALONE_NUMBER.findall(question)}
    lowered = question.lower()
    for word, value in WORD_NUMBERS.items():
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            numbers.add(value)
    return numbers


def _allowed_codes(question: str, steps: list[ToolStep]) -> set[str]:
    codes = set(find_codes(question))
    for step in steps:
        if step.result is not None:
            codes |= set(find_codes(json.dumps(step.result, ensure_ascii=False)))
    return codes


def _sources_from_result(result: dict) -> list[str]:
    raw = result.get("sources")
    if not isinstance(raw, list):
        return []
    sources: list[str] = []
    for item in raw:
        if isinstance(item, str):
            document = item.split("#", 1)[0]
            if document not in sources:
                sources.append(document)
    return sources


def _error_payload(error: str) -> dict:
    payload = {"error": error}
    if "номер детали" in error:
        payload["hint"] = "Сначала вызовите search_knowledge, чтобы найти правильный номер детали."
    if "количество" in error:
        payload["hint"] = "Спросите пользователя, сколько штук заказать."
    return payload


def _validate_call(
    name: str,
    raw_args: dict,
    allowed_codes: set[str],
    question_numbers: set[int],
) -> tuple[dict | None, str | None]:
    required = REQUIRED_ARGS.get(name)
    if required is None:
        return None, f"неизвестный инструмент {name}"
    if "_raw" in raw_args:
        return None, "не удалось прочитать аргументы"
    missing = [key for key in required if key not in raw_args]
    if missing:
        return None, f"не хватает аргументов: {', '.join(missing)}"

    prepared = {key: raw_args[key] for key in required}
    if "part_id" in prepared:
        code = _canonical_part(prepared["part_id"])
        if code is None:
            return None, "номер детали должен быть вида P-1042 или P-1042B"
        if code not in allowed_codes:
            return None, f"номер детали {code} не встречается в вопросе или результатах предыдущих инструментов"
        prepared["part_id"] = code
    if "warehouse" in prepared:
        warehouse = _canonical_warehouse(prepared["warehouse"])
        if warehouse is None:
            return None, f"неизвестный склад: {prepared['warehouse']}"
        prepared["warehouse"] = warehouse
    if "qty" in prepared:
        quantity = _canonical_quantity(prepared["qty"])
        if quantity is None:
            return None, "количество должно быть целым числом больше нуля"
        if name == "create_service_order" and quantity not in question_numbers:
            return None, "количество не названо в вопросе"
        prepared["qty"] = quantity
    if "model" in prepared:
        model = _canonical_model(prepared["model"])
        if model is None:
            return None, "не указана модель оборудования"
        prepared["model"] = model
    if "question" in prepared:
        question = prepared["question"]
        if not isinstance(question, str) or not question.strip():
            return None, "пустой вопрос"
        prepared["question"] = question.strip()
    return prepared, None


def _replacement_hint(part_id: str, steps: list[ToolStep]) -> str | None:
    replacements: dict[str, str] = {}
    discontinued: set[str] = set()
    for step in steps:
        result = step.result
        if not isinstance(result, dict):
            continue
        if result.get("part_id") == part_id and result.get("discontinued") is True:
            discontinued.add(part_id)
        facts = result.get("facts")
        if not isinstance(facts, list):
            continue
        for fact in facts:
            if not isinstance(fact, str):
                continue
            match = _REPLACEMENT.search(fact)
            if match:
                replacements[match.group(1)] = match.group(2)

    if part_id in replacements:
        current = part_id
        seen = {part_id}
        while current in replacements and replacements[current] not in seen:
            current = replacements[current]
            seen.add(current)
        return f"деталь {part_id} заменена на {current}; используйте {current}"
    if part_id in discontinued:
        return f"деталь {part_id} снята с производства; найдите замену через search_knowledge"
    return None


def _execute_tool(name: str, args: dict, tools: dict[str, Callable[..., dict]]) -> tuple[dict | None, str | None]:
    for attempt in range(3):
        try:
            result = tools[name](**args)
        except ErpUnavailable as exc:
            if attempt == 2:
                return None, f"ERP недоступна: {exc}"
            continue
        except Exception as exc:  # noqa: BLE001 - инструмент не должен ронять агента
            return None, f"ошибка инструмента: {exc}"
        if not isinstance(result, dict):
            return None, "инструмент вернул не словарь"
        if "error" in result:
            return result, str(result["error"])
        return result, None
    return None, "ERP недоступна"


def _pending_answer(args: dict) -> str:
    return (
        f"Требуется подтверждение заказа: {args['part_id']}, склад {args['warehouse']}, "
        f"количество {args['qty']}, модель {args['model']}."
    )


def _fallback_summary(steps: list[ToolStep]) -> str:
    parts: list[str] = []
    for step in steps:
        if step.error:
            parts.append(f"{step.tool}: ошибка — {step.error}")
        elif step.result:
            parts.append(f"{step.tool}: {json.dumps(step.result, ensure_ascii=False)}")
    if not parts:
        return ""
    return "Работа прервана: достигнут лимит шагов. " + " ".join(parts)


def _summarize_after_limit(messages: list[dict], llm: LLMClient, steps: list[ToolStep]) -> str:
    prompt = (
        "Лимит шагов исчерпан. Сформулируй, что удалось узнать, и скажи, что работа прервана. "
        "Не выдумывай факты."
    )
    try:
        response = llm.chat([*messages, {"role": "user", "content": prompt}], max_tokens=512)
        text = response.content.strip()
    except Exception:  # noqa: BLE001 - подставная модель может закончиться
        text = ""
    return text or _fallback_summary(steps)


_REFUSAL_MARKERS = (
    "не найдено",
    "не найдена",
    "не найден",
    "не удалось найти",
    "нет данных",
    "не содержится",
    "отсутствует в базе",
    "неизвестн",
)


def _is_refusal_text(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def _grounding_problems(answer: str, question: str, steps: list[ToolStep]) -> list[str]:
    allowed = _allowed_codes(question, steps)
    problems: list[str] = []
    for code in find_codes(answer):
        if code not in allowed:
            problems.append(f"код {code}")
    tool_text = json.dumps([step.result for step in steps], ensure_ascii=False)
    tool_numbers = set(re.findall(r"\d+", tool_text))
    for raw, unit in _WITH_UNIT.findall(answer):
        digits = re.sub(r"\D", "", raw)
        if digits not in tool_numbers:
            problems.append(f"{digits} {unit}")
    return problems


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    steps: list[ToolStep] = []
    sources: list[str] = []
    executed: dict[tuple[str, str], tuple[dict | None, str | None]] = {}
    question_numbers = _question_numbers(question)
    order_id: str | None = None
    final_text = ""

    while len(steps) < max_steps:
        response = llm.chat(messages, tools=TOOL_SCHEMAS, max_tokens=1024)
        messages.append(response.as_message())
        if not response.tool_calls:
            final_text = response.content
            break

        for call in response.tool_calls:
            if len(steps) >= max_steps:
                messages.append(tool_message(call, {"error": "лимит шагов исчерпан"}))
                continue
            raw_args = dict(call.arguments) if isinstance(call.arguments, dict) else {"_raw": str(call.arguments)}
            step = ToolStep(call.name, raw_args)
            prepared, error = _validate_call(
                call.name, raw_args, _allowed_codes(question, steps), question_numbers
            )
            if error:
                step.error = error
                steps.append(step)
                messages.append(tool_message(call, _error_payload(error)))
                continue

            assert prepared is not None
            step.args = prepared
            key = (call.name, json.dumps(prepared, sort_keys=True, ensure_ascii=False))
            if key in executed:
                result, cached_error = executed[key]
                step.result = result
                step.error = cached_error
                steps.append(step)
                payload = result if result is not None else {"error": cached_error}
                messages.append(tool_message(call, payload))
                continue

            if call.name == "create_service_order":
                hint = _replacement_hint(prepared["part_id"], steps)
                if hint:
                    step.error = hint
                    steps.append(step)
                    payload = {
                        "error": hint,
                        "hint": "Используйте последнюю деталь цепочки замен.",
                    }
                    messages.append(tool_message(call, payload))
                    continue
                if not confirm:
                    pending = {"tool": "create_service_order", "args": prepared}
                    step.error = "требуется подтверждение"
                    steps.append(step)
                    return AgentResult(
                        answer=_pending_answer(prepared),
                        steps=steps,
                        sources=sources,
                        needs_confirmation=True,
                        pending_action=pending,
                    )

            result, tool_error = _execute_tool(call.name, prepared, tools)
            step.result = result
            step.error = tool_error
            steps.append(step)
            executed[key] = (result, tool_error)
            if result is not None:
                for source in _sources_from_result(result):
                    if source not in sources:
                        sources.append(source)
                if call.name == "create_service_order" and result.get("order_id"):
                    order_id = str(result["order_id"])
            payload = result if result is not None else {"error": tool_error}
            messages.append(tool_message(call, payload))
    else:
        final_text = _summarize_after_limit(messages, llm, steps)

    answer = final_text.strip()
    if not answer:
        answer = _fallback_summary(steps) or REFUSAL

    if _is_refusal_text(answer):
        return AgentResult(answer=REFUSAL, steps=steps, sources=sources, refused=True)

    problems = _grounding_problems(answer, question, steps)
    if problems:
        correction = (
            f"Твой ответ: {answer}\n\n"
            f"В нём есть факты, которых нет в вопросе или результатах инструментов: {', '.join(problems)}. "
            "Перепиши ответ, используя только вопрос и результаты инструментов. "
            "Не добавляй коды, цены и остатки, которых там нет. "
            "Если данных нет, напиши: «в базе знаний не найдено»."
        )
        try:
            corrected = llm.chat([*messages, {"role": "user", "content": correction}], max_tokens=512)
            corrected_text = corrected.content.strip()
        except Exception:  # noqa: BLE001 - подставная модель может закончиться
            corrected_text = ""
        if not corrected_text or _is_refusal_text(corrected_text):
            return AgentResult(answer=REFUSAL, steps=steps, sources=sources, refused=True)
        if _grounding_problems(corrected_text, question, steps):
            return AgentResult(answer=REFUSAL, steps=steps, sources=sources, refused=True)
        answer = corrected_text

    if order_id and order_id not in answer:
        answer = f"{answer} Номер заказа: {order_id}."
    return AgentResult(answer=answer, steps=steps, sources=sources, refused=_is_refusal_text(answer))
