"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.
ALMACENES = [
    "Москва",
    "Санкт-Петербург",
    "Казань",
    "Новосибирск",
]


def crear_esquema(nombre, descripcion, propiedades):
    return {
        "type": "function",
        "function": {
            "name": nombre,
            "description": descripcion,
            "parameters": {
                "type": "object",
                "properties": propiedades,
                "required": list(propiedades.keys()),
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS: list[dict] = [
    crear_esquema(
        "search_knowledge",
        "Поиск информации о моделях, ошибках и деталях.",
        {
            "question": {
                "type": "string",
                "description": "Вопрос о холодильном оборудовании",
            },
        },
    ),
    crear_esquema(
        "summarize_topic",
        "Общий анализ информации из базы знаний.",
        {
            "question": {
                "type": "string",
                "description": "Вопрос для общего анализа",
            },
        },
    ),
    crear_esquema(
        "check_stock",
        "Проверка остатка детали на складе.",
        {
            "part_id": {
                "type": "string",
                "description": "Номер детали, например P-1042B",
            },
            "warehouse": {
                "type": "string",
                "enum": ALMACENES,
            },
        },
    ),
    crear_esquema(
        "get_price",
        "Получение цены детали в рублях.",
        {
            "part_id": {
                "type": "string",
                "description": "Номер детали",
            },
        },
    ),
    crear_esquema(
        "create_service_order",
        "Создание сервисного заказа после подтверждения.",
        {
            "part_id": {
                "type": "string",
                "description": "Номер детали",
            },
            "warehouse": {
                "type": "string",
                "enum": ALMACENES,
            },
            "qty": {
                "type": "integer",
                "minimum": 1,
            },
            "model": {
                "type": "string",
                "description": "Модель оборудования",
            },
        },
    ),
]


def validar_pieza(numero_pieza):
    if not isinstance(numero_pieza, str):
        return False

    return re.fullmatch(
        r"P-[0-9]{4}[A-Z]?",
        numero_pieza,
    ) is not None


def validar_modelo(modelo):
    if not isinstance(modelo, str):
        return False

    return re.fullmatch(
        r"(AR|BZ|GS)-[0-9]{3}",
        modelo,
    ) is not None


def validar_cantidad(cantidad):
    if type(cantidad) is not int:
        return False

    return cantidad > 0


def ejecutar_erp(funcion, *argumentos):
    try:
        return funcion(*argumentos)

    except ErpNotFound as error:
        return {
            "error": f"Данные не найдены: {error}"
        }

    except ErpRejected as error:
        return {
            "error": f"Запрос отклонён: {error}"
        }

def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    def search_knowledge(question):
        if not isinstance(question, str) or not question.strip():
            return {"error": "Пустой вопрос"}

        respuesta = local_search(question, kb, llm)

        return {
            "answer": respuesta.text,
            "facts": respuesta.facts,
            "sources": respuesta.sources,
            "refused": respuesta.refused,
        }

    def summarize_topic(question):
        if not isinstance(question, str) or not question.strip():
            return {"error": "Пустой вопрос"}

        respuesta = global_search(question, kb, llm)

        return {
            "answer": respuesta.text,
            "sources": respuesta.sources,
            "refused": respuesta.refused,
        }

    def check_stock(part_id, warehouse):
        if not validar_pieza(part_id):
            return {"error": "Неверный номер детали"}

        if warehouse not in ALMACENES:
            return {"error": "Неизвестный склад"}

        return ejecutar_erp(
            erp.get_stock,
            part_id,
            warehouse,
        )

    def get_price(part_id):
        if not validar_pieza(part_id):
            return {"error": "Неверный номер детали"}

        return ejecutar_erp(
            erp.get_price,
            part_id,
        )

    def create_service_order(part_id, warehouse, qty, model):
        if not validar_pieza(part_id):
            return {"error": "Неверный номер детали"}

        if warehouse not in ALMACENES:
            return {"error": "Неизвестный склад"}

        if not validar_cantidad(qty):
            return {"error": "Неверное количество деталей"}

        if not validar_modelo(model):
            return {"error": "Неверная модель оборудования"}

        return ejecutar_erp(
            erp.create_order,
            part_id,
            warehouse,
            qty,
            model,
        )

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }