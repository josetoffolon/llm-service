"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""
import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep


def obtener_numeros(texto):
    texto = re.sub(
        r"\b(?:AR|BZ|GS|P|E|SP|SO)[- ]?\d+[A-Z]?\b",
        "",
        texto,
        flags=re.IGNORECASE,
    )

    texto = re.sub(r"(?m)^\s*\d+\.\s+", "", texto)

    numeros = re.findall(
        r"\d+(?:[ \u00a0\u202f]\d{3})*",
        texto,
    )

    return {
        re.sub(r"\s", "", numero)
        for numero in numeros
    }


def validar_argumentos(nombre, argumentos, herramientas, codigos):
    if nombre not in herramientas:
        return "Неизвестный инструмент"

    if not isinstance(argumentos, dict):
        return "Неверные аргументы"

    if "_raw" in argumentos:
        return "Аргументы должны быть в формате JSON"

    for esquema in TOOL_SCHEMAS:
        if esquema["function"]["name"] == nombre:
            parametros = esquema["function"]["parameters"]
            propiedades = parametros["properties"]

            for campo in parametros["required"]:
                if campo not in argumentos:
                    return f"Отсутствует параметр: {campo}"

            for campo, valor in argumentos.items():
                if campo not in propiedades:
                    return f"Неизвестный параметр: {campo}"

                tipo = propiedades[campo]["type"]

                if tipo == "string":
                    if not isinstance(valor, str) or not valor.strip():
                        return f"Неверный параметр: {campo}"

                elif tipo == "integer":
                    if type(valor) is not int:
                        return f"Неверный параметр: {campo}"

                    if valor < propiedades[campo].get("minimum", 1):
                        return f"Неверное значение: {campo}"

                opciones = propiedades[campo].get("enum")

                if opciones and valor not in opciones:
                    return f"Неверное значение: {campo}"

            break

    if "part_id" in argumentos:
        codigo = normalize_code(argumentos["part_id"])

        if codigo not in codigos:
            return (
                "Номер детали не подтверждён. "
                "Сначала вызовите search_knowledge."
            )

    return None


def ejecutar_herramienta(funcion, argumentos):
    for _intento in range(3):
        try:
            resultado = funcion(**argumentos)
            return resultado

        except ErpUnavailable:
            continue

        except (TypeError, ValueError) as error:
            return {"error": str(error)}

    return {
        "error": "Данные ERP получить не удалось."
    }


def validar_respuesta(texto, evidencias):
    codigos_respuesta = set(find_codes(texto))
    codigos_validos = set(find_codes(evidencias))

    if not codigos_respuesta.issubset(codigos_validos):
        return False

    numeros_respuesta = obtener_numeros(texto)
    numeros_validos = obtener_numeros(evidencias)

    if not numeros_respuesta.issubset(numeros_validos):
        return False

    ordenes = re.findall(r"\bSO-\d+\b", texto)

    for orden in ordenes:
        if orden not in evidencias:
            return False

    return True


def crear_resultado(texto, pasos, fuentes, rechazo=False):
    return AgentResult(
        answer=texto,
        steps=pasos,
        sources=sorted(fuentes),
        refused=rechazo,
    )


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
    instrucciones = """
Ты ассистент сервисной службы компании ПолярТех.

Используй инструменты для поиска информации.
Не придумывай номера деталей, цены и остатки.

Если номер детали неизвестен, используй search_knowledge.
Для общих вопросов используй summarize_topic.

Перед заказом проверь номер детали.
Не придумывай количество деталей.

Если информации нет, напиши:
В базе знаний не найдено.

Если ERP недоступна, сообщи об этом пользователю.
Нулевой остаток и отсутствие данных — разные ситуации.
Отвечай на русском языке.
"""

    mensajes = [
        {
            "role": "system",
            "content": instrucciones,
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    pasos = []
    fuentes = set()
    cache = {}
    evidencias = question
    codigos = set(find_codes(question))
    cantidades_usuario = obtener_numeros(question)
    ordenes_creadas = []

    while len(pasos) < max_steps:
        respuesta = llm.chat(
            mensajes,
            tools=TOOL_SCHEMAS,
        )

        if not respuesta.tool_calls:
            texto = respuesta.content.strip()

            if not validar_respuesta(texto, evidencias):
                mensajes.append(respuesta.as_message())

                mensajes.append({
                    "role": "user",
                    "content": (
                        "Исправь ответ. Используй только "
                        "подтверждённые коды и числа.\n"
                        f"Данные:\n{evidencias}"
                    ),
                })

                correccion = llm.chat(mensajes)
                texto = correccion.content.strip()

                if (
                    correccion.tool_calls
                    or not validar_respuesta(texto, evidencias)
                ):
                    return crear_resultado(
                        "В базе знаний не найдено.",
                        pasos,
                        fuentes,
                        True,
                    )

            for orden in ordenes_creadas:
                if orden not in texto:
                    texto += f"\nЗаказ {orden} создан."

            if not texto:
                texto = "В базе знаний не найдено."

            rechazo = (
                "в базе знаний не найдено" in texto.lower()
            )

            return crear_resultado(
                texto,
                pasos,
                fuentes,
                rechazo,
            )

        mensajes.append(respuesta.as_message())

        for llamada in respuesta.tool_calls:
            if len(pasos) >= max_steps:
                break

            nombre = llamada.name
            argumentos = llamada.arguments

            error = validar_argumentos(
                nombre,
                argumentos,
                tools,
                codigos,
            )

            if error:
                resultado = {"error": error}

            elif nombre == "create_service_order":
                cantidad = argumentos["qty"]

                if str(cantidad) not in cantidades_usuario:
                    pasos.append(
                        ToolStep(
                            tool=nombre,
                            args=argumentos,
                            error="Количество не указано",
                        )
                    )

                    return crear_resultado(
                        "Сколько штук необходимо заказать?",
                        pasos,
                        fuentes,
                    )

                if not confirm:
                    resultado = {
                        "status": "confirmation_required"
                    }

                    pasos.append(
                        ToolStep(
                            tool=nombre,
                            args=argumentos,
                            result=resultado,
                        )
                    )

                    return AgentResult(
                        answer=(
                            "Подтвердите заказ: "
                            f"{argumentos['part_id']}, "
                            f"{cantidad} шт., "
                            f"склад {argumentos['warehouse']}."
                        ),
                        steps=pasos,
                        sources=sorted(fuentes),
                        needs_confirmation=True,
                        pending_action={
                            "tool": nombre,
                            "args": argumentos,
                        },
                    )

                resultado = None

            else:
                resultado = None

            if resultado is None:
                clave = (
                    nombre,
                    json.dumps(
                        argumentos,
                        sort_keys=True,
                        ensure_ascii=False,
                    ),
                )

                if clave in cache:
                    resultado = cache[clave]

                else:
                    resultado = ejecutar_herramienta(
                        tools[nombre],
                        argumentos,
                    )

                    cache[clave] = resultado

            error = resultado.get("error")

            pasos.append(
                ToolStep(
                    tool=nombre,
                    args=argumentos if isinstance(argumentos, dict) else {},
                    result=resultado,
                    error=error,
                )
            )

            if not error and not resultado.get("refused"):
                fuentes.update(
                    resultado.get("sources", [])
                )

                datos = {
                    campo: valor
                    for campo, valor in resultado.items()
                    if campo != "sources"
                }

                texto_resultado = json.dumps(
                    datos,
                    ensure_ascii=False,
                )

                evidencias += "\n" + texto_resultado

                codigos.update(
                    find_codes(texto_resultado)
                )

                if nombre == "create_service_order":
                    numero_orden = resultado.get("order_id")

                    if numero_orden:
                        if numero_orden not in ordenes_creadas:
                            ordenes_creadas.append(numero_orden)

            mensajes.append(
                tool_message(llamada, resultado)
            )

    texto = (
        "Достигнут лимит вызовов инструментов. "
        "Работа не завершена.\n"
    )

    for paso in pasos:
        if paso.result and not paso.error:
            texto += json.dumps(
                paso.result,
                ensure_ascii=False,
            ) + "\n"

        elif paso.error:
            texto += paso.error + "\n"

    return crear_resultado(
        texto.strip(),
        pasos,
        fuentes,
    )
