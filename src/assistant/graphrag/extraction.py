"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import (
    CODE_TYPES,
    canonical_name,
    find_codes,
)
from assistant.infra.llm import LLMClient, LLMError
from assistant.infra.schemas import (
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    diccionario = vocabulary()
    codigos = find_codes(chunk.text)

    mensajes = [
        {
            "role": "user",
            "content": crear_prompt(
                chunk.text, diccionario
            ),
        }
    ]

    for _intento in range(2):
        resultado = ExtractionResult(
            chunk.chunk_id, chunk.doc_id
        )

        try:
            respuesta = llm.chat(
                mensajes,
                json_schema=EXTRACTION_SCHEMA,
                max_tokens=2048,
            )

            datos = json.loads(respuesta.content)

            if not isinstance(datos, dict):
                raise ValueError("JSON incorrecto")

            if not isinstance(datos["entities"], list):
                raise ValueError("Entidades incorrectas")

            if not isinstance(datos["relations"], list):
                raise ValueError("Relaciones incorrectas")

            entidades = {}

            for elemento in datos["entities"]:
                tipo = elemento["type"]
                nombre = elemento["name"]

                if not isinstance(tipo, str):
                    raise ValueError("Tipo incorrecto")

                if not isinstance(nombre, str):
                    raise ValueError("Nombre incorrecto")

                entidad = validar_entidad(
                    tipo,
                    nombre,
                    codigos,
                    diccionario,
                )

                if entidad is None:
                    resultado.dropped += 1
                    continue

                entidades[entidad.node_id] = entidad

            for elemento in datos["relations"]:
                origen = validar_entidad(
                    elemento["subject_type"],
                    elemento["subject"],
                    codigos,
                    diccionario,
                )

                destino = validar_entidad(
                    elemento["object_type"],
                    elemento["object"],
                    codigos,
                    diccionario,
                )

                tipo_relacion = elemento["type"]

                if origen is None or destino is None:
                    resultado.dropped += 1
                    continue

                relacion = Relation(
                    origen, tipo_relacion, destino
                )

                if not relacion.matches_schema():
                    resultado.dropped += 1
                    continue

                entidades[origen.node_id] = origen
                entidades[destino.node_id] = destino

                if relacion not in resultado.relations:
                    resultado.relations.append(relacion)

            resultado.entities = list(entidades.values())

            return resultado

        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            LLMError,
        ):
            continue

    return ExtractionResult(
        chunk.chunk_id, chunk.doc_id
    )

def crear_prompt(texto, diccionario):
    relaciones = []

    for nombre, tipos in RELATION_SIGNATURES.items():
        relaciones.append(
            f"{tipos[0]} -{nombre}-> {tipos[1]}"
        )

    esquema_relaciones = "\n".join(relaciones)

    ejemplo = {
        "entities": [
            {"type": "Part", "name": "P-1042"},
            {"type": "Part", "name": "P-1042B"},
        ],
        "relations": [
            {
                "subject_type": "Part",
                "subject": "P-1042",
                "type": "REPLACED_BY",
                "object_type": "Part",
                "object": "P-1042B",
            }
        ],
    }

    return f"""
Извлеки сущности и связи из технического документа.

Используй только информацию из текста.
Не придумывай коды деталей и моделей.

Допустимые отношения:
{esquema_relaciones}

Словарь названий:
{json.dumps(diccionario, ensure_ascii=False)}

Пример ответа:
{json.dumps(ejemplo, ensure_ascii=False)}

Верни только JSON с полями entities и relations.
Включи сущности с обоих концов каждой связи.

Документ:
{texto}
"""


def validar_entidad(tipo, nombre, codigos, diccionario):
    nombre_normalizado = canonical_name(
        tipo, nombre, diccionario
    )

    if nombre_normalizado is None:
        return None

    if tipo in CODE_TYPES:
        if nombre_normalizado not in codigos:
            return None

    return Entity(tipo, nombre_normalizado)
