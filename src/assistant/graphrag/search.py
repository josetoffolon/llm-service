"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""
import json
from itertools import combinations

import networkx as nx

from assistant.infra.grounding import (
    code_type,
    find_codes,
    find_names,
)
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase


def crear_rechazo():
    return Answer(
        text="В базе знаний не найдено.",
        refused=True,
    )


def obtener_fuentes(fuentes):
    documentos = set()

    for fuente in fuentes:
        documento = fuente.split("#", 1)[0]
        documentos.add(documento)

    return sorted(documentos)


def buscar_anclas(pregunta, base_conocimiento):
    grafo = base_conocimiento.graph
    anclas = set()

    for codigo in find_codes(pregunta):
        tipo = code_type(codigo)
        identificador = f"{tipo}:{codigo}"

        if identificador not in grafo:
            return None

        anclas.add(identificador)

    nombres = find_names(
        pregunta,
        base_conocimiento.vocabulary,
    )

    for tipo, nombre in nombres:
        identificador = f"{tipo}:{nombre}"

        if identificador in grafo:
            anclas.add(identificador)

    return sorted(anclas)


def buscar_relaciones(grafo, anclas):
    relaciones = set()
    grafo_no_dirigido = grafo.to_undirected()

    if len(anclas) == 1:
        vecinos = nx.single_source_shortest_path_length(
            grafo_no_dirigido,
            anclas[0],
            cutoff=2,
        )

        subgrafo = grafo.subgraph(vecinos.keys())

        relaciones.update(subgrafo.edges())

    else:
        for origen, destino in combinations(anclas, 2):
            caminos = nx.all_simple_paths(
                grafo_no_dirigido,
                origen,
                destino,
                cutoff=3,
            )

            for camino in caminos:
                for primero, segundo in zip(
                    camino, camino[1:], strict=False
                ):
                    if grafo.has_edge(primero, segundo):
                        relaciones.add((primero, segundo))

                    if grafo.has_edge(segundo, primero):
                        relaciones.add((segundo, primero))

    return relaciones


def agregar_reemplazos(grafo, relaciones):
    piezas = set()

    for origen, destino in relaciones:
        if grafo.nodes[origen]["type"] == "Part":
            piezas.add(origen)

        if grafo.nodes[destino]["type"] == "Part":
            piezas.add(destino)

    pendientes = sorted(piezas)
    visitados = set()

    while pendientes:
        pieza = pendientes.pop()

        if pieza in visitados:
            continue

        visitados.add(pieza)

        for destino in grafo.successors(pieza):
            datos = grafo.edges[pieza, destino]

            if datos["type"] == "REPLACED_BY":
                relaciones.add((pieza, destino))

                if destino not in visitados:
                    pendientes.append(destino)

    return relaciones

def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    grafo = kb.graph
    anclas = buscar_anclas(question, kb)

    if not anclas:
        return crear_rechazo()

    relaciones = buscar_relaciones(grafo, anclas)

    if not relaciones:
        return crear_rechazo()

    relaciones = agregar_reemplazos(grafo, relaciones)

    hechos = []
    fuentes = []
    longitud = 0

    for origen, destino in sorted(relaciones):
        datos = grafo.edges[origen, destino]

        nombre_origen = grafo.nodes[origen]["name"]
        nombre_destino = grafo.nodes[destino]["name"]
        tipo = datos["type"]

        hecho = (
            f"{len(hechos) + 1}. "
            f"{nombre_origen} -{tipo}-> {nombre_destino}"
        )

        if longitud + len(hecho) + 1 > 8000:
            break

        hechos.append(hecho)
        longitud += len(hecho) + 1

        fuentes.extend(datos.get("sources", []))

    if not hechos:
        return crear_rechazo()

    texto_hechos = "\n".join(hechos)

    prompt = f"""
Ты ассистент сервисной службы.

Ответь на вопрос только по указанным фактам.
Не придумывай детали, коды и другую информацию.

Если деталь была заменена, укажи последнюю
деталь в цепочке REPLACED_BY.

Если информации недостаточно, напиши:
В базе знаний не найдено.

Вопрос:
{question}

Факты:
{texto_hechos}
"""

    mensajes = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    respuesta = llm.chat(mensajes)
    texto = respuesta.content.strip()

    if not texto or "в базе знаний не найдено" in texto.lower():
        return crear_rechazo()

    return Answer(
        text=texto,
        facts=hechos,
        sources=obtener_fuentes(fuentes),
        refused=False,
    )


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    respuestas_parciales = []
    fuentes = []

    for comunidad in kb.communities:

        prompt = f"""
Ответь на вопрос по сводке сообщества.

Используй только информацию из сводки.
Оцени полезность ответа от 0 до 10.
Если информации нет, поставь 0.

Верни JSON с полями answer и score.

Вопрос:
{question}

Сводка:
{comunidad.summary}
"""

        mensajes = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        respuesta = llm.chat(
            mensajes,
            json_schema=MAP_SCHEMA,
        )

        try:
            datos = json.loads(respuesta.content)

            puntuacion = datos["score"]
            texto = datos["answer"]

            if type(puntuacion) is not int:
                continue

            if not 0 < puntuacion <= 10:
                continue

            if not isinstance(texto, str):
                continue

            if not texto.strip():
                continue

        except (ValueError, KeyError, TypeError):
            continue

        respuestas_parciales.append(texto)

        for nodo in comunidad.nodes:
            if nodo in kb.graph:
                fuentes.extend(
                    kb.graph.nodes[nodo].get("sources", [])
                )

    if not respuestas_parciales:
        return crear_rechazo()

    texto_parcial = "\n".join(respuestas_parciales)

    prompt_final = f"""
Объедини частичные ответы в один общий ответ.

Используй только информацию из частичных ответов.
Не добавляй новые факты и числа.

Если информации недостаточно, напиши:
В базе знаний не найдено.

Вопрос:
{question}

Частичные ответы:
{texto_parcial}
"""

    mensajes = [
        {
            "role": "user",
            "content": prompt_final,
        }
    ]

    respuesta = llm.chat(mensajes)
    texto = respuesta.content.strip()

    if not texto or "в базе знаний не найдено" in texto.lower():
        return crear_rechazo()

    return Answer(
        text=texto,
        sources=obtener_fuentes(fuentes),
        refused=False,
    )
