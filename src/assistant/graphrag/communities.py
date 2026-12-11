"""Сообщества графа и их сводки. Требование FR-3."""

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    comunidades = []

    if graph.number_of_nodes() == 0:
        return comunidades

    grafo_no_dirigido = graph.to_undirected()

    if grafo_no_dirigido.number_of_edges() == 0:
        grupos = [{nodo} for nodo in grafo_no_dirigido.nodes]

    else:
        grupos = nx.community.louvain_communities(
            grafo_no_dirigido,
            weight="weight",
            seed=42,
        )

    for identificador, grupo in enumerate(grupos):
        comunidad = Community(
            community_id=identificador,
            nodes=sorted(grupo),
            summary="",
        )

        comunidades.append(comunidad)

    return comunidades


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    subgrafo = graph.subgraph(community.nodes)

    entidades = []
    relaciones = []
    fallos = {}

    for _nodo, datos in subgrafo.nodes(data=True):
        nombre = datos["name"]
        tipo = datos["type"]

        entidades.append(f"{tipo}: {nombre}")

    for origen, destino, datos in subgrafo.edges(data=True):
        nombre_origen = graph.nodes[origen]["name"]
        nombre_destino = graph.nodes[destino]["name"]

        tipo_relacion = datos["type"]
        peso = datos.get("weight", 1)

        relaciones.append(
            f"{nombre_origen} -{tipo_relacion}-> "
            f"{nombre_destino}, вес: {peso}"
        )

        if tipo_relacion == "FAILED":
            if nombre_destino not in fallos:
                fallos[nombre_destino] = 0

            fallos[nombre_destino] += peso

    estadisticas = []

    for componente, cantidad in fallos.items():
        estadisticas.append(
            f"{componente}: {cantidad}"
        )

    texto_entidades = "\n".join(entidades)
    texto_relaciones = "\n".join(relaciones)
    texto_estadisticas = "\n".join(estadisticas)

    prompt = f"""
Напиши краткую сводку сообщества графа знаний.

Используй только данные ниже.
Не придумывай новые факты и числа.
Максимум 150 слов.

Количество сущностей: {len(entidades)}
Количество связей: {len(relaciones)}

Сущности:
{texto_entidades}

Связи и их веса:
{texto_relaciones}

Количество отказов по весам связей:
{texto_estadisticas}

Объясни, какие сущности входят в сообщество,
как они связаны и какие компоненты чаще отказывают.
"""

    mensajes = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    respuesta = llm.chat(
        mensajes,
        max_tokens=512,
    )

    palabras = respuesta.content.strip().split()

    resumen = " ".join(palabras[:150])

    return resumen
