"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def agregar_entidad(grafo, entidad, fuente):
    identificador = entidad.node_id

    if not grafo.has_node(identificador):
        grafo.add_node(
            identificador,
            type=entidad.type,
            name=entidad.name,
            sources=[],
        )

    fuentes = grafo.nodes[identificador]["sources"]

    if fuente not in fuentes:
        fuentes.append(fuente)


def resolver_conflictos(grafo):
    conflictos = 0

    for origen, destino in list(grafo.edges()):
        if origen == destino:
            continue

        if not grafo.has_edge(origen, destino):
            continue

        if not grafo.has_edge(destino, origen):
            continue

        relacion = grafo.edges[origen, destino]
        relacion_inversa = grafo.edges[destino, origen]

        if relacion["type"] != "REPLACED_BY":
            continue

        if relacion_inversa["type"] != "REPLACED_BY":
            continue

        conflictos += 1

        peso = relacion["weight"]
        peso_inverso = relacion_inversa["weight"]

        if peso > peso_inverso:
            grafo.remove_edge(destino, origen)

        elif peso < peso_inverso:
            grafo.remove_edge(origen, destino)

        else:
            grafo.remove_edge(origen, destino)
            grafo.remove_edge(destino, origen)

    grafo.graph["conflicts"] = conflictos


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    grafo = nx.DiGraph()

    for resultado in results:
        fuente = resultado.chunk_id

        for entidad in resultado.entities:
            agregar_entidad(grafo, entidad, fuente)

        for relacion in resultado.relations:

            if not relacion.matches_schema():
                continue

            agregar_entidad(
                grafo, relacion.subject, fuente
            )

            agregar_entidad(
                grafo, relacion.object, fuente
            )

            origen = relacion.subject.node_id
            destino = relacion.object.node_id

            if not grafo.has_edge(origen, destino):
                grafo.add_edge(
                    origen,
                    destino,
                    type=relacion.type,
                    weight=0,
                    sources=[],
                )

            datos_relacion = grafo.edges[origen, destino]

            if fuente not in datos_relacion["sources"]:
                datos_relacion["sources"].append(fuente)
                datos_relacion["weight"] += 1

    resolver_conflictos(grafo)

    return grafo


