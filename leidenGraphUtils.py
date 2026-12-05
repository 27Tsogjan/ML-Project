"""Shared graph construction and Leiden execution for metric experiments."""

import igraph as ig
import leidenalg
import networkx as nx
import numpy as np


def buildKnnGraph(matrix, k, similarity=False):
    n = matrix.shape[0]
    graph = nx.Graph()
    graph.add_nodes_from(range(n))

    for index in range(n):
        scores = matrix[index].copy()
        scores[index] = -np.inf if similarity else np.inf
        if similarity:
            neighbors = np.argpartition(scores, -k)[-k:]
        else:
            neighbors = np.argpartition(scores, k - 1)[:k]
        for neighbor in neighbors:
            graph.add_edge(index, int(neighbor))

    return graph


def toIgraph(graph):
    return ig.Graph.from_networkx(graph)


def runLeiden(graphIgraph):
    partition = leidenalg.find_partition(
        graphIgraph,
        leidenalg.ModularityVertexPartition,
        seed=42,
    )
    labels = np.array(partition.membership)
    return partition, labels
