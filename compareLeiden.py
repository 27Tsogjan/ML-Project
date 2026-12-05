from pathlib import Path

import numpy as np
import networkx as nx
from leidenGraphUtils import buildKnnGraph, runLeiden, toIgraph

# Load the Euclidean distance matrix
matrixDir = Path(__file__).resolve().parent / "results"
euclidean = np.load(matrixDir / "euclideanDistances.npy")

n = euclidean.shape[0]

# Values of K to compare
kValues = [10, 15, 20]

print("Number of vehicles:", n)
print("K values to test:", kValues)

for K in kValues:

    print(f"\n{'=' * 40}")
    print(f"Testing K = {K}")
    print(f"{'=' * 40}")

    # Create the K-nearest-neighbor graph.
    G = buildKnnGraph(euclidean, K)

    # Check connectivity.
    components = list(nx.connected_components(G))

    largestComponent = max(
        len(component) for component in components
    )

    largestPercentage = largestComponent / n * 100

    # Convert to igraph and run Leiden.
    gIgraph = toIgraph(G)
    partition, leidenLabels = runLeiden(gIgraph)

    # Calculate community sizes.
    clusters, counts = np.unique(
        leidenLabels, return_counts=True
    )

    # Print the results.
    print("Number of edges:", G.number_of_edges())
    print("Connected components:", len(components))
    print(f"Largest component: {largestPercentage:.2f}%")
    print("Number of Leiden communities:", len(clusters))
    print("Modularity:", round(partition.modularity, 4))
    print("Largest Leiden community:", counts.max())
    print("Smallest Leiden community:", counts.min())
    print("Average community size:", round(counts.mean(), 2))

    # Save the labels.
    np.save(f"euclideanLeidenK{K}Labels.npy", leidenLabels)
    print(f"Labels saved to euclideanLeidenK{K}Labels.npy")