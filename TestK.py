from pathlib import Path

import numpy as np
import networkx as nx

# Load the Euclidean distance matrix
matrixDir = Path(__file__).resolve().parent / "results"
euclidean = np.load(matrixDir / "euclideanDistances.npy")

n = euclidean.shape[0]

# Test different numbers of neighbors
kValues = [5, 10, 15, 20]

for K in kValues:

    print(f"\nTesting K = {K}")

    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Find the K nearest neighbors of each vehicle
    for i in range(n):

        distances = euclidean[i].copy()

        # Exclude the vehicle itself
        distances[i] = np.inf

        # Select the K smallest distances
        neighbors = np.argpartition(
            distances, K - 1
        )[:K]

        # Add undirected edges
        for neighbor in neighbors:
            G.add_edge(i, int(neighbor))

    # Calculate connected components
    components = list(nx.connected_components(G))

    largestComponent = max(
        len(component) for component in components
    )

    largestPercentage = (
        largestComponent / n
    ) * 100

    # Calculate degree statistics
    degrees = [degree for _, degree in G.degree()]

    print("Number of edges:", G.number_of_edges())
    print("Connected components:", len(components))
    print("Largest component:", largestComponent)
    print(f"Largest component percentage: {largestPercentage:.2f}%")
    print(f"Average degree: {np.mean(degrees):.2f}")