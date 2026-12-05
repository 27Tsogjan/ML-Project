from pathlib import Path

import numpy as np
import networkx as nx
from leidenGraphUtils import buildKnnGraph, runLeiden, toIgraph
from sklearn.metrics import silhouette_score as silhouetteScore

# Step 1: Load the Manhattan distance matrix

matrixDir = Path(__file__).resolve().parent / "results"
manhattan = np.load(matrixDir / "manhattanDistances.npy")

n = manhattan.shape[0]

if manhattan.shape != (n, n):
    raise ValueError("The distance matrix must be square.")

print("Number of vehicles:", n)

# Step 2: Select a reproducible sample

rng = np.random.default_rng(42)

sampleSize = 2000

sampleIndices = rng.choice(
    n,
    size=sampleSize,
    replace=False
)

sampleDistances = manhattan[
    np.ix_(sampleIndices, sampleIndices)
]

print("Sample distance matrix shape:", sampleDistances.shape)

# Step 3: Test different K values

kValues = [10, 15, 20]

for K in kValues:

    print(f"\n{'=' * 45}")
    print(f"MANHATTAN DISTANCE: K = {K}")
    print(f"{'=' * 45}")

    G = buildKnnGraph(manhattan, K)

    # Step 4: Evaluate graph connectivity

    components = list(nx.connected_components(G))

    largestComponent = max(
        len(component) for component in components
    )

    largestPercentage = largestComponent / n * 100

    degrees = [degree for _, degree in G.degree()]

    print("Number of edges:", G.number_of_edges())
    print("Connected components:", len(components))
    print(f"Largest component: {largestPercentage:.2f}%")
    print(f"Average degree: {np.mean(degrees):.2f}")

    # Step 5: Run Leiden

    gIgraph = toIgraph(G)

    # Confirm that the vertex order matches vehicle indices
    vertexNames = gIgraph.vs["_nx_name"]

    if list(vertexNames) != list(range(n)):
        raise ValueError(
            "Graph vertex order does not match vehicle indices."
        )

    partition, labels = runLeiden(gIgraph)

    # Calculate community sizes
    clusters, counts = np.unique(
        labels, return_counts=True
    )

    print("Number of Leiden communities:", len(clusters))
    print("Modularity:", round(partition.modularity, 4))
    print("Largest community:", counts.max())
    print("Smallest community:", counts.min())
    print("Average community size:", round(counts.mean(), 2))

    # Save community labels
    labelFile = f"manhattanLeidenK{K}Labels.npy"
    np.save(labelFile, labels)

    print("Labels saved to:", labelFile)

    # Step 6: Calculate silhouette score

    sampleLabels = labels[sampleIndices]

    sampleCommunities = np.unique(sampleLabels)

    print(
        "Communities represented in sample:",
        len(sampleCommunities)
    )

    if 2 <= len(sampleCommunities) < sampleSize:

        score = silhouetteScore(
            sampleDistances,
            sampleLabels,
            metric="precomputed"
        )

        print(f"Silhouette score: {score:.4f}")

    else:
        print("Silhouette score could not be calculated.")