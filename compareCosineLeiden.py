
from pathlib import Path

import numpy as np
import networkx as nx
from leidenGraphUtils import buildKnnGraph, runLeiden, toIgraph

from sklearn.metrics import silhouette_score as silhouetteScore


# 1. Load and check the cosine similarity matrix

matrixDir = Path(__file__).resolve().parent / "results"
similarities = np.load(matrixDir / "cosineSimilarities.npy")

n = similarities.shape[0]

print("Matrix shape:", similarities.shape)
print("Minimum similarity:", similarities.min())
print("Maximum similarity:", similarities.max())
print("Contains only finite values:", np.isfinite(similarities).all())
print(
    "Maximum symmetry difference:",
    np.max(np.abs(similarities - similarities.T))
)

if similarities.shape != (n, n):
    raise ValueError("The cosine similarity matrix must be square.")

if not np.isfinite(similarities).all():
    raise ValueError("The matrix contains missing or infinite values.")

if similarities.min() < -1 - 1e-6 or similarities.max() > 1 + 1e-6:
    raise ValueError("Similarity values fall outside the valid cosine range.")

if not np.allclose(similarities, similarities.T, atol=1e-5):
    raise ValueError("The cosine similarity matrix is not symmetric.")

# Remove tiny floating-point differences between mirrored entries.
similarities = (similarities + similarities.T) / 2

# Cosine distance is used for silhouette evaluation.
cosineDistances = 1 - similarities
np.fill_diagonal(cosineDistances, 0)


# 2. Select the same 2,000 vehicles for evaluation

rng = np.random.default_rng(42)
sampleIndices = rng.choice(n, size=2000, replace=False)

sampleDistances = cosineDistances[
    np.ix_(sampleIndices, sampleIndices)
]


# 3. Build a graph and run Leiden for each K

for K in [10, 15, 20]:

    print(f"\n{'=' * 45}")
    print(f"COSINE SIMILARITY — K = {K}")
    print(f"{'=' * 45}")

    G = buildKnnGraph(similarities, K, similarity=True)

    # Graph connectivity statistics.
    components = list(nx.connected_components(G))
    largestComponent = max(len(c) for c in components)

    print("Number of edges:", G.number_of_edges())
    print("Connected components:", len(components))
    print(
        "Largest component:",
        f"{largestComponent / n * 100:.2f}% of vehicles"
    )
    print("Average degree:", f"{np.mean([d for _, d in G.degree()]):.2f}")

    # Convert NetworkX graph to igraph for Leiden.
    gIgraph = toIgraph(G)

    # Confirm that graph vertices match matrix row order.
    if gIgraph.vs["_nx_name"] != list(range(n)):
        raise ValueError("Graph vertex order does not match matrix order.")

    partition, labels = runLeiden(gIgraph)

    # Save the community assignment for each vehicle.
    np.save(f"cosineLeidenK{K}Labels.npy", labels)

    # Community statistics.
    uniqueLabels, counts = np.unique(labels, return_counts=True)

    print("Leiden communities:", len(uniqueLabels))
    print("Modularity:", f"{partition.modularity:.4f}")
    print("Largest community:", counts.max())
    print("Smallest community:", counts.min())
    print("Average community size:", f"{counts.mean():.2f}")

    # Evaluate silhouette on the same 2,000 vehicles.
    sampleLabels = labels[sampleIndices]
    representedCommunities = len(np.unique(sampleLabels))

    if 2 <= representedCommunities < len(sampleIndices):
        score = silhouetteScore(
            sampleDistances,
            sampleLabels,
            metric="precomputed"
        )
        print("Communities in sample:", representedCommunities)
        print("Cosine-distance silhouette:", f"{score:.4f}")
    else:
        print("Silhouette score unavailable for this sample.")
