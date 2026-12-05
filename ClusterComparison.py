import os
import numpy as np
import networkx as nx
import igraph as ig
import leidenalg as la
import pandas as pd

# 1. Configuration

K = 20
SEED = 42
outputDir = "leidenK20Rebuilt"
matrixDir = "results"

os.makedirs(outputDir, exist_ok=True)

# 2. Load and validate distance/similarity matrices

matrices = {
    "Euclidean": (
        os.path.join(matrixDir, "euclideanDistances.npy"),
        "distance"
    ),
    "Manhattan": (
        os.path.join(matrixDir, "manhattanDistances.npy"),
        "distance"
    ),
    "Cosine": (
        os.path.join(matrixDir, "cosineSimilarities.npy"),
        "similarity"
    )
}

loadedMatrices = {}

for name, (filename, matrixType) in matrices.items():
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Could not find {filename}. "
            "Check that the script is running from the correct directory."
        )

    matrix = np.load(filename, mmap_mode="r")

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"{name} matrix must be square. Shape: {matrix.shape}"
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            f"{name} matrix contains NaN or infinite values."
        )

    if not np.allclose(matrix, matrix.T, atol=1e-5):
        raise ValueError(
            f"{name} matrix is not symmetric within tolerance."
        )

    if matrix.shape[0] <= K:
        raise ValueError(
            f"K={K} is too large for {matrix.shape[0]} vehicles."
        )

    loadedMatrices[name] = (matrix, matrixType)

    print(f"{name} matrix loaded: {matrix.shape}")


# 3. Build an undirected KNN graph and run Leiden

summary = []

for name, (matrix, matrixType) in loadedMatrices.items():

    print("\n" + "=" * 60)
    print(f"Processing {name} KNN graph (K={K})")
    print("=" * 60)

    n = matrix.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Each vehicle selects its K closest neighbors.
    # The graph is undirected: an edge is retained if
    # either vehicle selects the other.
    for i in range(n):

        row = np.asarray(matrix[i]).copy()

        # Exclude the vehicle itself.
        if matrixType == "distance":
            row[i] = np.inf

            neighbors = np.argpartition(
                row, K - 1
            )[:K]

            # Sort from closest to farthest.
            neighbors = neighbors[
                np.argsort(row[neighbors])
            ]

        else:
            # For cosine similarity, larger is more similar.
            row[i] = -np.inf

            neighbors = np.argpartition(
                row, -K
            )[-K:]

            # Sort from most to least similar.
            neighbors = neighbors[
                np.argsort(row[neighbors])[::-1]
            ]

        for neighbor in neighbors:
            G.add_edge(i, int(neighbor))

    print("Number of nodes:", G.number_of_nodes())
    print("Number of edges:", G.number_of_edges())

    # Graph diagnostics
    components = list(nx.connected_components(G))
    degrees = np.array([d for _, d in G.degree()])

    print("Connected components:", len(components))
    print(
        "Largest connected component:",
        max(map(len, components))
    )
    print(
        "Smallest connected component:",
        min(map(len, components))
    )
    print("Minimum degree:", degrees.min())
    print("Maximum degree:", degrees.max())
    print("Average degree:", degrees.mean())

    # Convert to igraph while retaining the node order.
    gIgraph = ig.Graph.from_networkx(G)

    # Run unweighted Leiden community detection.
    partition = la.find_partition(
        gIgraph,
        la.ModularityVertexPartition,
        seed=SEED
    )

    labels = np.asarray(partition.membership)

    if len(labels) != n:
        raise ValueError(
            f"{name}: expected {n} labels, got {len(labels)}."
        )

    uniqueLabels, counts = np.unique(
        labels, return_counts=True
    )

    print("Number of Leiden communities:", len(uniqueLabels))
    print(f"Modularity: {partition.modularity:.4f}")
    print("Smallest community:", counts.min())
    print("Largest community:", counts.max())
    print("Average community size:", counts.mean())

    # Save labels without overwriting the original files.
    labelFile = os.path.join(
        outputDir,
        f"{name.lower()}LeidenK20RebuiltLabels.npy"
    )

    np.save(labelFile, labels)

    # Save a summary of community sizes.
    sizeFile = os.path.join(
        outputDir,
        f"{name.lower()}LeidenK20RebuiltClusterSizes.csv"
    )

    pd.DataFrame({
        "Community": uniqueLabels,
        "Vehicle_Count": counts
    }).sort_values(
        "Vehicle_Count", ascending=False
    ).to_csv(sizeFile, index=False)

    summary.append({
        "Distance_or_Similarity": name,
        "K_Neighbors": K,
        "Number_of_Nodes": G.number_of_nodes(),
        "Number_of_Edges": G.number_of_edges(),
        "Connected_Components": len(components),
        "Number_of_Communities": len(uniqueLabels),
        "Modularity": partition.modularity,
        "Smallest_Community": counts.min(),
        "Largest_Community": counts.max(),
        "Average_Community_Size": counts.mean(),
        "Label_File": labelFile
    })

    print("Saved labels to:", labelFile)
    print("Saved community sizes to:", sizeFile)


# 4. Save combined graph and Leiden summary

summaryDf = pd.DataFrame(summary)

summaryFile = os.path.join(
    outputDir,
    "leidenK20RebuiltSummary.csv"
)

summaryDf.to_csv(summaryFile, index=False)

print("\n" + "=" * 60)
print("LEIDEN K=20 SUMMARY")
print("=" * 60)

print(summaryDf.to_string(index=False))
print("\nSummary saved to:", summaryFile)