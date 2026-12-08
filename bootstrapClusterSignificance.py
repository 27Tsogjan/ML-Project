"""Estimate uncertainty in cluster-score comparisons and partition stability.
The score bootstrap resamples vehicles while holding the original partitions
fixed. The stability analysis instead refits each method on repeated 80%
subsamples and compares its labels with the original partition on those rows.
"""

from pathlib import Path
import argparse

import igraph as ig
import leidenalg as la
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score as adjustedRandScore, silhouette_score as silhouetteScore


baseDir = Path(__file__).resolve().parent.parent
outputDir = Path(__file__).resolve().parent
featureFile = baseDir / "kmeansResults" / "kmeansPreprocessedFeatures.npy"
kmeansLabelFile = baseDir / "kmeansResults" / "kmeansK3Labels.npy"
leidenLabelDir = baseDir / "leidenK20Rebuilt"
matrixDir = baseDir / "results"
distanceFiles = {
    "Euclidean": (matrixDir / "euclideanDistances.npy", "distance"),
    "Manhattan": (matrixDir / "manhattanDistances.npy", "distance"),
    "Cosine": (matrixDir / "cosineSimilarities.npy", "similarity"),
}
leidenFiles = {
    metric: leidenLabelDir / f"{metric.lower()}LeidenK20RebuiltLabels.npy"
    for metric in distanceFiles
}

SEED = 42
kNeighbors = 20
kmeansClusters = 3
wardClusters = 3
bootstrapSampleSize = 1000
subsampleFraction = 0.8


def loadLabels(path, expectedRows, method):
    labels = np.asarray(np.load(path, allow_pickle=False)).reshape(-1)
    if len(labels) != expectedRows:
        raise ValueError(
            f"{method}: expected {expectedRows} labels, found {len(labels)}."
        )
    if pd.isna(labels).any():
        raise ValueError(f"{method}: labels contain missing values.")
    return labels


def makeKnnEdges(matrix, rowIndices, matrixType, k):
    n = len(rowIndices)
    if n <= k:
        raise ValueError(f"Need more than {k} sampled vehicles to build a graph.")

    neighbors = np.empty((n, k), dtype=np.int32)
    for localIndex, originalIndex in enumerate(rowIndices):
        scores = np.asarray(matrix[originalIndex, rowIndices]).copy()
        if matrixType == "distance":
            scores[localIndex] = np.inf
            neighbors[localIndex] = np.argpartition(scores, k - 1)[:k]
        else:
            scores[localIndex] = -np.inf
            neighbors[localIndex] = np.argpartition(scores, -k)[-k:]

    sources = np.repeat(np.arange(n, dtype=np.int32), k)
    targets = neighbors.reshape(-1)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(zip(sources.tolist(), targets.tolist()))
    return graph


def graphPartition(graph, method, seed):
    if method == "Louvain":
        communities = nx.community.louvain_communities(
            graph, weight=None, seed=seed
        )
        labels = np.full(graph.number_of_nodes(), -1, dtype=np.int32)
        for cluster, nodes in enumerate(communities):
            labels[list(nodes)] = cluster
        return labels

    graphIgraph = ig.Graph(
        n=graph.number_of_nodes(),
        edges=list(graph.edges()),
        directed=False,
    )
    partition = la.find_partition(
        graphIgraph,
        la.ModularityVertexPartition,
        seed=seed,
    )
    return np.asarray(partition.membership, dtype=np.int32)


def bootstrapSilhouetteComparisons(X, labelsByMethod, replicates, seed):
    methods = list(labelsByMethod)
    pairs = [
        ("K-Means k=3", "Hierarchical - Ward k=3"),
        ("Leiden - Euclidean", "Louvain - Euclidean"),
        ("Leiden - Manhattan", "Louvain - Manhattan"),
        ("Leiden - Cosine", "Louvain - Cosine"),
    ]
    for methodA, methodB in pairs:
        if methodA not in labelsByMethod or methodB not in labelsByMethod:
            raise ValueError(f"Missing labels for comparison: {methodA}, {methodB}")

    rng = np.random.RandomState(seed)
    bootstrapScores = {method: [] for method in methods}
    bootstrapDifferences = {f"{a} minus {b}": [] for a, b in pairs}
    n = len(X)
    sampleSize = min(bootstrapSampleSize, n)

    for replicate in range(replicates):
        indices = rng.randint(0, n, size=sampleSize)
        scores = {}
        for method, labels in labelsByMethod.items():
            sampledLabels = labels[indices]
            if len(np.unique(sampledLabels)) < 2:
                raise ValueError(
                    f"{method} has fewer than two clusters in bootstrap "
                    f"replicate {replicate}."
                )
            scores[method] = silhouetteScore(
                X[indices], sampledLabels, metric="euclidean"
            )
            bootstrapScores[method].append(scores[method])

        for methodA, methodB in pairs:
            bootstrapDifferences[f"{methodA} minus {methodB}"].append(
                scores[methodA] - scores[methodB]
            )

        if (replicate + 1) % 25 == 0 or replicate + 1 == replicates:
            print(f"Silhouette bootstrap: {replicate + 1}/{replicates}")

    scoreRows = []
    for method, values in bootstrapScores.items():
        scoreRows.append({
            "method": method,
            "bootstrap_replicates": replicates,
            "sample_size": sampleSize,
            "silhouette_mean": float(np.mean(values)),
            "silhouette_ci_2_5": float(np.percentile(values, 2.5)),
            "silhouette_ci_97_5": float(np.percentile(values, 97.5)),
        })

    differenceRows = []
    bonferroniTailPercent = 2.5 / len(bootstrapDifferences)
    for comparison, values in bootstrapDifferences.items():
        lower = float(np.percentile(values, 2.5))
        upper = float(np.percentile(values, 97.5))
        familywiseLower = float(
            np.percentile(values, bonferroniTailPercent)
        )
        familywiseUpper = float(
            np.percentile(values, 100 - bonferroniTailPercent)
        )
        differenceRows.append({
            "comparison": comparison,
            "bootstrap_replicates": replicates,
            "sample_size": sampleSize,
            "mean_difference": float(np.mean(values)),
            "difference_ci_2_5": lower,
            "difference_ci_97_5": upper,
            "interval_excludes_zero": bool(
                lower > 0 or upper < 0
            ),
            "bonferroni_familywise_ci_lower": familywiseLower,
            "bonferroni_familywise_ci_upper": familywiseUpper,
            "bonferroni_interval_excludes_zero": bool(
                familywiseLower > 0 or familywiseUpper < 0
            ),
        })
    return pd.DataFrame(scoreRows), pd.DataFrame(differenceRows)


def refitOnSubsample(X, rowIndices, matrices, seed):
    xSample = X[rowIndices]
    fitted = {
        "K-Means k=3": KMeans(
            n_clusters=kmeansClusters,
            n_init=20,
            random_state=seed,
        ).fit_predict(xSample),
        "Hierarchical - Ward k=3": AgglomerativeClustering(
            n_clusters=wardClusters,
            linkage="ward",
        ).fit_predict(xSample),
    }

    for metric, (matrix, matrixType) in matrices.items():
        graph = makeKnnEdges(matrix, rowIndices, matrixType, kNeighbors)
        for algorithm in ("Leiden", "Louvain"):
            method = f"{algorithm} - {metric}"
            fitted[method] = graphPartition(graph, algorithm, seed)
    return fitted


def runStability(
    X,
    originalLabels,
    matrices,
    replicates,
    fraction,
    seed,
):
    n = len(X)
    sampleSize = int(n * fraction)
    if sampleSize <= kNeighbors:
        raise ValueError("Subsample is too small to build the configured KNN graph.")

    rng = np.random.RandomState(seed)
    records = []
    for replicate in range(replicates):
        rowIndices = np.sort(rng.choice(n, size=sampleSize, replace=False))
        refitted = refitOnSubsample(
            X, rowIndices, matrices, seed + replicate
        )
        for method, labels in refitted.items():
            ari = adjustedRandScore(
                originalLabels[method][rowIndices], labels
            )
            records.append({
                "replicate": replicate + 1,
                "method": method,
                "subsample_fraction": fraction,
                "sample_size": sampleSize,
                "ari_vs_original_on_subsample": ari,
            })
        print(f"Stability subsample: {replicate + 1}/{replicates}")

    detailed = pd.DataFrame(records)
    summary = (
        detailed.groupby("method")["ari_vs_original_on_subsample"]
        .agg(
            replicates="count",
            mean_ari="mean",
            median_ari="median",
            std_ari="std",
            minimum_ari="min",
            maximum_ari="max",
        )
        .reset_index()
    )
    summary["ari_p10"] = detailed.groupby("method")[
        "ari_vs_original_on_subsample"
    ].quantile(0.10).to_numpy()
    summary["ari_p90"] = detailed.groupby("method")[
        "ari_vs_original_on_subsample"
    ].quantile(0.90).to_numpy()
    return detailed, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-replicates", type=int, default=200)
    parser.add_argument("--stability-replicates", type=int, default=30)
    parser.add_argument("--subsample-fraction", type=float, default=subsampleFraction)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--skip-stability",
        action="store_true",
        help="Only update the paired silhouette bootstrap outputs.",
    )
    args = parser.parse_args()
    if args.bootstrap_replicates < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    if not args.skip_stability and args.stability_replicates < 1:
        raise ValueError("Stability replicate count must be positive.")
    if not 0 < args.subsample_fraction < 1:
        raise ValueError("Subsample fraction must be strictly between 0 and 1.")

    X = np.load(featureFile, allow_pickle=False)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError(f"Invalid preprocessed feature matrix: {X.shape}")
    n = X.shape[0]
    print(f"Loaded {n:,} vehicles and {X.shape[1]} features.")

    originalLabels = {
        "K-Means k=3": loadLabels(kmeansLabelFile, n, "K-Means k=3"),
    }
    for metric, path in leidenFiles.items():
        originalLabels[f"Leiden - {metric}"] = loadLabels(
            path, n, f"Leiden - {metric}"
        )
    originalLabels["Hierarchical - Ward k=3"] = loadLabels(
        outputDir / "hierarchicalWardK3Labels.npy",
        n,
        "Hierarchical - Ward k=3",
    )
    for metric in distanceFiles:
        originalLabels[f"Louvain - {metric}"] = loadLabels(
            outputDir / f"louvain{metric.lower()}K{kNeighbors}Labels.npy",
            n,
            f"Louvain - {metric}",
        )

    print("Estimating paired bootstrap silhouette intervals...")
    scoreSummary, differenceSummary = bootstrapSilhouetteComparisons(
        X,
        originalLabels,
        args.bootstrap_replicates,
        args.seed,
    )
    scorePath = outputDir / "bootstrapSilhouetteIntervals.csv"
    differencePath = outputDir / "bootstrapSilhouetteDifferences.csv"
    scoreSummary.to_csv(scorePath, index=False)
    differenceSummary.to_csv(differencePath, index=False)

    print("\nPaired silhouette difference intervals:")
    print(differenceSummary.to_string(index=False))
    print(f"\nWrote {scorePath}")
    print(f"Wrote {differencePath}")

    if not args.skip_stability:
        print("Loading distance matrices for refit stability analysis...")
        matrices = {
            metric: (
                np.load(path, mmap_mode="r", allow_pickle=False),
                matrixType,
            )
            for metric, (path, matrixType) in distanceFiles.items()
        }
        for metric, (matrix, _) in matrices.items():
            if matrix.shape != (n, n):
                raise ValueError(
                    f"{metric} matrix has shape {matrix.shape}; expected {(n, n)}."
                )

        print(
            f"Refitting methods on {args.stability_replicates} "
            f"{args.subsample_fraction:.0%} subsamples..."
        )
        stabilityDetailed, stabilitySummary = runStability(
            X,
            originalLabels,
            matrices,
            args.stability_replicates,
            args.subsample_fraction,
            args.seed,
        )
        stabilityPath = outputDir / "subsampleStabilityReplicates.csv"
        stabilitySummaryPath = outputDir / "subsampleStabilitySummary.csv"
        stabilityDetailed.to_csv(stabilityPath, index=False)
        stabilitySummary.to_csv(stabilitySummaryPath, index=False)
        print("\nSubsample partition stability:")
        print(stabilitySummary.to_string(index=False))
        print(f"\nWrote {stabilitySummaryPath}")
        print(f"Wrote {stabilityPath}")


if __name__ == "__main__":
    main()
