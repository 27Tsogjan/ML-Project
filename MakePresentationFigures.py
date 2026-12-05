"""Generate presentation charts and slide-ready example data."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE


analysisDir = Path(__file__).resolve().parent
baseDir = analysisDir.parent
sourceFile = baseDir / "usedCarsSample10000.xlsx"
featureFile = baseDir / "FeatureMatrix.xlsx"
kmeansFeatureFile = (
    baseDir / "kmeansResults" / "kmeansPreprocessedFeatures.npy"
)
kmeansLabelFile = baseDir / "kmeansResults" / "kmeansK3Labels.npy"
wardCutFile = analysisDir / "hierarchicalCutMetrics.csv"
familyWorkbook = analysisDir / "familySearchBenchmark.xlsx"
exampleWorkbook = analysisDir / "slide6ExampleListings.xlsx"
tsneCoordinatesFile = analysisDir / "tsneK3Coordinates.csv"
tsneFigure = analysisDir / "reportTsneClusters.png"


def makeKmeansProfileFigure():
    features = pd.read_excel(featureFile, sheet_name="FeatureTable")
    source = pd.read_excel(
        sourceFile, sheet_name="used_cars_sample_10000"
    )
    if features["listing_id"].duplicated().any():
        raise ValueError("FeatureTable contains duplicate listing IDs.")
    if source["listing_id"].duplicated().any():
        raise ValueError("Source workbook contains duplicate listing IDs.")
    work = features[["listing_id"]].merge(
        source,
        on="listing_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    labels = np.load(kmeansLabelFile, allow_pickle=False).reshape(-1)
    if len(labels) != len(work):
        raise ValueError("K-Means labels do not match the source records.")
    work["cluster"] = labels
    for column in ["price", "horsepower", "highway_fuel_economy"]:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    profiles = work.groupby("cluster", sort=True).agg(
        median_price=("price", "median"),
        median_horsepower=("horsepower", "median"),
        median_highway_mpg=("highway_fuel_economy", "median"),
    )
    colors = ["#2878a8", "#d07426", "#54834f"]
    clusterNames = [f"Cluster {label}" for label in profiles.index]

    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    values = [
        ("median_price", "Median listing price ($)", "${:,.0f}", "Median price"),
        ("median_horsepower", "Median horsepower", "{:,.0f}", "Median horsepower"),
        ("median_highway_mpg", "Median highway fuel economy (mpg)", "{:,.0f}", "Median highway mpg"),
    ]
    for ax, (column, ylabel, labelFormat, title) in zip(axes, values):
        bars = ax.bar(
            clusterNames,
            profiles[column],
            color=colors[: len(profiles)],
        )
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.2)
        for bar, value in zip(bars, profiles[column]):
            ax.annotate(
                labelFormat.format(value),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    figure.suptitle(
        "K-Means k=3: post-hoc listing profiles",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.01,
        "Price and fuel economy describe clusters after fitting; price is not a clustering feature.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.92))
    figure.savefig(
        analysisDir / "reportKmeansProfiles.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def makeTsneFigure():
    features = pd.read_excel(
        featureFile,
        sheet_name="FeatureTable",
        usecols=["listing_id"],
    )
    vectors = np.load(kmeansFeatureFile, allow_pickle=False)
    labels = np.load(kmeansLabelFile, allow_pickle=False).reshape(-1)
    if features["listing_id"].duplicated().any():
        raise ValueError("FeatureTable contains duplicate listing IDs.")
    if vectors.shape != (len(features), 51):
        raise ValueError(
            f"Expected 51 model features for {len(features)} listings; "
            f"found {vectors.shape}."
        )
    if len(labels) != len(features):
        raise ValueError("K-Means labels do not match FeatureTable rows.")
    if len(np.unique(labels)) != 3:
        raise ValueError("The t-SNE figure expects three K-Means clusters.")
    if not np.isfinite(vectors).all():
        raise ValueError("K-Means feature vectors contain NaN or infinity.")

    coordinates = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        max_iter=1000,
        random_state=42,
        method="barnes_hut",
        verbose=1,
    ).fit_transform(vectors)
    pd.DataFrame({
        "listing_id": features["listing_id"],
        "tsne_1": coordinates[:, 0],
        "tsne_2": coordinates[:, 1],
        "kmeans_cluster": labels,
    }).to_csv(tsneCoordinatesFile, index=False)

    palette = ["#2878a8", "#d07426", "#54834f"]
    figure, axis = plt.subplots(figsize=(10, 7.5))
    for index, cluster in enumerate(sorted(np.unique(labels))):
        selected = labels == cluster
        axis.scatter(
            coordinates[selected, 0],
            coordinates[selected, 1],
            s=8,
            alpha=0.62,
            color=palette[index % len(palette)],
            label=f"Cluster {cluster} (n={int(selected.sum()):,})",
            linewidths=0,
            rasterized=True,
        )
    axis.set_title("t-SNE projection of the 51-feature vehicle data")
    axis.set_xlabel("t-SNE dimension 1")
    axis.set_ylabel("t-SNE dimension 2")
    axis.legend(title="K-Means k=3 labels", frameon=False, markerscale=2)
    axis.spines[["top", "right"]].set_visible(False)
    figure.text(
        0.5,
        0.015,
        "Perplexity=30, 1,000 iterations, random_state=42. t-SNE is for visualization; map distances are not a clustering score.",
        ha="center",
        fontsize=8.5,
    )
    figure.tight_layout(rect=(0, 0.045, 1, 1))
    figure.savefig(tsneFigure, dpi=180, bbox_inches="tight")
    plt.close(figure)

def makeHierarchicalCutFigure():
    cuts = pd.read_csv(wardCutFile).sort_values("number_of_clusters")
    metrics = [
        ("silhouette_sampled_euclidean", "Silhouette (higher is better)", 3, "max"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)", 7, "min"),
        ("calinski_harabasz", "Calinski-Harabasz (higher is better)", 3, "max"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, (column, ylabel, selectedK, _) in zip(axes, metrics):
        ax.plot(
            cuts["number_of_clusters"],
            cuts[column],
            color="#2878a8",
            linewidth=1.8,
        )
        selected = cuts[cuts["number_of_clusters"] == selectedK].iloc[0]
        ax.scatter(
            [selectedK],
            [selected[column]],
            color="#c54d3d",
            zorder=3,
            label=f"k={selectedK}",
        )
        ax.set_xlabel("Number of hierarchical clusters (k)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    figure.suptitle(
        "Hierarchical clustering cut metrics (Ward linkage), k=3 to 60",
        fontsize=15,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(
        analysisDir / "reportWardCutMetrics.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def makeFamilySearchFigure():
    summary = pd.read_excel(
        familyWorkbook, sheet_name="Scenario Summary"
    ).set_index("scenario")
    variation = pd.read_excel(
        familyWorkbook, sheet_name="Query Variation"
    ).set_index("scenario")
    relevance = pd.read_excel(
        familyWorkbook, sheet_name="Independent Summary"
    )
    profiles = summary.index.tolist()
    positions = np.arange(len(profiles))
    measures = [
        (
            "mean_candidate_pool_reduction_percent",
            "pool_reduction_p10",
            "pool_reduction_p90",
            "Eligible model pool reduction (%)",
            "Candidate pool",
        ),
        (
            "mean_same_cluster_distance_penalty_percent",
            "distance_penalty_p10",
            "distance_penalty_p90",
            "Mean feature-distance penalty (%)",
            "Distance penalty",
        ),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    for ax, (meanColumn, lowerColumn, upperColumn, ylabel, title) in zip(
        axes, measures
    ):
        means = summary.loc[profiles, meanColumn].to_numpy(dtype=float)
        lower = variation.loc[profiles, lowerColumn].to_numpy(dtype=float)
        upper = variation.loc[profiles, upperColumn].to_numpy(dtype=float)
        ax.errorbar(
            positions,
            means,
            yerr=np.vstack((means - lower, upper - means)),
            fmt="o",
            capsize=5,
            color="#2878a8",
            ecolor="#7892a6",
        )
        ax.set_xticks(positions, profiles, rotation=0, ha="center")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    methods = [
        ("Global nearest", "Global nearest-neighbor", "#2878a8"),
        (
            "Same-cluster nearest",
            "K-Means cluster-constrained",
            "#d07426",
        ),
        ("Random eligible", "Random eligible baseline", "#64748b"),
    ]
    barWidth = 0.24
    for methodIndex, (method, label, color) in enumerate(methods):
        methodRows = relevance[
            relevance["method"] == method
        ].set_index("scenario")
        offset = (methodIndex - 1) * barWidth
        axes[2].bar(
            positions + offset,
            methodRows.loc[profiles, "body_type_match_mean"].to_numpy(),
            barWidth,
            label=label,
            color=color,
        )
        axes[3].bar(
            positions + offset,
            methodRows.loc[profiles, "median_price_gap"].to_numpy(),
            barWidth,
            label=label,
            color=color,
        )
    axes[2].set_ylabel("Suggestions matching query body type (%)")
    axes[2].set_ylim(0, 100)
    axes[2].set_title("Body-type agreement")
    axes[3].set_ylabel("Median per-query absolute price gap ($)")
    axes[3].set_title("Price closeness")
    for ax in axes[2:]:
        ax.set_xticks(positions, profiles, rotation=0, ha="center")
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[2].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=3,
        frameon=False,
    )
    figure.suptitle(
        "Scenario-based content-based vehicle retrieval",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    figure.text(
        0.5,
        0.935,
        "Global vs. K-Means cluster-constrained nearest-neighbor ranking",
        ha="center",
        fontsize=10,
    )
    figure.text(
        0.5,
        0.04,
        "Nearest-neighbor methods use Euclidean distance over 51 features after filters; the cluster method restricts candidates to the query's K-Means group.",
        ha="center",
        fontsize=8.5,
    )
    figure.text(
        0.5,
        0.012,
        "Top: means and query-level 10th-90th percentile ranges. Bottom: body-type match and median per-query price gap.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 0.82))
    figure.savefig(
        analysisDir / "reportFamilySearch.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def main():
    makeKmeansProfileFigure()
    makeTsneFigure()
    makeHierarchicalCutFigure()
    makeFamilySearchFigure()
    print(f"Presentation figures and slide example table saved in {analysisDir}.")


if __name__ == "__main__":
    main()
