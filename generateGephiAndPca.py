
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA


# 1. File paths

baseDir = Path(__file__).resolve().parent

featureFile = baseDir / "FeatureMatrix.csv"
vehicleNamesFile = baseDir / "usedCarsSample10000.xlsx"

resultsDir = baseDir / "kmeansResults"

xFile = resultsDir / "kmeansPreprocessedFeatures.npy"
labelFile = resultsDir / "kmeansK3Labels.npy"

outputDir = baseDir / "gephiPcaOutputs"
outputDir.mkdir(parents=True, exist_ok=True)


# 2. Load the data

# Load the feature table and preserve its row order.
features = pd.read_csv(featureFile)

if "listing_id" not in features.columns:
    raise ValueError("FeatureTable must contain listing_id.")

vehicleIds = features["listing_id"].astype(str).to_numpy()

# Load the existing processed feature matrix and K-Means labels.
X = np.load(xFile)
labels = np.load(labelFile).reshape(-1)

if len(vehicleIds) != len(X) or len(X) != len(labels):
    raise ValueError(
        "Vehicle IDs, features, and K-Means labels "
        "must have the same number of rows."
    )

if len(set(vehicleIds)) != len(vehicleIds):
    raise ValueError("Duplicate listing IDs found in FeatureTable.")

if not np.isfinite(X).all():
    raise ValueError("Feature matrix contains missing or infinite values.")

print(f"Vehicles: {len(vehicleIds):,}")
print(f"Features: {X.shape[1]}")
print(f"K-Means clusters: {len(np.unique(labels))}")


# 3. Load vehicle names and create labels

vehicleNames = pd.read_excel(
    vehicleNamesFile,
    sheet_name="used_cars_sample_10000",
)

requiredColumns = [
    "listing_id",
    "year",
    "make_name",
    "model_name",
    "body_type"
]

missingColumns = [
    col for col in requiredColumns
    if col not in vehicleNames.columns
]

if missingColumns:
    raise ValueError(
        f"Missing columns in the source workbook: {missingColumns}"
    )

vehicleNames["listing_id"] = (
    vehicleNames["listing_id"].astype(str)
)

if vehicleNames["listing_id"].duplicated().any():
    raise ValueError("Duplicate listing IDs in the source workbook.")

# Match metadata to the feature matrix by listing_id,
# not by row position.
metadata = pd.DataFrame({"listing_id": vehicleIds}).merge(
    vehicleNames,
    on="listing_id",
    how="left",
    validate="one_to_one",
    sort=False
)

if metadata["make_name"].isna().any():
    missing = metadata["make_name"].isna().sum()
    print(f"Warning: {missing} vehicles have no matching make name.")


def cleanText(series):
    """Convert text fields to strings and handle missing values."""
    return series.fillna("Unknown").astype(str).str.strip()


yearText = metadata["year"].apply(
    lambda value: (
        str(int(value))
        if pd.notna(value) and str(value).replace(".", "", 1).isdigit()
        else "Unknown"
    )
)

make = cleanText(metadata["make_name"])
model = cleanText(metadata["model_name"])

vehicleLabels = (
    yearText + " " + make + " " + model
).str.strip()

# Export one node per vehicle.
nodes = pd.DataFrame({
    "Id": vehicleIds,
    "Label": vehicleLabels,
    "Cluster": labels.astype(str),
    "Year": metadata["year"],
    "Make": metadata["make_name"],
    "Model": metadata["model_name"],
    "Body Type": metadata["body_type"]
})

nodes.to_csv(
    outputDir / "kmeansK3Nodes.csv",
    index=False
)

print("Created Gephi node file with vehicle names.")


# 4. Create a 20-nearest-neighbor graph

# Each vehicle selects its 20 nearest neighbors.
# The resulting graph is made undirected.
k = 20

nearestNeighbors = NearestNeighbors(
    n_neighbors=k + 1,
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1
)

nearestNeighbors.fit(X)

distances, indices = nearestNeighbors.kneighbors(X)

# Store each undirected edge only once.
edgeWeights = {}

for i in range(len(vehicleIds)):
    for distance, neighborIndex in zip(distances[i], indices[i]):

        j = int(neighborIndex)

        # Exclude the vehicle itself.
        if i == j:
            continue

        sourceIndex, targetIndex = sorted((i, j))
        edgeKey = (sourceIndex, targetIndex)

        # Keep the smallest distance if the edge occurs twice.
        if (
            edgeKey not in edgeWeights
            or distance < edgeWeights[edgeKey]
        ):
            edgeWeights[edgeKey] = float(distance)

edges = pd.DataFrame([
    {
        "Source": vehicleIds[source],
        "Target": vehicleIds[target],
        "Weight": weight,
        "Type": "Undirected"
    }
    for (source, target), weight in edgeWeights.items()
])

edges.to_csv(
    outputDir / "vehicleKnnEdges.csv",
    index=False
)

print(f"Created Gephi edge file: {len(edges):,} edges.")


# 5. Create the PCA scatter plot

# Project the processed features into two dimensions.
pca = PCA(n_components=2, random_state=42)
coordinates = pca.fit_transform(X)

variance = pca.explained_variance_ratio_
totalVariance = variance.sum()

plotData = pd.DataFrame({
    "listing_id": vehicleIds,
    "PC1": coordinates[:, 0],
    "PC2": coordinates[:, 1],
    "Cluster": labels.astype(str)
})

fig, ax = plt.subplots(figsize=(10, 7))

for cluster in sorted(plotData["Cluster"].unique()):
    group = plotData[plotData["Cluster"] == cluster]

    ax.scatter(
        group["PC1"],
        group["PC2"],
        label=f"Cluster {cluster}",
        s=10,
        alpha=0.55
    )

ax.set_title("K-Means Clusters (k=3): PCA Projection")
ax.set_xlabel(f"Principal Component 1 ({variance[0] * 100:.1f}%)")
ax.set_ylabel(f"Principal Component 2 ({variance[1] * 100:.1f}%)")
ax.legend(title="K-Means cluster")
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    outputDir / "kmeansK3PcaScatter.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Save PCA coordinates for additional analysis.
plotData.to_csv(
    outputDir / "kmeansK3PcaCoordinates.csv",
    index=False
)

with open(outputDir / "pcaVariance.txt", "w") as file:
    file.write(f"PC1 variance explained: {variance[0]:.4f}\n")
    file.write(f"PC2 variance explained: {variance[1]:.4f}\n")
    file.write(f"Combined variance explained: {totalVariance:.4f}\n")

print("Created PCA scatter plot.")
print(f"PC1 variance explained: {variance[0] * 100:.2f}%")
print(f"PC2 variance explained: {variance[1] * 100:.2f}%")
print(f"Combined variance explained: {totalVariance * 100:.2f}%")

print("\nAll files saved to:")
print(outputDir.resolve())
