import os
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score as silhouetteScore,
    davies_bouldin_score as daviesBouldinScore,
    calinski_harabasz_score as calinskiHarabaszScore
)

# 1. Load and preprocess the feature matrix

df = pd.read_csv("FeatureMatrix.csv")

if "listing_id" in df.columns:
    df = df.drop(columns=["listing_id"])

xDf = df.apply(pd.to_numeric, errors="raise").copy()

# Standardize these two features using sample standard deviation.
columnsToScale = ["year", "maximum_seating"]

for col in columnsToScale:
    if col not in xDf.columns:
        raise ValueError(f"Missing required column: {col}")

    xDf[col] = (
        xDf[col] - xDf[col].mean()
    ) / xDf[col].std(ddof=1)

# Leave the five already-scaled features unchanged.
alreadyScaled = [
    "mileage_scaled",
    "engine_displacement_scaled",
    "horsepower_scaled",
    "city_fuel_economy_scaled",
    "highway_fuel_economy_scaled"
]

missingScaled = [
    col for col in alreadyScaled if col not in xDf.columns
]

if missingScaled:
    raise ValueError(
        f"Missing expected pre-scaled columns: {missingScaled}"
    )

X = xDf.to_numpy(dtype=float)

if X.shape != (10000, 51):
    raise ValueError(
        f"Expected 10,000 vehicles and 51 features; got {X.shape}"
    )

if not np.isfinite(X).all():
    raise ValueError("Feature matrix contains NaN or infinite values.")

print("Processed feature matrix shape:", X.shape)

# 2. Use the same sample for all silhouette scores

rng = np.random.RandomState(42)
sampleIdx = rng.choice(len(X), size=2000, replace=False)

xSample = X[sampleIdx]

print("Silhouette evaluation sample size:", len(sampleIdx))
print("Silhouette distance metric: Euclidean")

# 3. Shared evaluation function

results = []

def evaluate(name, labels, method, parameter):
    labels = np.asarray(labels).ravel()

    if len(labels) != len(X):
        raise ValueError(
            f"{name}: {len(labels)} labels for {len(X)} vehicles."
        )

    uniqueLabels = np.unique(labels)

    if len(uniqueLabels) < 2:
        raise ValueError(f"{name}: fewer than two clusters.")

    # All methods use the same feature space and sample.
    silhouette = silhouetteScore(
        xSample,
        labels[sampleIdx],
        metric="euclidean"
    )

    # These metrics use all 10,000 vehicles.
    db = daviesBouldinScore(X, labels)
    ch = calinskiHarabaszScore(X, labels)

    clusterSizes = pd.Series(labels).value_counts()

    result = {
        "Method": method,
        "Configuration": parameter,
        "Number of clusters": len(uniqueLabels),
        "Silhouette": silhouette,
        "Davies-Bouldin": db,
        "Calinski-Harabasz": ch,
        "Smallest cluster": int(clusterSizes.min()),
        "Largest cluster": int(clusterSizes.max())
    }

    results.append(result)

    print(f"\n{name}")
    print("Number of clusters:", len(uniqueLabels))
    print(f"Silhouette:        {silhouette:.4f}")
    print(f"Davies-Bouldin:    {db:.4f}")
    print(f"Calinski-Harabasz: {ch:.2f}")
    print(f"Smallest cluster:  {clusterSizes.min()}")
    print(f"Largest cluster:   {clusterSizes.max()}")


# 4. Evaluate K-Means

kValues = [3, 5, 8, 10, 15, 20, 30, 40, 50, 60]

for k in kValues:
    print(f"\nRunning K-Means with k={k}...")

    model = KMeans(
        n_clusters=k,
        n_init=20,
        random_state=42
    )

    labels = model.fit_predict(X)

    evaluate(
        name=f"K-Means (k={k})",
        labels=labels,
        method="K-Means",
        parameter=f"k={k}"
    )


# 5. Evaluate saved Leiden partitions

leidenFiles = {
    "Leiden Euclidean k=20":
        "leidenK20Rebuilt/euclideanLeidenK20RebuiltLabels.npy",

    "Leiden Manhattan k=20":
        "leidenK20Rebuilt/manhattanLeidenK20RebuiltLabels.npy",

    "Leiden Cosine k=20":
        "leidenK20Rebuilt/cosineLeidenK20RebuiltLabels.npy"
}

for name, filename in leidenFiles.items():
    if not os.path.exists(filename):
        print(f"\nSkipping {name}: file not found: {filename}")
        continue

    labels = np.load(filename)

    evaluate(
        name=name,
        labels=labels,
        method="Leiden",
        parameter=name.replace("Leiden ", "")
    )


# 6. Save combined results

outputDir = "kmeansResults"
os.makedirs(outputDir, exist_ok=True)

resultsDf = pd.DataFrame(results)

outputFile = os.path.join(
    outputDir,
    "kmeansLeidenComparisonResults.csv"
)

resultsDf.to_csv(outputFile, index=False)

print("\n" + "=" * 60)
print("COMBINED COMPARISON RESULTS")
print("=" * 60)

print(resultsDf.to_string(index=False))
print(f"\nResults saved to: {outputFile}")
