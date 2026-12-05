from pathlib import Path

import numpy as np
from sklearn.metrics import silhouette_score as silhouetteScore

# Step 1: Load the Euclidean distance matrix.

matrixDir = Path(__file__).resolve().parent / "results"
euclidean = np.load(matrixDir / "euclideanDistances.npy")

n = euclidean.shape[0]

print("Number of vehicles:", n)

# Step 2: Select a reproducible sample of 2,000 vehicles.

rng = np.random.default_rng(42)

sampleSize = 2000

sampleIndices = rng.choice(
    n,
    size=sampleSize,
    replace=False
)

# Select the corresponding rows AND columns
sampleDistances = euclidean[
    np.ix_(sampleIndices, sampleIndices)
]

print("Sample distance matrix shape:", sampleDistances.shape)

# Step 3: Define the saved Leiden label files.

labelFiles = {
    10: "euclideanLeidenK10Labels.npy",
    15: "euclideanLeidenK15Labels.npy",
    20: "euclideanLeidenK20Labels.npy"
}

# Step 4: Evaluate each Leiden configuration.

for K, filename in labelFiles.items():

    print(f"\n{'=' * 40}")
    print(f"Evaluating Leiden with K = {K}")
    print(f"{'=' * 40}")

    # Load the community labels
    labels = np.load(filename)

    # Make sure there is one label per vehicle
    if len(labels) != n:
        raise ValueError(
            f"Expected {n} labels, but found {len(labels)}."
        )

    # Keep the labels for the same 2,000 sampled vehicles
    sampleLabels = labels[sampleIndices]

    numberOfCommunities = len(np.unique(sampleLabels))

    print("Communities represented in sample:",
          numberOfCommunities)

    # Silhouette requires at least 2 distinct labels
    # and fewer labels than sampled observations.
    if not 2 <= numberOfCommunities < sampleSize:
        print("Cannot calculate silhouette for this sample.")
        continue

    # Calculate silhouette using the precomputed distances
    score = silhouetteScore(
        sampleDistances,
        sampleLabels,
        metric="precomputed"
    )

    print(f"Silhouette score: {score:.4f}")