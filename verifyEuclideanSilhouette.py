from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances as pairwiseDistances
from sklearn.metrics import silhouette_score as silhouetteScore


# Read the same sheet used by calculateDistances.py
df = pd.read_excel("FeatureMatrix.xlsx", sheet_name="FeatureTable")

# Remove the ID column; it is not a feature
if "listing_id" in df.columns:
    df = df.drop(columns=["listing_id"])

# Reproduce the preprocessing in calculateDistances.py
for col in ["year", "maximum_seating"]:
    df[col] = (df[col] - df[col].mean()) / df[col].std(ddof=1)

X = df.to_numpy(dtype=float)

# Load the saved Euclidean distance matrix
matrixDir = Path(__file__).resolve().parent / "results"
D = np.load(matrixDir / "euclideanDistances.npy")

# Use the same reproducible sample
rng = np.random.RandomState(42)
sampleIdx = rng.choice(len(X), size=2000, replace=False)

xSample = X[sampleIdx]
dSaved = D[np.ix_(sampleIdx, sampleIdx)]

# Recalculate distances from the processed features
dRecalculated = pairwiseDistances(
    xSample,
    metric="euclidean"
)

print("Processed feature shape:", X.shape)
print(
    "Distances match:",
    np.allclose(dSaved, dRecalculated, atol=1e-4)
)
print(
    "Maximum absolute difference:",
    np.max(np.abs(dSaved - dRecalculated))
)

labels = np.load("euclideanLeidenK20Labels.npy")
labelsSample = labels[sampleIdx]

# Evaluate using the saved distances
silhouetteSaved = silhouetteScore(
    dSaved,
    labelsSample,
    metric="precomputed"
)

# Evaluate using the correctly processed features
silhouetteFeatures = silhouetteScore(
    xSample,
    labelsSample,
    metric="euclidean"
)

print("Saved distance matrix silhouette:", silhouetteSaved)
print("Processed feature matrix silhouette:", silhouetteFeatures)