
import os
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as adjustedRandScore

# 1. File locations

labelDir = "leidenK20Rebuilt"
outputDir = "leidenAgreementResults"

os.makedirs(outputDir, exist_ok=True)

labelFiles = {
    "Euclidean": os.path.join(
        labelDir, "euclideanLeidenK20RebuiltLabels.npy"
    ),
    "Manhattan": os.path.join(
        labelDir, "manhattanLeidenK20RebuiltLabels.npy"
    ),
    "Cosine": os.path.join(
        labelDir, "cosineLeidenK20RebuiltLabels.npy"
    ),
}

# 2. Load community assignments

labels = {}

for method, filename in labelFiles.items():
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Could not find {filename}. "
            "Check the file path and filename."
        )

    labels[method] = np.load(filename)

    if labels[method].ndim != 1:
        raise ValueError(
            f"{method} labels should be a one-dimensional array."
        )

    if not np.issubdtype(labels[method].dtype, np.integer):
        raise ValueError(
            f"{method} labels must contain integer community IDs."
        )

    print(
        f"{method}: {len(labels[method]):,} vehicles, "
        f"{len(np.unique(labels[method]))} communities"
    )

# Confirm every method labels the same vehicles in the same order.
lengths = {len(arr) for arr in labels.values()}

if len(lengths) != 1:
    raise ValueError(
        "The label files have different lengths. "
        "Confirm that they correspond to the same vehicles "
        "in the same order."
    )

# 3. Calculate pairwise Adjusted Rand Index (ARI)

methods = list(labels.keys())

ariMatrix = pd.DataFrame(
    index=methods,
    columns=methods,
    dtype=float
)

for methodA in methods:
    for methodB in methods:
        ari = adjustedRandScore(
            labels[methodA],
            labels[methodB]
        )

        ariMatrix.loc[methodA, methodB] = ari

print("\n" + "=" * 55)
print("ADJUSTED RAND INDEX (ARI) COMPARISON")
print("=" * 55)
print(ariMatrix.round(4).to_string())

# 4. Save results

outputFile = os.path.join(
    outputDir, "leidenAriComparison.csv"
)

ariMatrix.to_csv(outputFile)

print(f"\nResults saved to: {outputFile}")
print("\nComparison complete!")
