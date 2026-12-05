
import pandas as pd
from sklearn.metrics import adjusted_rand_score as adjustedRandScore
from itertools import combinations

# Load the vehicle metadata and community assignments
df = pd.read_csv("vehicleCommunityMetadata.csv")

methods = ["euclidean", "manhattan", "cosine"]

print("Adjusted Rand Index (ARI)")
print("-" * 40)

# Compare each pair of clustering methods
for methodA, methodB in combinations(methods, 2):
    ari = adjustedRandScore(
        df[f"{methodA}_community"],
        df[f"{methodB}_community"]
    )

    print(f"{methodA.title()} vs. {methodB.title()}: {ari:.4f}")
