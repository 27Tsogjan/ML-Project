
import pandas as pd

df = pd.read_csv("vehicleCommunityMetadata.csv")

for method in ["euclidean", "manhattan", "cosine"]:
    col = f"{method}_community"

    print(f"\n{method.upper()}")
    print("Total rows:", len(df))
    print("Unique communities:", df[col].nunique())
    print("Missing labels:", df[col].isna().sum())

    sizes = df[col].value_counts()

    print("Sum of community sizes:", sizes.sum())
    print("Largest community:", sizes.max())
    print("Smallest community:", sizes.min())
    print("\nLargest five communities:")
    print(sizes.head().to_string())
