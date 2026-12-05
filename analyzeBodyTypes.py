
import pandas as pd

# 1. Load and validate the vehicle metadata

inputFile = "vehicleCommunityMetadata.csv"

df = pd.read_csv(inputFile)

methods = ["euclidean", "manhattan", "cosine"]

requiredColumns = ["listing_id", "body_type"] + [
    f"{method}_community" for method in methods
]

missingColumns = [
    col for col in requiredColumns if col not in df.columns
]

if missingColumns:
    raise ValueError(f"Missing required columns: {missingColumns}")

if df["listing_id"].duplicated().any():
    raise ValueError("Duplicate listing IDs found.")

if df["body_type"].isna().any():
    df["body_type"] = df["body_type"].fillna("Unknown")

df["body_type"] = (
    df["body_type"]
    .astype(str)
    .str.strip()
    .replace("", "Unknown")
)

print(f"Loaded {len(df):,} vehicle records.")


# 2. Analyze each clustering method

for method in methods:

    communityCol = f"{method}_community"

    print("\n" + "=" * 75)
    print(f"{method.upper()} CLUSTERING")
    print("=" * 75)

    # Check community labels
    if df[communityCol].isna().any():
        raise ValueError(f"Missing {method} community labels.")

    numberOfCommunities = df[communityCol].nunique()

    # Count vehicles in each community
    communitySizes = df.groupby(communityCol).size()

    # Count each body type within each community
    bodyTypeCounts = pd.crosstab(
        df[communityCol],
        df["body_type"]
    )

    # Verify each community's body-type counts match its actual size.
    bodyTypeTotals = bodyTypeCounts.sum(axis=1)
    check = pd.DataFrame({
        "actual_vehicle_count": communitySizes,
        "body_type_count": bodyTypeTotals,
    })
    check["matches"] = (
        check["actual_vehicle_count"] == check["body_type_count"]
    )
    print("\nCommunity count consistency check:")
    print(check[~check["matches"]].to_string())
    if not check["matches"].all():
        raise ValueError(
            f"{method}: body-type counts do not match community sizes."
        )

    # Verify counts account for every vehicle
    if communitySizes.sum() != len(df):
        raise ValueError(
            f"{method}: community sizes do not sum to dataset size."
        )

    if bodyTypeCounts.to_numpy().sum() != len(df):
        raise ValueError(
            f"{method}: body-type counts do not sum to dataset size."
        )

    # Calculate body-type percentages within each community
    bodyTypePercentages = (
        bodyTypeCounts
        .div(bodyTypeCounts.sum(axis=1), axis=0)
        * 100
    )

    # Build a summary for each community
    summary = pd.DataFrame({
        "vehicle_count": bodyTypeCounts.sum(axis=1),
        "distinct_body_types": (bodyTypeCounts > 0).sum(axis=1),
        "dominant_body_type": bodyTypeCounts.idxmax(axis=1),
        "dominant_type_percent": (
            bodyTypeCounts.max(axis=1)
            / bodyTypeCounts.sum(axis=1)
            * 100
        )
    })

    summary["dominant_type_percent"] = (
        summary["dominant_type_percent"].round(1)
    )

    # Display validation information
    print(f"Total vehicles: {len(df):,}")
    print(f"Number of communities: {numberOfCommunities}")
    print(f"Sum of community sizes: {communitySizes.sum():,}")
    print(f"Largest community: {communitySizes.max():,}")
    print(f"Smallest community: {communitySizes.min():,}")

    # Show the 10 largest communities containing at least 5 body types
    mixedCommunities = summary[
        summary["distinct_body_types"] >= 5
    ].sort_values(
        "vehicle_count",
        ascending=False
    ).head(10)

    print("\nLargest communities with at least 5 body types:")

    if mixedCommunities.empty:
        print("No communities met this criterion.")
    else:
        print(mixedCommunities.to_string())

    # Save results for later analysis
    bodyTypeCounts.to_csv(
        f"{method}BodyTypeCounts.csv"
    )

    bodyTypePercentages.round(2).to_csv(
        f"{method}BodyTypePercentages.csv"
    )

    summary.to_csv(
        f"{method}BodyTypeSummary.csv"
    )

    # Print the five largest communities for a quick cross-check
    print("\nFive largest communities:")
    print(communitySizes.sort_values(ascending=False).head(5).to_string())


# 3. Finish

print("\n" + "=" * 75)
print("ANALYSIS COMPLETE")
print("All community counts and body-type totals were validated.")
print("Nine CSV reports were saved.")
print("=" * 75)
