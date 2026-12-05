import os
import numpy as np
import pandas as pd

# 1. Load the original vehicle data

dataFile = "usedCarsSample10000.xlsx"
featureFile = "FeatureMatrix.csv"

outputDir = "leidenCommunityProfiles"
os.makedirs(outputDir, exist_ok=True)

rawDf = pd.read_excel(
    dataFile,
    sheet_name="used_cars_sample_10000"
)

featureDf = pd.read_csv(featureFile)

# Verify listing IDs can be used to match the datasets.
if rawDf["listing_id"].duplicated().any():
    raise ValueError("Duplicate listing IDs in the original data.")

if featureDf["listing_id"].duplicated().any():
    raise ValueError("Duplicate listing IDs in FeatureTable.")

if len(rawDf) != len(featureDf):
    raise ValueError("The original data and feature table have different row counts.")

# Align original vehicle information to FeatureTable row order.
rawDf = (
    rawDf.set_index("listing_id")
    .loc[featureDf["listing_id"]]
    .reset_index()
)

print("Original data shape:", rawDf.shape)
print("Feature matrix shape:", featureDf.shape)


# 2. Select features for interpreting communities

numericCols = [
    "year",
    "mileage",
    "engine_displacement",
    "horsepower",
    "city_fuel_economy",
    "highway_fuel_economy",
    "maximum_seating"
]

categoricalCols = [
    "wheel_system",
    "fuel_type",
    "transmission",
    "engine_cylinders"
]

# Check that the required columns exist.
requiredCols = numericCols + categoricalCols

missingCols = [
    col for col in requiredCols
    if col not in rawDf.columns
]

if missingCols:
    raise ValueError(f"Missing required columns: {missingCols}")


# Convert selected numerical columns to numeric values.
# For maximum_seating, extract the number from strings
# such as "2 seats" or "5 seats".
for col in numericCols:
    if col == "maximum_seating":
        rawDf[col] = pd.to_numeric(
            rawDf[col].astype(str).str.extract(r"(\d+\.?\d*)")[0],
            errors="coerce"
        )
    else:
        rawDf[col] = pd.to_numeric(
            rawDf[col],
            errors="coerce"
        )

print("\nNumerical column data types:")
print(rawDf[numericCols].dtypes)

print("\nMissing values in numerical columns:")
print(rawDf[numericCols].isna().sum())

# 3. Profile each rebuilt Leiden partition

leidenFiles = {
    "Euclidean": (
        "leidenK20Rebuilt/"
        "euclideanLeidenK20RebuiltLabels.npy"
    ),
    "Manhattan": (
        "leidenK20Rebuilt/"
        "manhattanLeidenK20RebuiltLabels.npy"
    ),
    "Cosine": (
        "leidenK20Rebuilt/"
        "cosineLeidenK20RebuiltLabels.npy"
    )
}

for method, filename in leidenFiles.items():

    print("\n" + "=" * 60)
    print(f"{method.upper()} LEIDEN COMMUNITY PROFILES")
    print("=" * 60)

    labels = np.load(filename)

    if len(labels) != len(rawDf):
        raise ValueError(
            f"{method}: found {len(labels)} labels, "
            f"but expected {len(rawDf)}."
        )

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{method}: community labels must be integers.")

    # Attach labels to the original vehicle data.
    # Labels correspond to FeatureTable row order.
    communityDf = rawDf.copy()
    communityDf["community"] = labels

    # 4. Community sizes

    communitySizes = (
        communityDf["community"]
        .value_counts()
        .sort_index()
        .rename_axis("community")
        .reset_index(name="vehicle_count")
    )

    communitySizes["percentage"] = (
        communitySizes["vehicle_count"]
        / len(communityDf) * 100
    ).round(2)

    print("\nNumber of communities:", len(communitySizes))
    print("\nLargest communities:")
    print(
        communitySizes
        .sort_values("vehicle_count", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    # 5. Numerical summaries

    numericSummary = (
        communityDf
        .groupby("community")[numericCols]
        .agg(["mean", "median"])
        .round(2)
    )

    # Flatten multi-level column names.
    numericSummary.columns = [
        f"{feature}_{statistic}"
        for feature, statistic in numericSummary.columns
    ]

    numericSummary = numericSummary.reset_index()

    print("\nNumerical profiles for the largest communities:")

    largestIds = (
        communitySizes
        .nlargest(5, "vehicle_count")["community"]
        .tolist()
    )

    print(
        numericSummary[
            numericSummary["community"].isin(largestIds)
        ].to_string(index=False)
    )

    # 6. Most common categorical characteristics

    categoricalRecords = []

    for community, group in communityDf.groupby("community"):

        for column in categoricalCols:

            # Exclude missing values when calculating proportions.
            values = group[column].dropna()

            if values.empty:
                continue

            proportions = values.value_counts(normalize=True)

            for category, proportion in proportions.head(3).items():
                categoricalRecords.append({
                    "community": community,
                    "feature": column,
                    "category": category,
                    "percentage": round(proportion * 100, 2)
                })

    categoricalSummary = pd.DataFrame(categoricalRecords)

    print("\nMost common characteristics in the largest communities:")

    print(
        categoricalSummary[
            categoricalSummary["community"].isin(largestIds)
        ].to_string(index=False, col_space=15)
    )

    # 7. Save results

    prefix = method.lower()

    communitySizes.to_csv(
        f"{outputDir}/{prefix}CommunitySizes.csv",
        index=False
    )

    numericSummary.to_csv(
        f"{outputDir}/{prefix}NumericProfiles.csv",
        index=False
    )

    categoricalSummary.to_csv(
        f"{outputDir}/{prefix}CategoricalProfiles.csv",
        index=False
    )

    print(f"\nSaved {method} community profiles.")


print("\nAll community profiles have been generated.")
print("Output folder:", outputDir)