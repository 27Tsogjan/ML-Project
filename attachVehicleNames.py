from pathlib import Path

import numpy as np
import pandas as pd


featureFile = Path("FeatureMatrix.csv")
sourceFile = Path("usedCarsSample10000.xlsx")
outputFile = Path("vehicleCommunityMetadata.csv")
labelDir = Path("leidenK20Rebuilt")
METHODS = ("euclidean", "manhattan", "cosine")
requiredColumns = {
    "listing_id",
    "year",
    "make_name",
    "model_name",
    "body_type",
}


def main():
    features = pd.read_csv(featureFile, dtype={"listing_id": str})
    metadata = pd.read_excel(
        sourceFile,
        sheet_name="used_cars_sample_10000",
        dtype={"listing_id": str},
    )

    for frame, description in (
        (features, "FeatureMatrix"),
        (metadata, "vehicle_names"),
    ):
        if frame["listing_id"].isna().any():
            raise ValueError(f"{description} contains missing listing IDs.")
        if frame["listing_id"].duplicated().any():
            raise ValueError(f"{description} contains duplicate listing IDs.")

    missingColumns = requiredColumns - set(metadata.columns)
    if missingColumns:
        raise ValueError(f"Missing columns: {sorted(missingColumns)}")
    if set(features["listing_id"]) != set(metadata["listing_id"]):
        raise ValueError("The listing IDs in the two files do not match.")

    result = features[["listing_id"]].merge(
        metadata,
        on="listing_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    result = result[metadata.columns].copy()
    result["vehicle_label"] = (
        result["year"].astype("Int64").astype(str)
        + " "
        + result["make_name"].fillna("Unknown").astype(str)
        + " "
        + result["model_name"].fillna("Unknown").astype(str)
    )

    for method in METHODS:
        labels = np.load(
            labelDir / f"{method}LeidenK20RebuiltLabels.npy"
        )
        if len(labels) != len(features):
            raise ValueError(
                f"{method} labels have {len(labels)} rows, "
                f"but FeatureMatrix has {len(features)} rows."
            )
        result[f"{method}_community"] = labels

    result.to_csv(outputFile, index=False)
    print("Successfully saved vehicleCommunityMetadata.csv")
    print(f"Vehicles matched: {len(result)}")
    print("\nCommunity counts:")
    for method in METHODS:
        print(
            f"{method.title()}: "
            f"{result[f'{method}_community'].nunique()} communities"
        )
    print("Saved vehicleCommunityMetadata.csv")
    print(result.head())


if __name__ == "__main__":
    main()
