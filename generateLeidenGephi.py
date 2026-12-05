"""
Generate Gephi-ready CSV tables and GEXF files for Leiden k=20 communities.

Expected:
  FeatureMatrix.csv
  usedCarsSample10000.xlsx (optional)
  leidenK20Rebuilt/euclideanLeidenK20RebuiltLabels.npy
  leidenK20Rebuilt/manhattanLeidenK20RebuiltLabels.npy
  leidenK20Rebuilt/cosineLeidenK20RebuiltLabels.npy

Install: pip install pandas numpy scikit-learn openpyxl networkx

Run:
  python generateLeidenGephi.py --input FeatureMatrix.csv --output gephiLeidenK20
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.neighbors import NearestNeighbors

SCALED = [
    "mileage_scaled", "engine_displacement_scaled", "horsepower_scaled",
    "city_fuel_economy_scaled", "highway_fuel_economy_scaled"
]
METRICS = ("euclidean", "manhattan", "cosine")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("FeatureMatrix.csv"))
    parser.add_argument("--names", type=Path, default=Path("usedCarsSample10000.xlsx"))
    parser.add_argument("--labels-dir", type=Path, default=Path("leidenK20Rebuilt"))
    parser.add_argument("--output", type=Path, default=Path("gephiLeidenK20"))
    parser.add_argument("--k", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    if "listing_id" not in df or df["listing_id"].isna().any() or not df["listing_id"].is_unique:
        raise ValueError("FeatureTable must have unique, nonmissing listing_id values.")
    ids = df["listing_id"].astype(str).to_numpy()
    features = df.drop(columns=["listing_id"]).astype(np.float64).copy()

    # Match project preprocessing: the five named fields are already scaled;
    # standardize year and maximum_seating using sample standard deviation.
    for col in ("year", "maximum_seating"):
        if col not in features:
            raise ValueError(f"Missing expected feature: {col}")
        sd = features[col].std(ddof=1)
        if not np.isfinite(sd) or sd == 0:
            raise ValueError(f"Cannot standardize {col}")
        features[col] = (features[col] - features[col].mean()) / sd
    if not all(c in features for c in SCALED):
        raise ValueError("One or more expected pre-scaled columns are missing.")
    X = features.to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains missing or infinite values.")
    if not 1 <= args.k < len(df):
        raise ValueError("k must be between 1 and number of vehicles minus 1.")

    # Optional vehicle names matched by listing_id.
    names = pd.DataFrame({"listing_id": ids})
    if args.names.exists():
        ndf = pd.read_excel(
            args.names,
            sheet_name="used_cars_sample_10000",
        )
        if "listing_id" not in ndf:
            raise ValueError("The source workbook must contain listing_id.")
        ndf["listing_id"] = ndf["listing_id"].astype(str)
        names = names.merge(ndf, on="listing_id", how="left", validate="one_to_one")

    for metric in METRICS:
        labelPath = args.labels_dir / f"{metric}LeidenK20RebuiltLabels.npy"
        if not labelPath.exists():
            raise FileNotFoundError(
                f"Missing {labelPath}. Set --labels-dir to the folder containing "
                "the saved Leiden label files."
            )
        labels = np.load(labelPath, allow_pickle=False).reshape(-1)
        if len(labels) != len(df):
            raise ValueError(
                f"{labelPath.name} contains {len(labels)} labels but FeatureTable has "
                f"{len(df)} rows. Check that the row order matches."
            )

        # k+1 includes the point itself; self-links are removed below.
        nn = NearestNeighbors(n_neighbors=args.k + 1, metric=metric, algorithm="brute", n_jobs=-1)
        nn.fit(X)
        distances, indices = nn.kneighbors(X)

        # Undirected union kNN graph: an edge exists if either endpoint chose the other.
        edgeDist = {}
        for i in range(len(df)):
            for dist, j in zip(distances[i], indices[i]):
                j = int(j)
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                d = float(dist)
                if (a, b) not in edgeDist or d < edgeDist[(a, b)]:
                    edgeDist[(a, b)] = d

        nodes = names.copy()
        nodes["Id"] = ids
        def makeLabel(row):
            parts = []
            for c in ("year", "make_name", "model_name"):
                if c in nodes.columns and pd.notna(row.get(c)) and str(row.get(c)).strip():
                    parts.append(str(row[c]).strip())
            return " ".join(parts) or str(row["listing_id"])
        nodes["Label"] = nodes.apply(makeLabel, axis=1)
        nodes["Leiden_Community"] = labels.astype(str)
        nodes["Metric"] = metric
        nodeCols = ["Id", "Label", "Leiden_Community", "Metric"] + [
            c for c in ("year", "make_name", "model_name", "body_type") if c in nodes.columns
        ]
        nodes[nodeCols].to_csv(args.output / f"{metric}K20Nodes.csv", index=False)

        edges = pd.DataFrame([
            {"Source": ids[a], "Target": ids[b], "Weight": d, "Type": "Undirected"}
            for (a, b), d in sorted(edgeDist.items())
        ])
        edges.to_csv(args.output / f"{metric}K20Edges.csv", index=False)

        # GEXF can be opened directly in Gephi, with node attributes included.
        G = nx.Graph(metric=metric, k=args.k,
                     graph_note="Undirected union of k-nearest-neighbor links")
        for _, row in nodes[nodeCols].iterrows():
            attrs = {}
            # Store node metadata consistently as strings for GEXF.
            for c in nodeCols:
                if c in ("Id", "Label") or pd.isna(row[c]):
                    continue

                attrs[c] = str(row[c])
            G.add_node(str(row["Id"]), label=str(row["Label"]), **attrs)

        for (a, b), d in edgeDist.items():
            G.add_edge(ids[a], ids[b], weight=float(d), distance=float(d))
        nx.write_gexf(G, args.output / f"{metric}LeidenK20.gexf")
        print(f"{metric}: {len(nodes):,} nodes, {len(edges):,} edges, "
              f"{len(np.unique(labels))} communities")

    print(f"Done. Output folder: {args.output.resolve()}")
    print("Open a *LeidenK20.gexf file directly in Gephi; color nodes by LeidenCommunity.")


if __name__ == "__main__":
    main()
