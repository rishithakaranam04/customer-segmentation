"""
train.py
--------
End-to-end training pipeline:
1. Load raw data
2. Clean it
3. Compute RFM features
4. Remove outliers
5. Scale features
6. Train final KMeans model
7. Save model artifacts (scaler, kmeans model, cluster label mapping) to /models

Run this script whenever you want to retrain on new/updated raw data.
"""

import json
import joblib
import pandas as pd

from data_loader import load_raw_data, clean_data
from feature_engineering import compute_rfm, remove_outliers_iqr
from clustering import scale_features, train_kmeans

RAW_DATA_PATH = "data/raw/online_retail_II.csv"
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
FEATURE_COLS = ["Recency", "Frequency", "Monetary"]
FINAL_K = 4  # business-justified choice, see clustering.py for reasoning


def label_segments(rfm: pd.DataFrame) -> dict:
    """
    Assign human-readable business labels to numeric cluster IDs based on
    each cluster's average RFM profile. This makes the Streamlit app output
    meaningful instead of showing raw "Cluster 0/1/2/3".

    Logic:
    - Highest Monetary + lowest Recency  -> "Champions"
    - High Frequency, decent Monetary    -> "Loyal Customers"
    - High Recency (haven't bought in a while) -> "At Risk"
    - Low Frequency, low Monetary        -> "Lost / Low-Value"

    Returns
    -------
    dict
        Mapping of {cluster_id: label}
    """
    profile = rfm.groupby("Cluster")[FEATURE_COLS].mean()

    labels = {}
    # Rank clusters by Monetary (desc) and Recency (asc) to identify Champions
    champions_id = profile.sort_values(["Monetary", "Recency"], ascending=[False, True]).index[0]
    labels[champions_id] = "Champions"

    remaining = [c for c in profile.index if c != champions_id]
    remaining_profile = profile.loc[remaining]

    at_risk_id = remaining_profile.sort_values("Recency", ascending=False).index[0]
    labels[at_risk_id] = "At Risk"

    remaining = [c for c in remaining if c != at_risk_id]
    remaining_profile = profile.loc[remaining]

    loyal_id = remaining_profile.sort_values("Frequency", ascending=False).index[0]
    labels[loyal_id] = "Loyal Customers"

    remaining = [c for c in remaining if c != loyal_id]
    if remaining:
        labels[remaining[0]] = "Lost / Low-Value"

    return labels


def main():
    print("Loading raw data...")
    df_raw = load_raw_data(RAW_DATA_PATH)

    print("Cleaning data...")
    df_clean = clean_data(df_raw)
    df_clean.to_csv(f"{PROCESSED_DIR}/cleaned_transactions.csv", index=False)

    print("Computing RFM features...")
    rfm = compute_rfm(df_clean)
    rfm = remove_outliers_iqr(rfm, FEATURE_COLS)

    print("Scaling features...")
    scaled_data, scaler = scale_features(rfm, FEATURE_COLS)

    print(f"Training KMeans with k={FINAL_K}...")
    model = train_kmeans(scaled_data, FINAL_K)
    rfm["Cluster"] = model.labels_

    print("Labeling segments...")
    cluster_labels = label_segments(rfm)
    rfm["Segment"] = rfm["Cluster"].map(cluster_labels)

    print("\nSegment distribution:")
    print(rfm["Segment"].value_counts())

    # Save processed data
    rfm.to_csv(f"{PROCESSED_DIR}/rfm_with_clusters.csv", index=False)

    # Save model artifacts
    joblib.dump(model, f"{MODELS_DIR}/kmeans_model.pkl")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")

    with open(f"{MODELS_DIR}/cluster_labels.json", "w") as f:
        json.dump({str(k): v for k, v in cluster_labels.items()}, f, indent=2)

    with open(f"{MODELS_DIR}/feature_columns.json", "w") as f:
        json.dump(FEATURE_COLS, f, indent=2)

    print("\nSaved model artifacts to /models:")
    print("  - kmeans_model.pkl")
    print("  - scaler.pkl")
    print("  - cluster_labels.json")
    print("  - feature_columns.json")


if __name__ == "__main__":
    main()
