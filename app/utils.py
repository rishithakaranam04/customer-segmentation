"""
utils.py
--------
Helper functions for the Streamlit app:
- Load saved model artifacts
- Run the full pipeline on user-uploaded data
- Generate business insight text per segment
"""

import json
import joblib
import pandas as pd
import sys
import os

# Allow importing from src/ when app is run from project root
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import clean_data
from feature_engineering import compute_rfm, remove_outliers_iqr

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_artifacts():
    """
    Load the trained KMeans model, scaler, and cluster label mapping.

    Returns
    -------
    tuple(KMeans, StandardScaler, dict, list)
        model, scaler, cluster_labels (id -> name), feature_cols
    """
    model = joblib.load(os.path.join(MODELS_DIR, "kmeans_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))

    with open(os.path.join(MODELS_DIR, "cluster_labels.json")) as f:
        cluster_labels = {int(k): v for k, v in json.load(f).items()}

    with open(os.path.join(MODELS_DIR, "feature_columns.json")) as f:
        feature_cols = json.load(f)

    return model, scaler, cluster_labels, feature_cols


def process_uploaded_file(raw_df: pd.DataFrame, model, scaler, cluster_labels, feature_cols):
    """
    Run the full pipeline on a user-uploaded raw transactions file:
    clean -> RFM -> outlier removal -> scale -> predict cluster -> label.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw transaction data uploaded by the user (same schema as training data).
    model, scaler, cluster_labels, feature_cols
        Artifacts returned by load_artifacts().

    Returns
    -------
    pd.DataFrame
        RFM table with predicted Cluster and Segment columns.
    """
    df_clean = clean_data(raw_df)
    rfm = compute_rfm(df_clean)
    rfm = remove_outliers_iqr(rfm, feature_cols)

    scaled = scaler.transform(rfm[feature_cols])
    rfm["Cluster"] = model.predict(scaled)
    rfm["Segment"] = rfm["Cluster"].map(cluster_labels)

    return rfm


SEGMENT_INSIGHTS = {
    "Champions": (
        "Your most valuable customers — recent, frequent, and high spending. "
        "Reward them with loyalty perks, early access, and referral incentives to retain them."
    ),
    "Loyal Customers": (
        "Consistent repeat buyers with solid spending. "
        "Upsell and cross-sell opportunities work well here — consider a loyalty program."
    ),
    "At Risk": (
        "Haven't purchased recently despite past activity. "
        "Target with win-back campaigns, personalized discounts, or re-engagement emails."
    ),
    "Lost / Low-Value": (
        "Low engagement and low spend. "
        "Low priority for heavy investment — consider low-cost automated re-engagement or deprioritize."
    ),
}


def get_segment_insight(segment_name: str) -> str:
    """Return a short business insight string for a given segment name."""
    return SEGMENT_INSIGHTS.get(segment_name, "No insight available for this segment.")
