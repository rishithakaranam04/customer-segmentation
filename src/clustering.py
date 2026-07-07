"""
clustering.py
--------------
Handles feature scaling and KMeans clustering for customer segmentation:
- Scale RFM features (StandardScaler)
- Determine optimal k using Elbow method + Silhouette score
- Train final KMeans model
- Attach cluster labels back to customer data
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def scale_features(df: pd.DataFrame, columns: list) -> tuple:
    """
    Scale given columns using StandardScaler.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe (RFM table).
    columns : list
        Columns to scale.

    Returns
    -------
    tuple(np.ndarray, StandardScaler)
        Scaled feature array and the fitted scaler (needed later for new data).
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[columns])
    return scaled, scaler


def find_optimal_k(scaled_data: np.ndarray, k_range: range = range(2, 11)) -> pd.DataFrame:
    """
    Compute inertia (elbow method) and silhouette score for a range of k values.

    Parameters
    ----------
    scaled_data : np.ndarray
        Scaled feature matrix.
    k_range : range
        Range of cluster counts to evaluate.

    Returns
    -------
    pd.DataFrame
        Table with columns: k, inertia, silhouette_score.
    """
    results = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = kmeans.fit_predict(scaled_data)
        inertia = kmeans.inertia_
        sil_score = silhouette_score(scaled_data, labels)
        results.append({"k": k, "inertia": inertia, "silhouette_score": sil_score})

    return pd.DataFrame(results)


def train_kmeans(scaled_data: np.ndarray, n_clusters: int) -> KMeans:
    """
    Train the final KMeans model with a chosen number of clusters.

    Parameters
    ----------
    scaled_data : np.ndarray
        Scaled feature matrix.
    n_clusters : int
        Final chosen number of clusters.

    Returns
    -------
    KMeans
        Fitted KMeans model.
    """
    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=42)
    kmeans.fit(scaled_data)
    return kmeans


if __name__ == "__main__":
    rfm = pd.read_csv("data/processed/rfm_features.csv")

    feature_cols = ["Recency", "Frequency", "Monetary"]
    scaled_data, scaler = scale_features(rfm, feature_cols)

    print("Evaluating k from 2 to 10...")
    eval_df = find_optimal_k(scaled_data, range(2, 11))
    print(eval_df)

    # NOTE: Pure silhouette score often picks k=2 on RFM data, which is
    # statistically "cleanest" but not business-useful (too coarse to act on).
    # We choose k=4 for interpretable, actionable segments (Champions, Loyal,
    # At-Risk, Lost) while still reporting the full evaluation table above
    # for transparency. Adjust FINAL_K below if your data suggests otherwise.
    FINAL_K = 4
    best_k = FINAL_K
    print(f"\nChosen k (business-justified): {best_k}")

    final_model = train_kmeans(scaled_data, best_k)
    rfm["Cluster"] = final_model.labels_

    print("\nCluster sizes:")
    print(rfm["Cluster"].value_counts())

    rfm.to_csv("data/processed/rfm_with_clusters.csv", index=False)
    print("\nSaved clustered data to data/processed/rfm_with_clusters.csv")
