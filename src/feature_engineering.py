"""
feature_engineering.py
------------------------
Transforms cleaned transaction-level data into customer-level RFM features:
- Recency: days since last purchase
- Frequency: number of distinct purchases (invoices)
- Monetary: total money spent

This is the standard technique for customer segmentation on transactional data.
"""

import pandas as pd


def compute_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp = None) -> pd.DataFrame:
    """
    Compute RFM (Recency, Frequency, Monetary) features per customer.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction-level dataframe. Must contain:
        CustomerID, InvoiceDate, Invoice, TotalPrice.
    snapshot_date : pd.Timestamp, optional
        The reference "today" date used to compute Recency.
        Defaults to (max InvoiceDate in data + 1 day).

    Returns
    -------
    pd.DataFrame
        One row per CustomerID with columns: CustomerID, Recency, Frequency, Monetary.
    """
    df = df.copy()

    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("TotalPrice", "sum"),
    ).reset_index()

    # Guard against negative/zero monetary values slipping through
    rfm = rfm[rfm["Monetary"] > 0].reset_index(drop=True)

    return rfm


def remove_outliers_iqr(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Remove outliers from specified columns using the IQR method.
    Helps KMeans (which is sensitive to outliers) produce more meaningful clusters.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe (typically the RFM table).
    columns : list
        List of column names to apply outlier removal on.

    Returns
    -------
    pd.DataFrame
        Dataframe with outlier rows removed.
    """
    df = df.copy()
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df.reset_index(drop=True)


if __name__ == "__main__":
    # Quick manual test
    df_clean = pd.read_csv("data/processed/cleaned_transactions.csv", parse_dates=["InvoiceDate"])
    rfm = compute_rfm(df_clean)
    print("RFM shape before outlier removal:", rfm.shape)
    print(rfm.describe())

    rfm_no_outliers = remove_outliers_iqr(rfm, ["Recency", "Frequency", "Monetary"])
    print("\nRFM shape after outlier removal:", rfm_no_outliers.shape)

    rfm_no_outliers.to_csv("data/processed/rfm_features.csv", index=False)
    print("Saved RFM features to data/processed/rfm_features.csv")
