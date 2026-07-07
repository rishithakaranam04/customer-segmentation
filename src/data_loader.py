"""
data_loader.py
----------------
Handles loading and basic cleaning of the Online Retail II dataset.
"""

import pandas as pd
from pathlib import Path


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw Online Retail II dataset from CSV or Excel.

    Parameters
    ----------
    filepath : str
        Path to the raw data file (.csv or .xlsx).

    Returns
    -------
    pd.DataFrame
        Raw dataframe as loaded from disk.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {filepath}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="ISO-8859-1")
    elif path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic cleaning on the raw Online Retail II dataset:
    - Standardize column names
    - Drop rows with missing CustomerID
    - Remove cancelled orders (Invoice starting with 'C')
    - Remove non-positive Quantity/Price rows
    - Create a TotalPrice column

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df = df.copy()

    # Standardize column names (dataset sometimes has slightly different casing)
    df.columns = [c.strip() for c in df.columns]
    rename_map = {
        "Customer ID": "CustomerID",
        "Price": "UnitPrice",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    required_cols = [
        "Invoice", "StockCode", "Description", "Quantity",
        "InvoiceDate", "UnitPrice", "CustomerID", "Country"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns in dataset: {missing}")

    # Drop rows without a CustomerID (can't segment anonymous transactions)
    df = df.dropna(subset=["CustomerID"])

    # Remove cancelled invoices (Invoice codes starting with 'C')
    df["Invoice"] = df["Invoice"].astype(str)
    df = df[~df["Invoice"].str.startswith("C")]

    # Remove invalid quantity/price rows
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    # Ensure correct dtypes
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype(int)

    # Feature: total price per line item
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    df = df.reset_index(drop=True)
    return df


if __name__ == "__main__":
    # Quick manual test when running this file directly
    raw_path = "data/raw/online_retail_II.csv"
    df_raw = load_raw_data(raw_path)
    print("Raw shape:", df_raw.shape)

    df_clean = clean_data(df_raw)
    print("Cleaned shape:", df_clean.shape)
    print(df_clean.head())

    df_clean.to_csv("data/processed/cleaned_transactions.csv", index=False)
    print("Saved cleaned data to data/processed/cleaned_transactions.csv")
