"""
Step 1: Data Preprocessing
--------------------------
Tumchya notebook madhun exact code gheun clean keloy.
Input  : data/Online Retail.xlsx
Output : data/clean_data.parquet
"""

import pandas as pd


def load_data(filepath: str) -> pd.DataFrame:
    print("📦 Data load kartoy...")
    df = pd.read_excel(
        filepath,
        dtype={
            'InvoiceNo':   'string',
            'StockCode':   'string',
            'Description': 'string',
            'Country':     'string',
        }
    )
    print(f"   Shape: {df.shape}")
    return df


def fix_missing_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tumchi logic: each StockCode saathi most-frequent Description ghyaychi
    aani null values fill karaychi.
    """
    print("🔧 Missing descriptions fix kartoy...")

    most_freq = (
        df[["StockCode", "Description"]]
        .value_counts()
        .reset_index()
    )
    most_freq = most_freq.groupby("StockCode").head(1)
    most_freq.columns = ["StockCode", "freq_Description", "count"]

    df = df.merge(most_freq, on="StockCode", how="left")
    df['Description'] = df['Description'].mask(
        df['Description'].isnull(), df['freq_Description']
    )

    # Jo rows fill nahi holyat (rare StockCode) tya drop karo
    before = len(df)
    df.dropna(subset=['Description'], inplace=True)
    df.drop(columns=["freq_Description", "count"], inplace=True)
    print(f"   Dropped {before - len(df)} rows with unfillable descriptions")

    return df


def remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tumchi logic: negative / zero Quantity ani UnitPrice remove karo.
    (Cancellations 'C' prefix wale aani postage entries handle hota)
    """
    print("🧹 Invalid Quantity & UnitPrice rows remove kartoy...")

    before = len(df)
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    print(f"   Removed {before - len(df)} invalid rows")
    print(f"   Final shape: {df.shape}")

    return df


def run(raw_filepath: str = "data/Online Retail.xlsx",
        output_filepath: str = "data/clean_data.parquet"):

    df = load_data(raw_filepath)
    df = fix_missing_descriptions(df)
    df = remove_invalid_rows(df)

    # CustomerID null rahude — business confirmed (tumchya notebook madhun)
    print(f"\n   CustomerID nulls remaining: {df['CustomerID'].isnull().sum()} (ok — business confirmed)")

    # Parquet madhe save karo (CSV peksha fast + data types preserve hota)
    df.to_parquet(output_filepath, index=False)
    print(f"\n✅ Clean data saved → {output_filepath}")

    return df


if __name__ == "__main__":
    run()
