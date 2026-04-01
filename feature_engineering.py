"""
Step 2: Feature Engineering
----------------------------
Tumchya notebook madhun exact code gheun clean keloy.
Input  : data/clean_data.parquet
Output : data/rfm_features.parquet
"""

import pandas as pd


CHURN_THRESHOLD_DAYS = 90   # tumchi notebook: 90 days


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """TotalSales aani Month columns add karo — tumchi exact logic."""
    print("⚙️  Basic features banvtoy (TotalSales, Month)...")

    df = df.copy()
    df['TotalSales'] = df['Quantity'] * df['UnitPrice']
    df['Month']      = df['InvoiceDate'].dt.month

    return df


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tumchi exact RFM logic notebook cell 60 madhun.
    current_date = max InvoiceDate + 1 day
    """
    print("📊 RFM table banvtoy...")

    current_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

    rfm = df.groupby('CustomerID').agg(
        Recency   =('InvoiceDate', lambda x: (current_date - x.max()).days),
        Frequency =('InvoiceNo',   'count'),
        Monetary  =('TotalSales',  'sum'),
    ).reset_index()

    print(f"   Total customers: {len(rfm)}")
    return rfm


def add_rfm_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Tumchi exact segment logic notebook cell 62 madhun.
    Recency: high days = bad (4→1), Frequency/Monetary: high = good (1→4)
    """
    print("🏷️  RFM segments add kartoy...")

    rfm['R_Segment'] = pd.qcut(rfm['Recency'],   4, labels=[4, 3, 2, 1])
    rfm['F_Segment'] = pd.qcut(rfm['Frequency'], 4, labels=[1, 2, 3, 4])
    rfm['M_Segment'] = pd.qcut(rfm['Monetary'],  4, labels=[1, 2, 3, 4])
    rfm['RFM_Score'] = rfm[['R_Segment', 'F_Segment', 'M_Segment']].sum(axis=1)

    return rfm


def add_churn_label(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Tumchi exact churn logic notebook cell 70–71 madhun.
    Recency > 90 days → Churned = 1
    """
    print(f"🎯 Churn label add kartoy (threshold = {CHURN_THRESHOLD_DAYS} days)...")

    rfm['Churned'] = (rfm['Recency'] > CHURN_THRESHOLD_DAYS).astype(int)

    churned = rfm['Churned'].sum()
    total   = len(rfm)
    print(f"   Churned : {churned} ({churned/total*100:.1f}%)")
    print(f"   Active  : {total - churned} ({(total-churned)/total*100:.1f}%)")

    return rfm


def run(clean_filepath:  str = "data/clean_data.parquet",
        output_filepath: str = "data/rfm_features.parquet"):

    df  = pd.read_parquet(clean_filepath)
    df  = add_basic_features(df)
    rfm = build_rfm(df)
    rfm = add_rfm_segments(rfm)
    rfm = add_churn_label(rfm)

    rfm.to_parquet(output_filepath, index=False)
    print(f"\n✅ RFM features saved → {output_filepath}")

    # df also return karo — EDA la lazto
    return df, rfm


if __name__ == "__main__":
    run()
