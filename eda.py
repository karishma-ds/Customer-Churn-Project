"""
Step 3: Exploratory Data Analysis (EDA)
----------------------------------------
Tumchya notebook madhun exact plots gheun clean keloy.
Input  : data/clean_data.parquet, data/rfm_features.parquet
Output : plots/ folder madhe sagle charts save hota
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def _save(filename: str):
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved → {path}")


# ── Plot 1 ─────────────────────────────────────────────────────────
def plot_monthly_sales(df):
    print("📈 Monthly sales trend plot kartoy...")

    # Ensure datetime
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Create Month column (IMPORTANT 🔥)
    df['Month'] = df['InvoiceDate'].dt.to_period('M').astype(str)

    # TotalSales already create karto
    df['TotalSales'] = df['Quantity'] * df['UnitPrice']

    # Grouping
    monthly_sales = df.groupby('Month')['TotalSales'].sum()

    # Plot
    monthly_sales.plot(kind='line', marker='o', title='Monthly Total Sales Trend')
    plt.xlabel('Month')
    plt.ylabel('Total Sales')
    plt.grid(True)

    _save("01_monthly_sales_trend.png")


# ── Plot 2 ─────────────────────────────────────────────────────────
def plot_top5_countries(df: pd.DataFrame):
    """Notebook cell 48 & 50: Top 5 Countries — absolute + percentage."""
    print("🌍 Top 5 countries plot kartoy...")

    country_wise = df.groupby('Country')['TotalSales'].sum()
    top5         = country_wise.sort_values(ascending=False).head(5)

    # Absolute
    plt.figure(figsize=(10, 6))
    plt.barh(top5.index, top5.values)
    plt.xlabel('Total Sales')
    plt.ylabel('Country')
    plt.title('Top 5 Countries by Total Sales')
    plt.grid(axis='x')
    _save("02a_top5_countries_absolute.png")

    # Percentage (tumchi exact logic)
    total      = country_wise.sum()
    percentages = (top5 / total) * 100

    plt.figure(figsize=(10, 6))
    bars = plt.barh(top5.index, percentages)
    plt.xlabel('Percentage Contribution to Total Sales')
    plt.ylabel('Country')
    plt.title('Top 5 Countries by % Contribution')
    plt.grid(axis='x')
    for bar, pct in zip(bars, percentages):
        plt.text(bar.get_width() + 0.5,
                 bar.get_y() + bar.get_height() / 2,
                 f'{pct:.1f}%', va='center')
    _save("02b_top5_countries_percent.png")


# ── Plot 3 ─────────────────────────────────────────────────────────
def plot_top5_products(df: pd.DataFrame):
    """Notebook cell 52 & 57: Top 5 Products — absolute + percentage."""
    print("📦 Top 5 products plot kartoy...")

    product_wise = df.groupby('StockCode')['TotalSales'].sum()
    top5         = product_wise.sort_values(ascending=False).head(5)

    # Absolute
    top5.plot(kind='barh', color='skyblue')
    plt.title('Product-wise Sales')
    plt.xlabel('Total Sales')
    plt.ylabel('Product Stock Code')
    plt.gca().invert_yaxis()
    _save("03a_top5_products_absolute.png")

    # Percentage (tumchi exact logic)
    total       = product_wise.sum()
    percentages = (top5 / total) * 100

    plt.figure(figsize=(10, 6))
    bars = plt.barh(top5.index, percentages)
    plt.xlabel('Percentage Contribution to Total Sales')
    plt.ylabel('Product Stock Code')
    plt.title('Top 5 Products by % Contribution')
    plt.grid(axis='x')
    for bar, pct in zip(bars, percentages):
        plt.text(bar.get_width() + 0.5,
                 bar.get_y() + bar.get_height() / 2,
                 f'{pct:.1f}%', va='center')
    _save("03b_top5_products_percent.png")


# ── Plot 4 ─────────────────────────────────────────────────────────
def plot_churn_distribution(rfm: pd.DataFrame):
    """Notebook cell 72: Customer Churn Distribution histogram."""
    print("📉 Churn distribution plot kartoy...")

    churn_threshold = 90

    plt.figure(figsize=(10, 6))
    plt.hist(rfm['Recency'], bins=50, color='red', alpha=0.7)
    plt.axvline(churn_threshold, color='black', linestyle='dashed', linewidth=2)
    plt.title('Customer Churn Distribution')
    plt.xlabel('Days Since Last Purchase')
    plt.ylabel('Number of Customers')
    _save("04_churn_distribution.png")

    churned = (rfm['Recency'] > churn_threshold).sum()
    print(f"   Churned customers: {churned}")


# ── Plot 5 ─────────────────────────────────────────────────────────
def plot_rfm_segments(rfm: pd.DataFrame):
    """RFM Score distribution bar chart."""
    print("🏷️  RFM segment distribution plot kartoy...")

    rfm['RFM_Score'].value_counts().sort_index().plot(kind='bar', color='steelblue')
    plt.title('RFM Score Distribution')
    plt.xlabel('RFM Score')
    plt.ylabel('Number of Customers')
    plt.xticks(rotation=0)
    plt.grid(axis='y')
    _save("05_rfm_score_distribution.png")


# ── Run all ────────────────────────────────────────────────────────
def run(clean_filepath:   str = "data/clean_data.parquet",
        rfm_filepath:     str = "data/rfm_features.parquet"):

    df  = pd.read_parquet(clean_filepath)
    rfm = pd.read_parquet(rfm_filepath)

    # TotalSales column lazto plots saathi
    df['TotalSales'] = df['Quantity'] * df['UnitPrice']

    plot_monthly_sales(df)
    plot_top5_countries(df)
    plot_top5_products(df)
    plot_churn_distribution(rfm)
    plot_rfm_segments(rfm)

    print(f"\n✅ Sagle plots saved → {PLOTS_DIR}/ folder")


if __name__ == "__main__":
    run()
