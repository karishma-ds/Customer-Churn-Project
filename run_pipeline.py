"""
Master Pipeline — he ek file run keli ki sab kahi hote!
---------------------------------------------------------
Usage: python run_pipeline.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import data_preprocessing
import feature_engineering
import eda
import train_model


def main():
    print("=" * 50)
    print("  Online Retail — Full Pipeline")
    print("=" * 50)

    print("\n[1/4] Data Preprocessing")
    print("-" * 30)
    data_preprocessing.run(
        raw_filepath    = "data/Online Retail.xlsx",
        output_filepath = "data/clean_data.parquet"
    )

    print("\n[2/4] Feature Engineering")
    print("-" * 30)
    feature_engineering.run(
        clean_filepath  = "data/clean_data.parquet",
        output_filepath = "data/rfm_features.parquet"
    )

    print("\n[3/4] EDA — Plots")
    print("-" * 30)
    eda.run(
        clean_filepath = "data/clean_data.parquet",
        rfm_filepath   = "data/rfm_features.parquet"
    )

    print("\n[4/4] Model Training")
    print("-" * 30)
    train_model.run(
        rfm_filepath = "data/rfm_features.parquet"
    )

    print("\n" + "=" * 50)
    print("  Pipeline complete!")
    print("  Aata run kara: streamlit run app.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
