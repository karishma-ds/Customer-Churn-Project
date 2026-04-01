# Online Retail — Churn Prediction Project

## Project Structure

```
online_retail_project/
│
├── data/
│   ├── Online Retail.xlsx        ← Raw data (ithe tha)
│   ├── clean_data.parquet        ← Step 1 output
│   └── rfm_features.parquet      ← Step 2 output
│
├── src/
│   ├── data_preprocessing.py     ← Step 1: Clean data
│   ├── feature_engineering.py    ← Step 2: RFM + churn label
│   └── eda.py                    ← Step 3: All plots
│
├── models/
│   ├── model.pkl                 ← Trained Random Forest
│   ├── scaler.pkl                ← StandardScaler
│   └── features.pkl              ← Feature names
│
├── plots/                        ← EDA charts save hota ithe
│
├── notebooks/
│   └── exploration.ipynb         ← Tumchi original notebook
│
├── train_model.py                ← Step 4: Model training
├── run_pipeline.py               ← Ek click — sab kahi run hote!
├── app.py                        ← Streamlit dashboard
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Run Kasa Karaychay

### Option A — Ek command (recommended)
```bash
python run_pipeline.py
```

### Option B — Step by step
```bash
python src/data_preprocessing.py    # Clean data → parquet
python src/feature_engineering.py   # RFM features → parquet
python src/eda.py                   # Plots → plots/ folder
python train_model.py               # Model → models/ folder
```

### Step 5 — Dashboard
```bash
streamlit run app.py
```

## Why Parquet?

| | CSV | Parquet |
|--|--|--|
| File size | 45 MB | ~8 MB |
| Read speed | Slow | 3–5x fast |
| Data types | Lost (datetime string banto) | Preserved exactly |
| Industry standard | Nahi | Hoy |
