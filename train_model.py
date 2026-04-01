"""
Step 4: Model Training
-----------------------
Input  : data/rfm_features.parquet
Output : models/model.pkl, models/scaler.pkl
"""

import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

os.makedirs("models", exist_ok=True)

FEATURES = ['Recency', 'Frequency', 'Monetary']


def run(rfm_filepath: str = "data/rfm_features.parquet"):
    print("🤖 Model training suru...")

    rfm = pd.read_parquet(rfm_filepath)

    X = rfm[FEATURES]
    y = rfm['Churned']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler      = StandardScaler()
    X_train_sc  = scaler.fit_transform(X_train)
    X_test_sc   = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]

    print("\n📊 Model Performance:")
    print(classification_report(y_test, y_pred, target_names=["Active", "Churned"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    with open("models/model.pkl",   "wb") as f: pickle.dump(model,    f)
    with open("models/scaler.pkl",  "wb") as f: pickle.dump(scaler,   f)
    with open("models/features.pkl","wb") as f: pickle.dump(FEATURES, f)

    print("\n✅ Model saved → models/")


if __name__ == "__main__":
    run()
