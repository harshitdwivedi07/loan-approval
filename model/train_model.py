"""
Trains a loan approval classifier on real applicant data.

Pipeline:
  - One-hot encode categorical columns (education, self_employed)
  - Scale numeric columns
  - RandomForestClassifier inside an sklearn Pipeline
  - Saves the fitted pipeline to model/loan_model.pkl

Reports accuracy, precision, recall, F1, and a confusion matrix.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
DATA_PATH = os.path.join(_ROOT_DIR, "data", "loan_data.csv")
MODEL_PATH = os.path.join(_THIS_DIR, "loan_model.pkl")
METRICS_PATH = os.path.join(_THIS_DIR, "metrics.json")

CATEGORICAL = ["education", "self_employed"]
NUMERIC = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
TARGET = "loan_status"

df = pd.read_csv(DATA_PATH)

X = df[CATEGORICAL + NUMERIC]
y = (df[TARGET] == "Approved").astype(int)  # 1 = Approved, 0 = Rejected

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ]
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)

pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")

print("=" * 50)
print(f"Test accuracy:       {acc * 100:.2f}%")
print(f"5-fold CV accuracy:  {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
print(f"Precision: {prec * 100:.2f}%")
print(f"Recall:    {rec * 100:.2f}%")
print(f"F1 score:  {f1 * 100:.2f}%")
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(cm)
print("=" * 50)

joblib.dump(pipeline, MODEL_PATH)

# feature importance for reference (not shown in UI, useful for README/report)
feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
importances = pipeline.named_steps["model"].feature_importances_
top_features = sorted(zip(feature_names, importances), key=lambda x: -x[1])[:5]

metrics = {
    "accuracy_test": round(acc * 100, 2),
    "accuracy_cv_mean": round(cv_scores.mean() * 100, 2),
    "accuracy_cv_std": round(cv_scores.std() * 100, 2),
    "precision": round(prec * 100, 2),
    "recall": round(rec * 100, 2),
    "f1_score": round(f1 * 100, 2),
    "confusion_matrix": cm.tolist(),
    "n_samples": len(df),
    "top_features": [{"feature": f, "importance": round(float(i), 4)} for f, i in top_features],
    "education_options": sorted(df["education"].unique().tolist()),
    "self_employed_options": sorted(df["self_employed"].unique().tolist()),
    "income_annum_max": int(df["income_annum"].max()),
    "loan_amount_max": int(df["loan_amount"].max()),
    "loan_term_min": int(df["loan_term"].min()),
    "loan_term_max": int(df["loan_term"].max()),
}
with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"Model saved to {MODEL_PATH}")
print(f"Metrics saved to {METRICS_PATH}")
