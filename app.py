import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "loan_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")

app = Flask(__name__)

model = joblib.load(MODEL_PATH)
with open(METRICS_PATH) as f:
    metrics = json.load(f)


def build_features(form):
    row = {
        "education": form["education"],
        "self_employed": form["self_employed"],
        "no_of_dependents": int(form["no_of_dependents"]),
        "income_annum": float(form["income_annum"]),
        "loan_amount": float(form["loan_amount"]),
        "loan_term": int(form["loan_term"]),
        "cibil_score": int(form["cibil_score"]),
        "residential_assets_value": float(form["residential_assets_value"]),
        "commercial_assets_value": float(form["commercial_assets_value"]),
        "luxury_assets_value": float(form["luxury_assets_value"]),
        "bank_asset_value": float(form["bank_asset_value"]),
    }
    return pd.DataFrame([row])


@app.route("/")
def index():
    return render_template("index.html", metrics=metrics)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json() if request.is_json else request.form
        X = build_features(data)
        pred = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]
        approved_prob = float(proba[1])

        result = {
            "ok": True,
            "approved": bool(pred == 1),
            "status": "Approved" if pred == 1 else "Rejected",
            "confidence": round((approved_prob if pred == 1 else 1 - approved_prob) * 100, 1),
            "approval_probability": round(approved_prob * 100, 1),
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
