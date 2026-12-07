"""Explain the trained model with SHAP.

Run after train.py:  python explain.py
Output: reports/shap_summary.png
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

model = joblib.load("fraud_model.joblib")
scaler = joblib.load("scaler.joblib")
columns = joblib.load("feature_columns.joblib")

df = pd.read_csv("creditcard.csv").drop_duplicates()

# Use a stratified sample so the plot includes enough fraud cases
fraud = df[df["Class"] == 1]
normal = df[df["Class"] == 0].sample(n=2000, random_state=42)
sample = pd.concat([fraud, normal]).sample(frac=1, random_state=42)

X = sample[columns].copy()
X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])

explainer = shap.Explainer(model, X)
shap_values = explainer(X)

# Some model types return one set of values per class; keep the fraud class
if len(shap_values.values.shape) == 3:
    shap_values = shap_values[:, :, 1]

shap.summary_plot(shap_values, X, show=False)
plt.tight_layout()
plt.savefig(REPORTS / "shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved", REPORTS / "shap_summary.png")
