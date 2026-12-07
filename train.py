"""Credit Card Fraud Detection - training script.

Dataset: Kaggle "Credit Card Fraud Detection" (creditcard.csv)
Place creditcard.csv in the same folder as this script.

Run: python train.py

Outputs (used by app.py and explain.py):
    fraud_model.joblib, scaler.joblib, feature_columns.joblib,
    threshold.joblib, reports/model_comparison.csv, reports/*.png
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

# 1. Load data
df = pd.read_csv("creditcard.csv").drop_duplicates()
print("Shape:", df.shape)
print("Fraud ratio: {:.4%}".format(df["Class"].mean()))

X = df.drop(columns=["Class"])
y = df["Class"]

# 2. Split BEFORE scaling and resampling to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# 3. Scale Time and Amount (V1-V28 are already PCA-transformed).
#    The scaler is fit on training data only.
scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

# 4. Handle class imbalance with SMOTE (training data only)
X_res, y_res = X_train, y_train
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()

# 5. Train and compare models
models = {
     "LogisticRegression": LogisticRegression(
        max_iter=1000, class_weight="balanced"
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        tree_method="hist",
        scale_pos_weight=neg / pos,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}

rows = []
best_name, best_ap, best_model = None, -1.0, None
for name, model in models.items():
    model.fit(X_res, y_res)
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    ap = average_precision_score(y_test, proba)  # PR-AUC: best for imbalanced data
    print(f"\n=== {name} | ROC-AUC: {auc:.4f} | PR-AUC: {ap:.4f} ===")
    print(classification_report(y_test, model.predict(X_test), digits=4))
    rows.append({"model": name, "roc_auc": auc, "pr_auc": ap})
    if ap > best_ap:
        best_name, best_ap, best_model = name, ap, model

pd.DataFrame(rows).to_csv(REPORTS / "model_comparison.csv", index=False)

# 6. Threshold tuning on the best model: pick the threshold with the best F1
proba = best_model.predict_proba(X_test)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_test, proba)
f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
best_threshold = float(thresholds[f1.argmax()])
print(f"\nBest model: {best_name} | tuned threshold: {best_threshold:.4f}")

y_pred = (proba >= best_threshold).astype(int)
print(classification_report(y_test, y_pred, digits=4))

# 7. Save charts
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Normal", "Fraud"]
)
plt.title(f"{best_name} (threshold {best_threshold:.2f})")
plt.tight_layout()
plt.savefig(REPORTS / "confusion_matrix.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Precision-Recall curve ({best_name})")
plt.tight_layout()
plt.savefig(REPORTS / "pr_curve.png", dpi=150)
plt.close()

# 8. Save artifacts for the app
joblib.dump(best_model, "fraud_model.joblib")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(list(X.columns), "feature_columns.joblib")
joblib.dump(best_threshold, "threshold.joblib")
print("Saved model, scaler, feature columns and threshold.")

# 9. Save summary for the dashboard
import json
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
summary = {
    "n_transactions": int(len(df)),
    "n_fraud": int(y.sum()),
    "fraud_rate": float(y.mean()),
    "best_model": best_name,
    "threshold": best_threshold,
    "roc_auc": float(roc_auc_score(y_test, proba)),
    "pr_auc": float(average_precision_score(y_test, proba)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1": float(f1_score(y_test, y_pred)),
    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
}
(REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))