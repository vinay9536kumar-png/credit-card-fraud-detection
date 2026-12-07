"""Exploratory data analysis for the credit card fraud dataset.

Run: python eda.py
Charts are saved to the reports/ folder.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

df = pd.read_csv("creditcard.csv")

print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
print("\nClass counts:\n", df["Class"].value_counts())
print("\nFraud ratio: {:.4%}".format(df["Class"].mean()))
print("\nAmount summary by class:\n", df.groupby("Class")["Amount"].describe())

# 1. Class imbalance
plt.figure(figsize=(5, 4))
ax = sns.countplot(x="Class", data=df)
ax.set_yscale("log")
ax.set_title("Class distribution (log scale)")
ax.set_xticklabels(["Normal", "Fraud"])
plt.tight_layout()
plt.savefig(REPORTS / "class_distribution.png", dpi=150)
plt.close()

# 2. Amount distribution by class
plt.figure(figsize=(7, 4))
sns.boxplot(x="Class", y="Amount", data=df, showfliers=False)
plt.title("Transaction amount by class")
plt.xticks([0, 1], ["Normal", "Fraud"])
plt.tight_layout()
plt.savefig(REPORTS / "amount_by_class.png", dpi=150)
plt.close()

# 3. Transactions over time
plt.figure(figsize=(8, 4))
sns.histplot(
    data=df, x="Time", hue="Class", bins=48, stat="density", common_norm=False
)
plt.title("Transactions over time (density per class)")
plt.tight_layout()
plt.savefig(REPORTS / "time_distribution.png", dpi=150)
plt.close()

# 4. Feature correlation with the target
corr = df.corr(numeric_only=True)["Class"].drop("Class").sort_values()
plt.figure(figsize=(6, 8))
corr.plot(kind="barh")
plt.title("Correlation of each feature with Class")
plt.tight_layout()
plt.savefig(REPORTS / "feature_correlation.png", dpi=150)
plt.close()

print("\nSaved charts to", REPORTS.resolve())
