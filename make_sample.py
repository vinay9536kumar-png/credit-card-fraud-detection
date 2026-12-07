"""Create a small demo file for the Streamlit dashboard.

Run: python make_sample.py
Output: sample_transactions.csv

The file has mixed normal and fraud rows (the Class column is removed) and a
synthetic customer_id column so the Customer search page can be demonstrated.
The Kaggle dataset has no real customer IDs, so these IDs are random.
"""

import numpy as np
import pandas as pd

df = pd.read_csv("creditcard.csv").drop_duplicates()

fraud = df[df["Class"] == 1].sample(n=20, random_state=1)
normal = df[df["Class"] == 0].sample(n=180, random_state=1)

sample = pd.concat([fraud, normal]).sample(frac=1, random_state=1)
sample = sample.drop(columns=["Class"]).copy()

rng = np.random.default_rng(1)
customers = [f"CUST-{i:04d}" for i in range(1, 61)]
sample.insert(0, "customer_id", rng.choice(customers, size=len(sample)))

sample.to_csv("sample_transactions.csv", index=False)
print("Saved sample_transactions.csv with", len(sample), "rows (20 are fraud)")
print("customer_id values are synthetic (CUST-0001 to CUST-0060)")
