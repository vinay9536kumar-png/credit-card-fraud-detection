
# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions on a highly imbalanced dataset, with a Streamlit app for live predictions.

## Highlights

- Handles extreme class imbalance (about 0.17% fraud) using class weights (cost-sensitive learning), which is faster than oversampling
- Compares Logistic Regression, Random Forest and XGBoost using ROC-AUC and PR-AUC
- Tunes the decision threshold on the precision-recall curve instead of using the default 0.5
- Explains predictions with SHAP
- Streamlit app for single and batch predictions

## Dataset

Kaggle: Credit Card Fraud Detection (`creditcard.csv`). It contains 284,807 transactions made by European cardholders in two days. Features V1-V28 are PCA-transformed, plus `Time`, `Amount` and the target `Class` (1 = fraud).

Download it and place `creditcard.csv` in the project root. The file is not included in this repository.

## Project structure

| File | Purpose |
|------|---------|
| `eda.py` | Exploratory analysis and charts in `reports/` |
| `train.py` | Preprocessing, SMOTE, model comparison, threshold tuning, saving artifacts |
| `explain.py` | SHAP summary plot |
| `make_sample.py` | Creates a small demo CSV for the app |
| `app.py` | Streamlit web app |

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python eda.py
python train.py
python explain.py
python make_sample.py
streamlit run app.py
```

## Methodology

1. Remove duplicate rows.
2. Split into train and test sets (80/20, stratified) before any scaling to avoid data leakage.
3. Scale `Time` and `Amount` with a scaler fit on training data only.
4. Handle class imbalance with class weights (`class_weight="balanced"` for Logistic Regression and Random Forest, `scale_pos_weight` for XGBoost) instead of oversampling.
5. Train three models and select the best by PR-AUC, which suits imbalanced data better than accuracy.
6. Choose the threshold that maximises F1 on the precision-recall curve.

## Results

Fill these in after running `train.py` (see `reports/model_comparison.csv`).

| Model | ROC-AUC | PR-AUC |
|-------|---------|--------|
| Logistic Regression | | |
| Random Forest | | |
| XGBoost | | |

## Future work

- Compare class weights against SMOTE oversampling
- Add cross-validation and hyperparameter search
- Deploy the app on Streamlit Community Cloud