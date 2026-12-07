"""Streamlit app for credit card fraud detection.

Run after train.py:  streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳")


@st.cache_resource
def load_artifacts():
    model = joblib.load("fraud_model.joblib")
    scaler = joblib.load("scaler.joblib")
    columns = joblib.load("feature_columns.joblib")
    threshold = joblib.load("threshold.joblib")
    return model, scaler, columns, threshold


def predict(raw_df, model, scaler, columns, threshold):
    """Return a copy of raw_df with fraud probability and a label."""
    missing = [c for c in columns if c not in raw_df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    X = raw_df[columns].copy()
    X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])
    proba = model.predict_proba(X)[:, 1]

    result = raw_df.copy()
    result["fraud_probability"] = proba
    result["prediction"] = ["FRAUD" if p >= threshold else "Normal" for p in proba]
    return result


try:
    model, scaler, columns, threshold = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `python train.py` first.")
    st.stop()

st.title("💳 Credit Card Fraud Detection")
st.caption(f"Decision threshold: {threshold:.3f}")

tab_single, tab_batch = st.tabs(["Single transaction", "Batch (CSV upload)"])

with tab_single:
    st.write("Enter the transaction details. V1-V28 are anonymised PCA features.")
    col1, col2 = st.columns(2)
    time_val = col1.number_input("Time (seconds since first transaction)", value=0.0)
    amount_val = col2.number_input("Amount", min_value=0.0, value=50.0)

    v_values = {}
    with st.expander("Advanced: V1 - V28 features"):
        grid = st.columns(4)
        for i in range(1, 29):
            v_values[f"V{i}"] = grid[(i - 1) % 4].number_input(
                f"V{i}", value=0.0, format="%.4f", key=f"v{i}"
            )

    if st.button("Check transaction", type="primary"):
        row = {"Time": time_val, "Amount": amount_val, **v_values}
        result = predict(pd.DataFrame([row]), model, scaler, columns, threshold)
        prob = float(result["fraud_probability"].iloc[0])
        label = result["prediction"].iloc[0]

        if label == "FRAUD":
            st.error(f"Likely FRAUD (probability {prob:.2%})")
        else:
            st.success(f"Looks normal (fraud probability {prob:.2%})")
        st.progress(min(prob, 1.0))

with tab_batch:
    st.write(
        "Upload a CSV with the columns Time, V1-V28 and Amount. "
        "Use `make_sample.py` to create a demo file."
    )
    uploaded = st.file_uploader("Transactions CSV", type=["csv"])

    if uploaded is not None:
        data = pd.read_csv(uploaded)
        try:
            result = predict(data, model, scaler, columns, threshold)
        except ValueError as exc:
            st.error(str(exc))
        else:
            n_fraud = int((result["prediction"] == "FRAUD").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Transactions", len(result))
            c2.metric("Flagged as fraud", n_fraud)
            c3.metric("Fraud rate", f"{n_fraud / len(result):.2%}")

            flagged = result[result["prediction"] == "FRAUD"].sort_values(
                "fraud_probability", ascending=False
            )
            st.subheader("Flagged transactions")
            st.dataframe(flagged[["Time", "Amount", "fraud_probability", "prediction"]])

            st.download_button(
                "Download all predictions",
                result.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
            )
