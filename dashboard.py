"""Credit Card Fraud Detection - interactive, colourful dashboard (Streamlit).

Run:  streamlit run dashboard.py
Needs the outputs of train.py (model files and the reports folder).
Every metric and chart comes with a plain-language explanation.
"""

import html
import json
import random
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

REPORTS = Path("reports")
alt.data_transformers.disable_max_rows()

ID_NAMES = {
    "customer_id",
    "customer",
    "customer_name",
    "name",
    "card_id",
    "account_id",
    "user_id",
    "id",
}

BLUE = "#378ADD"
GREEN = "#1D9E75"
RED = "#E24B4A"
AMBER = "#EF9F27"
PURPLE = "#7F77DD"

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide",
)

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px;}
    h1, h2, h3 {letter-spacing: -0.01em;}
    </style>
    """,
    unsafe_allow_html=True,
)

# Plain-language definitions, shown under the cards and on the Glossary page
GLOSSARY = {
    "Fraud rate": "The share of all transactions that are fraud. It is very small, "
    "which makes fraud detection hard (this is called class imbalance).",
    "Precision": "When the model raises a fraud alert, how often is it right? "
    "High precision means few false alarms.",
    "Recall": "Out of all real fraud cases, how many did the model catch? "
    "High recall means few frauds slip through.",
    "F1 score": "One number that balances precision and recall. "
    "It is high only when both are high.",
    "ROC-AUC": "How well the model separates fraud from normal transactions. "
    "1.0 is perfect and 0.5 is random guessing.",
    "PR-AUC": "Like ROC-AUC, but more honest when fraud is rare. "
    "It is the main score used to pick the best model here.",
    "Decision threshold": "The model gives each transaction a fraud probability. "
    "If the probability is above the threshold, the transaction is flagged as fraud.",
    "False alarm": "A normal transaction that was wrongly flagged as fraud.",
    "Missed fraud": "A real fraud that the model failed to flag.",
    "Confusion matrix": "A 2 x 2 table that counts correct and wrong predictions for "
    "normal and fraud transactions.",
    "SHAP": "A method that shows which features pushed the model toward 'fraud' "
    "or 'normal' for each prediction.",
    "Class imbalance": "When one class is far rarer than the other. About 1 in 600 "
    "transactions is fraud, so accuracy alone is misleading.",
}


# ---------- Loaders ----------
@st.cache_resource
def load_artifacts():
    try:
        return (
            joblib.load("fraud_model.joblib"),
            joblib.load("scaler.joblib"),
            joblib.load("feature_columns.joblib"),
            joblib.load("threshold.joblib"),
        )
    except FileNotFoundError:
        return None


@st.cache_data
def load_summary():
    path = REPORTS / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data
def load_comparison():
    path = REPORTS / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_sample():
    path = Path("sample_transactions.csv")
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_test_predictions():
    path = REPORTS / "test_predictions.csv"
    return pd.read_csv(path) if path.exists() else None


# ---------- Helpers ----------
def kpi(label, value, color, note=""):
    """Coloured metric card with a short plain-language note."""
    note_html = (
        f'<div style="font-size:0.72rem; opacity:0.7; margin-top:2px;">'
        f"{html.escape(note)}</div>"
        if note
        else ""
    )
    st.markdown(
        f"""
        <div style="border-left:5px solid {color}; background:{color}1F;
                    padding:12px 14px; border-radius:10px; margin-bottom:10px;">
            <div style="font-size:0.8rem; opacity:0.85;">{html.escape(label)}</div>
            <div style="font-size:1.6rem; font-weight:600; line-height:1.3;">
                {html.escape(str(value))}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def first_sentence(text):
    return text.split(". ")[0].rstrip(".") + "."


def show_image(name, caption, explanation):
    path = REPORTS / name
    if path.exists():
        st.image(str(path), use_container_width=True)
        st.caption(f"**{caption}.** {explanation}")
    else:
        st.info(f"{name} not found. Run the training and EDA scripts first.")


def predict(raw_df, model, scaler, columns, threshold):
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


def show_verdict(prob, threshold):
    if prob >= threshold:
        label, color = "HIGH RISK: likely fraud", RED
    elif prob >= threshold / 2:
        label, color = "MEDIUM RISK: needs a manual review", AMBER
    else:
        label, color = "LOW RISK: looks normal", GREEN

    st.markdown(
        f"""
        <div style="border-left:6px solid {color}; background:{color}22;
                    padding:16px 18px; border-radius:12px;">
            <div style="font-size:1.1rem; font-weight:600;">{label}</div>
            <div style="font-size:2rem; font-weight:700; color:{color};">
                {prob:.2%}</div>
            <div style="height:12px; background:rgba(128,128,128,0.25);
                        border-radius:6px; margin-top:6px;">
                <div style="width:{min(prob, 1.0) * 100:.1f}%; height:100%;
                            background:{color}; border-radius:6px;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"Flagged as fraud when the probability is at least {threshold:.1%}. "
        f"Between {threshold / 2:.1%} and {threshold:.1%} it is marked for review."
    )


def confusion_counts(y, p, thr):
    flag = p >= thr
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    tn = int((~flag & (y == 0)).sum())
    return tp, fp, fn, tn


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


@st.cache_data
def threshold_curve(y, p):
    rows = []
    for t in np.linspace(0.01, 0.99, 99):
        tp, fp, fn, _ = confusion_counts(y, p, t)
        precision, recall, f1 = prf(tp, fp, fn)
        rows.append({"threshold": t, "metric": "Precision", "score": precision})
        rows.append({"threshold": t, "metric": "Recall", "score": recall})
        rows.append({"threshold": t, "metric": "F1 score", "score": f1})
    return pd.DataFrame(rows)


artifacts = load_artifacts()
summary = load_summary()
comparison = load_comparison()

# ---------- Sidebar ----------
st.sidebar.title("💳 Fraud Detection")
page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Model performance",
        "Threshold simulator",
        "Live prediction",
        "Batch analysis",
        "Customer search",
        "Glossary",
        "About",
    ],
)
st.sidebar.divider()
if summary:
    st.sidebar.caption("Active model")
    st.sidebar.write(f"**{summary['best_model']}**")
    st.sidebar.caption(f"Decision threshold: {summary['threshold']:.3f}")

if page in ("Live prediction", "Batch analysis", "Customer search") and artifacts is None:
    st.error("Model files not found. Run `python train.py` first.")
    st.stop()

# ---------- Pages ----------
if page == "Overview":
    st.title("Credit Card Fraud Detection")
    st.markdown(
        "> This dashboard shows how well a machine learning model detects "
        "fraudulent credit card transactions. Each coloured card has a short "
        "explanation underneath."
    )

    if summary:
        st.subheader("Key results")
        row1 = st.columns(4)
        with row1[0]:
            kpi(
                "Transactions analysed",
                f"{summary['n_transactions']:,}",
                BLUE,
                "Total rows after removing duplicates.",
            )
        with row1[1]:
            kpi(
                "Fraud cases",
                f"{summary['n_fraud']:,}",
                RED,
                "Transactions labelled as fraud.",
            )
        with row1[2]:
            kpi(
                "Fraud rate",
                f"{summary['fraud_rate']:.3%}",
                AMBER,
                first_sentence(GLOSSARY["Fraud rate"]),
            )
        with row1[3]:
            kpi(
                "Best model",
                summary["best_model"],
                PURPLE,
                "Highest PR-AUC on the test data.",
            )

        row2 = st.columns(5)
        with row2[0]:
            kpi("ROC-AUC", f"{summary['roc_auc']:.3f}", BLUE, "1.0 is perfect.")
        with row2[1]:
            kpi("PR-AUC", f"{summary['pr_auc']:.3f}", BLUE, "Best score for rare fraud.")
        with row2[2]:
            kpi(
                "Precision",
                f"{summary['precision']:.3f}",
                AMBER,
                "How often an alert is right.",
            )
        with row2[3]:
            kpi(
                "Recall",
                f"{summary['recall']:.3f}",
                GREEN,
                "Share of frauds caught.",
            )
        with row2[4]:
            kpi("F1 score", f"{summary['f1']:.3f}", PURPLE, "Precision and recall combined.")

        st.subheader("What this means in plain words")
        total_fraud = summary["tp"] + summary["fn"]
        st.markdown(
            f"""
            - **Fraud is rare:** only about 1 in {round(1 / summary['fraud_rate']):,}
              transactions is fraud.
            - **Frauds caught:** out of {total_fraud:,} real fraud cases in the test
              data, the model caught **{summary['tp']:,}**
              ({summary['recall']:.0%}) and missed {summary['fn']:,}.
            - **Alert quality:** when the model raised a fraud alert, it was correct
              **{summary['precision']:.0%}** of the time. The rest were false alarms
              ({summary['fp']:,} normal transactions were flagged by mistake).
            - **Normal transactions:** {summary['tn']:,} were approved correctly.
            """
        )
        st.info(
            "Try the **Threshold simulator** page in the sidebar to see how the "
            "results change when you make the model stricter or more relaxed."
        )
    else:
        st.info("Run `python train.py` to generate the model summary.")

    st.subheader("About the data")
    left, right = st.columns(2)
    with left:
        show_image(
            "class_distribution.png",
            "Class distribution",
            "Normal transactions are far more common than fraud. The scale is "
            "logarithmic so the small fraud bar is still visible.",
        )
        show_image(
            "time_distribution.png",
            "Transactions over time",
            "How normal and fraud transactions are spread over the two days of data.",
        )
    with right:
        show_image(
            "amount_by_class.png",
            "Transaction amount by class",
            "Compares typical amounts of normal and fraud transactions. "
            "The line in each box is the median.",
        )
        show_image(
            "feature_correlation.png",
            "Feature correlation with fraud",
            "Features at the top or bottom have the strongest link with fraud. "
            "V1 to V28 are anonymised features.",
        )

elif page == "Model performance":
    st.title("Model performance")
    st.markdown(
        "> Three models were trained and compared on data they had never seen "
        "(the test set). The best one is used in this dashboard."
    )

    if comparison is not None:
        st.subheader("Which model is best?")
        long = comparison.melt(id_vars="model", var_name="metric", value_name="score")
        long["metric"] = long["metric"].map({"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"})
        legend_select = alt.selection_point(fields=["metric"], bind="legend")
        chart = (
            alt.Chart(long)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("model:N", title=None),
                xOffset="metric:N",
                y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
                color=alt.Color(
                    "metric:N",
                    title="Metric (click to highlight)",
                    scale=alt.Scale(domain=["ROC-AUC", "PR-AUC"], range=[BLUE, AMBER]),
                ),
                opacity=alt.condition(legend_select, alt.value(1), alt.value(0.25)),
                tooltip=["model", "metric", alt.Tooltip("score:Q", format=".4f")],
            )
            .add_params(legend_select)
            .properties(height=320)
        )
        st.altair_chart(chart, use_container_width=True)
        st.caption(
            "Higher bars are better. Hover for exact values and click a legend "
            "item to highlight it. PR-AUC matters most because fraud is rare."
        )
        table = comparison.rename(
            columns={"model": "Model", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
        )
        st.dataframe(table.round(4), hide_index=True, use_container_width=True)
    else:
        st.info("model_comparison.csv not found. Run `python train.py` first.")

    if summary:
        st.subheader("Prediction results on the test set")
        c = st.columns(4)
        with c[0]:
            kpi("Frauds caught", f"{summary['tp']:,}", GREEN, "Real frauds that were flagged.")
        with c[1]:
            kpi("Frauds missed", f"{summary['fn']:,}", RED, "Real frauds that slipped through.")
        with c[2]:
            kpi("False alarms", f"{summary['fp']:,}", AMBER, "Normal transactions flagged.")
        with c[3]:
            kpi("Normal approved", f"{summary['tn']:,}", BLUE, "Correctly approved.")

    left, right = st.columns(2)
    with left:
        show_image(
            "confusion_matrix.png",
            "Confusion matrix",
            "Rows are the real class and columns are the model's prediction. "
            "The diagonal boxes are correct predictions.",
        )
    with right:
        show_image(
            "pr_curve.png",
            "Precision-recall curve",
            "Shows the trade-off between catching more fraud (recall) and raising "
            "fewer false alarms (precision). Closer to the top right is better.",
        )

    st.subheader("Why does the model flag a transaction?")
    show_image(
        "shap_summary.png",
        "SHAP feature importance",
        "Features at the top influence the model most. Dots on the right push the "
        "prediction toward fraud.",
    )

elif page == "Threshold simulator":
    st.title("Threshold simulator")
    st.markdown(
        "> Move the slider to make the model stricter or more relaxed and watch "
        "the results change live. This uses the real test-set predictions."
    )

    preds = load_test_predictions()
    if preds is None:
        st.info(
            "reports/test_predictions.csv not found. Add the extra line to "
            "train.py and run `python train.py` again."
        )
    else:
        y = preds["y_true"].to_numpy()
        p = preds["fraud_probability"].to_numpy()
        tuned = float(summary.get("threshold", 0.5)) if summary else 0.5

        thr = st.slider(
            "Decision threshold",
            min_value=0.01,
            max_value=0.99,
            value=float(min(max(tuned, 0.01), 0.99)),
            step=0.01,
            help=GLOSSARY["Decision threshold"],
        )
        tp, fp, fn, tn = confusion_counts(y, p, thr)
        precision, recall, f1 = prf(tp, fp, fn)

        c = st.columns(4)
        with c[0]:
            kpi("Frauds caught", f"{tp:,}", GREEN, f"Recall: {recall:.1%}")
        with c[1]:
            kpi("Frauds missed", f"{fn:,}", RED, "Real frauds that slipped through.")
        with c[2]:
            kpi("False alarms", f"{fp:,}", AMBER, f"Precision: {precision:.1%}")
        with c[3]:
            kpi("Normal approved", f"{tn:,}", BLUE, f"F1 score: {f1:.3f}")

        if abs(thr - tuned) < 0.005:
            st.success("This is the tuned threshold, chosen for the best F1 score.")
        elif thr < tuned:
            st.warning(
                "Lower than the tuned threshold: the model catches more fraud but "
                "raises more false alarms."
            )
        else:
            st.warning(
                "Higher than the tuned threshold: fewer false alarms, but more "
                "frauds slip through."
            )

        curve = threshold_curve(y, p)
        rule = (
            alt.Chart(pd.DataFrame({"threshold": [thr]}))
            .mark_rule(color=RED, strokeDash=[6, 4], size=2)
            .encode(x="threshold:Q")
        )
        lines = (
            alt.Chart(curve)
            .mark_line(size=3)
            .encode(
                x=alt.X("threshold:Q", title="Decision threshold"),
                y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
                color=alt.Color(
                    "metric:N",
                    title="Metric",
                    scale=alt.Scale(
                        domain=["Precision", "Recall", "F1 score"],
                        range=[AMBER, GREEN, PURPLE],
                    ),
                ),
                tooltip=[
                    "metric",
                    alt.Tooltip("threshold:Q", format=".2f"),
                    alt.Tooltip("score:Q", format=".3f"),
                ],
            )
        )
        st.altair_chart((lines + rule).properties(height=340), use_container_width=True)
        st.caption(
            "Precision, recall and F1 at every threshold. The red dashed line is "
            "your current slider position. Raising the threshold increases "
            "precision but lowers recall."
        )

elif page == "Live prediction":
    model, scaler, columns, threshold = artifacts
    st.title("Live prediction")
    st.markdown(
        "> Check one transaction and get a fraud risk score. Enter the details "
        "yourself or pick a transaction from the sample file."
    )

    sample = load_sample()
    modes = ["Manual input"]
    if sample is not None:
        modes.append("Pick from sample file")
    mode = st.radio("How do you want to enter the transaction?", modes, horizontal=True)

    if mode == "Manual input":
        c1, c2 = st.columns(2)
        time_val = c1.number_input(
            "Time (seconds)",
            value=0.0,
            help="Seconds elapsed since the first transaction in the dataset.",
        )
        amount_val = c2.number_input(
            "Amount", min_value=0.0, value=50.0, help="Transaction amount."
        )

        v_values = {}
        with st.expander("Advanced: V1 - V28 features"):
            st.caption(
                "Anonymised features created by the bank (PCA components). "
                "Leave them at 0 for an average transaction."
            )
            grid = st.columns(4)
            for i in range(1, 29):
                v_values[f"V{i}"] = grid[(i - 1) % 4].number_input(
                    f"V{i}", value=0.0, format="%.4f", key=f"v{i}"
                )

        if st.button("Check transaction", type="primary"):
            row = {"Time": time_val, "Amount": amount_val, **v_values}
            result = predict(pd.DataFrame([row]), model, scaler, columns, threshold)
            show_verdict(float(result["fraud_probability"].iloc[0]), threshold)
    else:
        st.session_state.setdefault("row_idx", 0)
        if st.button("Pick a random row"):
            st.session_state["row_idx"] = random.randrange(len(sample))
        idx = st.number_input(
            "Row number in the sample file",
            min_value=0,
            max_value=len(sample) - 1,
            step=1,
            key="row_idx",
        )
        row_df = sample.iloc[[int(idx)]]
        st.dataframe(row_df[["Time", "Amount"]], hide_index=True)
        result = predict(row_df, model, scaler, columns, threshold)
        show_verdict(float(result["fraud_probability"].iloc[0]), threshold)

elif page == "Batch analysis":
    model, scaler, columns, threshold = artifacts
    st.title("Batch analysis")
    st.markdown(
        "> Upload a file with many transactions and the model will flag the "
        "suspicious ones. The CSV needs these columns: Time, V1 to V28 and Amount."
    )

    uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])
    if uploaded is None:
        st.info("No file yet. You can create a demo file with `python make_sample.py`.")
    else:
        data = pd.read_csv(uploaded)
        try:
            result = predict(data, model, scaler, columns, threshold)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        flagged = result[result["prediction"] == "FRAUD"]
        c = st.columns(4)
        with c[0]:
            kpi("Transactions", f"{len(result):,}", BLUE, "Rows in the uploaded file.")
        with c[1]:
            kpi("Flagged as fraud", f"{len(flagged):,}", RED, "Above the threshold.")
        with c[2]:
            kpi(
                "Flagged share",
                f"{len(flagged) / len(result):.2%}",
                AMBER,
                "Flagged out of all uploaded.",
            )
        with c[3]:
            kpi(
                "Amount at risk",
                f"{flagged['Amount'].sum():,.2f}",
                PURPLE,
                "Total amount of flagged rows.",
            )

        colors = alt.Scale(domain=["Normal", "FRAUD"], range=[BLUE, RED])

        st.subheader("How risky are the transactions?")
        hist = (
            alt.Chart(result)
            .mark_bar()
            .encode(
                x=alt.X(
                    "fraud_probability:Q",
                    bin=alt.Bin(maxbins=30),
                    title="Fraud probability",
                ),
                y=alt.Y("count()", scale=alt.Scale(type="symlog"), title="Transactions"),
                color=alt.Color("prediction:N", scale=colors, title="Prediction"),
                tooltip=["prediction", "count()"],
            )
            .properties(height=260)
        )
        st.altair_chart(hist, use_container_width=True)
        st.caption(
            "Most transactions should sit near 0 (safe). Red bars are the "
            "transactions the model flagged as fraud."
        )

        st.subheader("Explore amount against risk")
        scatter = (
            alt.Chart(result)
            .mark_circle(size=60, opacity=0.7)
            .encode(
                x=alt.X("fraud_probability:Q", title="Fraud probability"),
                y=alt.Y("Amount:Q", scale=alt.Scale(type="symlog"), title="Amount"),
                color=alt.Color("prediction:N", scale=colors, title="Prediction"),
                tooltip=[
                    "Time",
                    "Amount",
                    alt.Tooltip("fraud_probability:Q", format=".3f"),
                    "prediction",
                ],
            )
            .interactive()
            .properties(height=320)
        )
        st.altair_chart(scatter, use_container_width=True)
        st.caption("Scroll to zoom, drag to pan, hover on a dot for its details.")

        st.subheader("Transactions (highest risk first)")
        f1c, f2c = st.columns(2)
        min_prob = f1c.slider(
            "Minimum fraud probability", 0.0, 1.0, float(threshold), 0.01
        )
        amt_lo, amt_hi = float(result["Amount"].min()), float(result["Amount"].max())
        if amt_lo < amt_hi:
            amt_range = f2c.slider("Amount range", amt_lo, amt_hi, (amt_lo, amt_hi))
        else:
            amt_range = (amt_lo, amt_hi)

        shown = result[
            (result["fraud_probability"] >= min_prob)
            & result["Amount"].between(amt_range[0], amt_range[1])
        ].sort_values("fraud_probability", ascending=False)
        st.caption(f"Showing {len(shown):,} of {len(result):,} transactions.")
        st.dataframe(
            shown[["Time", "Amount", "fraud_probability", "prediction"]],
            hide_index=True,
            use_container_width=True,
            column_config={
                "fraud_probability": st.column_config.ProgressColumn(
                    "Fraud probability", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            },
        )
        st.download_button(
            "Download all predictions (CSV)",
            result.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )

elif page == "Customer search":
    model, scaler, columns, threshold = artifacts
    st.title("Customer search")
    st.markdown(
        "> Search a customer in your data and see how risky their transactions "
        "look. The search works on an ID or name column (for example "
        "`customer_id`) or on a row number."
    )

    sample = load_sample()
    sources = ["Upload CSV"]
    if sample is not None:
        sources.append("Sample file (synthetic customer IDs)")
    source = st.radio("Data source", sources, horizontal=True)

    data = None
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Upload a CSV with Time, V1 to V28, Amount and an optional customer_id column",
            type=["csv"],
            key="customer_upload",
        )
        if uploaded is not None:
            data = pd.read_csv(uploaded)
    else:
        data = sample

    if data is None:
        st.info("Choose a data source to start searching.")
    else:
        data = data.reset_index(drop=True)
        try:
            scored = predict(data, model, scaler, columns, threshold)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        scored.insert(0, "row_number", range(len(scored)))

        id_cols = [c for c in data.columns if c.lower() in ID_NAMES]
        if not id_cols:
            id_cols = list(data.select_dtypes(include="object").columns)

        if id_cols:
            st.caption("Searching in: " + ", ".join(id_cols) + " and row number.")
        else:
            st.caption("No ID or name column found, so you can search by row number only.")

        with st.form("customer_search_form"):
            query = st.text_input(
                "Search",
                placeholder="CUST-0007, a name, or a row number",
            )
            only_flagged = st.checkbox("Show only flagged transactions")
            submitted = st.form_submit_button("Search", type="primary")

        if submitted:
            q = query.strip().lower()
            if not q:
                st.warning("Type an ID, a name or a row number first.")
            else:
                mask = pd.Series(False, index=scored.index)
                for col in id_cols:
                    mask |= (
                        scored[col].astype(str).str.lower().str.contains(q, regex=False, na=False)
                    )
                if q.isdigit():
                    mask |= scored["row_number"] == int(q)
                found = scored[mask]
                if only_flagged:
                    found = found[found["prediction"] == "FRAUD"]

                if found.empty:
                    st.warning("No matching transactions found.")
                else:
                    n_flagged = int((found["prediction"] == "FRAUD").sum())
                    max_prob = float(found["fraud_probability"].max())

                    c = st.columns(4)
                    with c[0]:
                        kpi("Transactions found", f"{len(found):,}", BLUE, "Matching your search.")
                    with c[1]:
                        kpi("Flagged as fraud", f"{n_flagged:,}", RED, "Above the threshold.")
                    with c[2]:
                        kpi("Highest risk", f"{max_prob:.1%}", AMBER, "Riskiest transaction.")
                    with c[3]:
                        kpi(
                            "Total amount",
                            f"{found['Amount'].sum():,.2f}",
                            PURPLE,
                            "Sum of matching rows.",
                        )

                    st.subheader("Risk verdict")
                    show_verdict(max_prob, threshold)
                    st.caption(
                        "The verdict follows the riskiest matching transaction. A high score "
                        "means the pattern looks like past fraud. It is not proof that a "
                        "person committed fraud, so always review it manually."
                    )

                    st.subheader("Matching transactions")
                    show_cols = (
                        ["row_number"]
                        + [c for c in id_cols if c in found.columns]
                        + ["Time", "Amount", "fraud_probability", "prediction"]
                    )
                    ordered = found.sort_values("fraud_probability", ascending=False)
                    st.dataframe(
                        ordered[show_cols],
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "fraud_probability": st.column_config.ProgressColumn(
                                "Fraud probability", min_value=0.0, max_value=1.0, format="%.2f"
                            ),
                            "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
                        },
                    )

                    st.subheader("What looks unusual?")
                    pick = st.selectbox(
                        "Pick a transaction (row number)",
                        ordered["row_number"].tolist(),
                    )
                    row = scored.loc[scored["row_number"] == pick].iloc[0]
                    v_cols = [f"V{i}" for i in range(1, 29) if f"V{i}" in scored.columns]
                    feats = pd.DataFrame(
                        {"feature": v_cols, "value": [float(row[v]) for v in v_cols]}
                    )
                    feats["size"] = feats["value"].abs()
                    top = feats.sort_values("size", ascending=False).head(6)
                    bars = (
                        alt.Chart(top)
                        .mark_bar()
                        .encode(
                            y=alt.Y("feature:N", sort="-x", title=None),
                            x=alt.X("size:Q", title="How unusual (absolute value)"),
                            color=alt.condition(
                                alt.datum.value > 0, alt.value(BLUE), alt.value(AMBER)
                            ),
                            tooltip=["feature", alt.Tooltip("value:Q", format=".2f")],
                        )
                        .properties(height=220)
                    )
                    st.altair_chart(bars, use_container_width=True)
                    st.caption(
                        "The six features that stand out most for this transaction. "
                        "Blue means a positive value and amber a negative one. This shows "
                        "what is unusual, not why the model decided."
                    )

elif page == "Glossary":
    st.title("Glossary")
    st.markdown("> Simple explanations of every term used in this dashboard.")
    search = st.text_input("Search a term", placeholder="precision")
    shown_terms = {
        t: m
        for t, m in GLOSSARY.items()
        if search.lower() in t.lower() or search.lower() in m.lower()
    }
    if not shown_terms:
        st.info("No matching term.")
    for term, meaning in shown_terms.items():
        with st.expander(term):
            st.write(meaning)

else:
    st.title("About this project")
    st.markdown(
        """
        **Goal:** detect fraudulent credit card transactions in a dataset where
        fraud is extremely rare (about 0.17% of transactions).

        **How it works**
        1. Remove duplicates and split the data (stratified 80/20) before any scaling.
        2. Scale `Time` and `Amount` using a scaler fitted on training data only.
        3. Handle class imbalance with class weights.
        4. Train Logistic Regression, Random Forest and XGBoost.
        5. Select the best model by PR-AUC and tune the decision threshold for F1.
        6. Explain predictions with SHAP.

        **Tech stack:** Python, pandas, scikit-learn, XGBoost, SHAP, Streamlit.

        **Limitations**
        - Features V1-V28 are anonymised PCA components, so they cannot be
          interpreted directly.
        - The data covers two days of European card transactions, so this is a
          portfolio project and not a production fraud system.
        """
    )