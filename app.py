from pathlib import Path
import pickle
import re

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Predictor", page_icon="💳", layout="wide")

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "credit_card_fraud_model.pkl"
FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

st.title("Credit Card Fraud Predictor")
st.write("Classify transaction data using the trained Logistic Regression model.")
st.caption("Provide the 30 model features: Time, V1–V28, and Amount. Do not include Class as an input.")

if not MODEL_PATH.is_file():
    st.error("The trained model is missing. Run credit_card_fraud_detection.py first.")
    st.stop()

with MODEL_PATH.open("rb") as model_file:
    model = pickle.load(model_file)

single_tab, batch_tab = st.tabs(["One transaction", "Upload a CSV"])

with single_tab:
    st.write("Paste one transaction's 30 feature values, separated by commas, spaces, or new lines.")
    with st.form("single_transaction_form"):
        raw_values = st.text_area(
            "Transaction features",
            height=180,
            placeholder="Time, V1, V2, ... V28, Amount",
        )
        predict_single = st.form_submit_button("Check transaction", use_container_width=True)

    if predict_single:
        try:
            tokens = [token for token in re.split(r"[\s,]+", raw_values.strip()) if token]
            values = np.asarray([float(token) for token in tokens], dtype=float)
            if values.size != len(FEATURE_COLUMNS):
                st.error(f"Expected {len(FEATURE_COLUMNS)} values, but received {values.size}.")
            elif not np.isfinite(values).all():
                st.error("Enter finite numeric values only.")
            else:
                row = pd.DataFrame([values], columns=FEATURE_COLUMNS)
                prediction = int(model.predict(row)[0])
                if prediction == 1:
                    st.error("Result: Potentially fraudulent transaction")
                else:
                    st.success("Result: Likely legitimate transaction")
        except ValueError:
            st.error("Check the input: all 30 feature values must be numbers.")

with batch_tab:
    st.write("Upload a CSV with columns Time, V1 through V28, and Amount. A Class column is optional and will not be used for prediction.")
    uploaded_file = st.file_uploader("Choose a transaction CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            transactions = pd.read_csv(uploaded_file)
            missing = [column for column in FEATURE_COLUMNS if column not in transactions.columns]
            if missing:
                st.error("CSV is missing required columns: " + ", ".join(missing))
            elif transactions.empty:
                st.error("The CSV has no transaction rows.")
            else:
                features = transactions[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
                if features.isna().any().any() or not np.isfinite(features.to_numpy()).all():
                    st.error("Required feature columns must contain finite numeric values only.")
                else:
                    predictions = model.predict(features)
                    results = transactions.copy()
                    results["Prediction"] = [
                        "Fraudulent" if int(value) == 1 else "Legitimate"
                        for value in predictions
                    ]
                    fraud_count = int((predictions == 1).sum())
                    col1, col2 = st.columns(2)
                    col1.metric("Transactions checked", f"{len(results):,}")
                    col2.metric("Flagged as potential fraud", f"{fraud_count:,}")
                    st.dataframe(results.head(100), use_container_width=True)
                    output_csv = results.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download predictions CSV",
                        data=output_csv,
                        file_name="credit_card_fraud_predictions.csv",
                        mime="text/csv",
                    )
        except (UnicodeDecodeError, pd.errors.ParserError) as error:
            st.error(f"Could not read that CSV: {error}")