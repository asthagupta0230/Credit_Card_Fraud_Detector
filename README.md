# Credit Card Fraud Predictor

A Streamlit demo that predicts whether transaction feature data is likely legitimate or fraudulent.

## Files

- `credit_card_fraud_detection.py` trains the model and writes `credit_card_fraud_model.pkl`.
- `app.py` provides single-transaction and CSV-batch prediction screens.
- `creditcard.csv` is the local training dataset. It is ignored by Git because it is large.

## Run locally

1. Install dependencies: `python -m pip install -r requirements.txt`
2. Keep `creditcard.csv` beside the scripts.
3. Train and save the model: `python credit_card_fraud_detection.py`
4. Start the app: `python -m streamlit run app.py`

For CSV predictions, include `Time`, `V1` through `V28`, and `Amount`. A `Class` column is not required.