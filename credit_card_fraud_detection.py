from pathlib import Path
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "creditcard.csv"
MODEL_PATH = PROJECT_DIR / "credit_card_fraud_model.pkl"
FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}. Put creditcard.csv beside this script."
    )

credit_card_data = pd.read_csv(DATA_PATH)
required_columns = FEATURE_COLUMNS + ["Class"]
missing_columns = [column for column in required_columns if column not in credit_card_data.columns]
if missing_columns:
    raise ValueError(f"Dataset is missing columns: {missing_columns}")

legit = credit_card_data[credit_card_data["Class"] == 0]
fraud = credit_card_data[credit_card_data["Class"] == 1]
if fraud.empty or len(legit) < len(fraud):
    raise ValueError("Dataset must contain both classes and enough legitimate transactions.")

# Undersample legitimate transactions to balance this demonstration model.
legit_sample = legit.sample(n=len(fraud), random_state=2)
balanced_data = pd.concat([legit_sample, fraud], axis=0)
balanced_data = balanced_data.sample(frac=1, random_state=2).reset_index(drop=True)

X = balanced_data[FEATURE_COLUMNS]
y = balanced_data["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=2
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

train_accuracy = accuracy_score(y_train, model.predict(X_train))
test_accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Training accuracy: {train_accuracy:.3f}")
print(f"Test accuracy: {test_accuracy:.3f}")

with MODEL_PATH.open("wb") as model_file:
    pickle.dump(model, model_file)

print(f"Saved model to: {MODEL_PATH}")