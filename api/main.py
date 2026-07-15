from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Load model
model = joblib.load("models/fraud_model.pkl")

app = FastAPI()

# Schema for input
class Transaction(BaseModel):
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float
    transaction_type: str

@app.get("/")
def home():
    return {"message": "FraudShield API is running 🚀"}

@app.post("/predict")
def predict(transaction: Transaction):
    # Convert to dataframe
    data = transaction.dict()

    # One-hot encode transaction_type (example: CASH_OUT, TRANSFER, DEBIT, etc.)
    df = pd.DataFrame([data])
    df = pd.get_dummies(df, columns=["transaction_type"])

    # Make sure missing dummy columns are added (model expects all)
    expected_cols = model.feature_names_in_  # works with sklearn >=1.0
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0

    # Reorder columns to match training
    df = df[expected_cols]

    # Predict
    prediction = model.predict(df)[0]
    return {"prediction": int(prediction), "is_fraud": bool(prediction)}
