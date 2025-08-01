import pickle
import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb

# Load model and scaler using pickle
with open("model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("scaler.pkl", "rb") as scaler_file:
    scaler = pickle.load(scaler_file)

st.set_page_config(page_title="Fraud Detection", layout="wide")
st.title("💳 Credit Card Fraud Detection App")

# File uploader
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    # Read the uploaded file
    data = pd.read_csv(uploaded_file)

    # Show sample
    st.subheader("📊 Preview of Uploaded Data")
    st.write(data.head())

    # Remove 'Class' column if present
    if 'Class' in data.columns:
        data = data.drop('Class', axis=1)

    # Scale the input data
    data_scaled = pd.DataFrame(scaler.transform(data), columns=data.columns)

    # Make predictions
    predictions = model.predict(data_scaled)
    probabilities = model.predict_proba(data_scaled)[:, 1]

    # Show prediction results
    result_df = data.copy()
    result_df['Prediction'] = predictions
    result_df['Fraud_Probability'] = probabilities

    st.subheader("🔍 Prediction Results")
    st.write(result_df[['Prediction', 'Fraud_Probability']].head(10))

    # Count of frauds
    fraud_count = np.sum(predictions)
    st.success(f"✅ Total Fraudulent Transactions Detected: {fraud_count}")
