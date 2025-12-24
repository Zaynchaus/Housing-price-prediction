import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load artifacts
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# Load original dataset (for UI)
df = pd.read_csv("housing.csv")

target = "median_house_value"

categorical_cols = df.select_dtypes(include="object").columns.tolist()
numeric_cols = df.drop(columns=[target]).select_dtypes(exclude="object").columns.tolist()

st.set_page_config(page_title="Housing Price Prediction", layout="centered")
st.title(" Housing Price Prediction")

st.write("Enter house details to predict the price")

user_input = {}

# Numeric inputs
for col in numeric_cols:
    user_input[col] = st.number_input(
        col,
        value=float(df[col].median())
    )

# Categorical inputs
for col in categorical_cols:
    user_input[col] = st.selectbox(
        col,
        df[col].unique().tolist()
    )

if st.button("Predict Price"):
    input_df = pd.DataFrame([user_input])

    # Encode categorical columns
    input_df = pd.get_dummies(input_df)

    # Align with training columns
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)

    st.success(f"💰 Predicted House Price: ₹ {prediction[0]:,.2f}")
