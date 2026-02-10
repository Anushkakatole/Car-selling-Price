import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Car Selling Price Predictor",
    page_icon="🚗",
    layout="centered"
)

st.title("🚗 Car Selling Price Prediction")
st.write("Predict the **selling price of a car** using a Decision Tree Regression model.")

# ---------------- Load Model ----------------
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "best_decision_tree_model.pkl")
    return joblib.load(model_path)

model = load_model()

# ---------------- User Inputs ----------------
st.subheader("🔧 Enter Car Details")

year = st.number_input("📅 Year of Purchase", min_value=1990, max_value=2025, value=2015)

present_price = st.number_input(
    "💰 Present Showroom Price (in Lakhs)",
    min_value=0.0,
    max_value=50.0,
    step=0.1
)

kms_driven = st.number_input(
    "🛣️ Kilometers Driven",
    min_value=0,
    max_value=500000,
    step=500
)

owner = st.selectbox(
    "👤 Number of Previous Owners",
    [0, 1, 2, 3]
)

fuel_type = st.selectbox(
    "⛽ Fuel Type",
    ["Petrol", "Diesel", "CNG"]
)

seller_type = st.selectbox(
    "🏷️ Seller Type",
    ["Dealer", "Individual"]
)

transmission = st.selectbox(
    "⚙️ Transmission",
    ["Manual", "Automatic"]
)

# ---------------- Feature Engineering ----------------
# Create input dataframe
input_data = pd.DataFrame({
    "Year": [year],
    "Present_Price": [present_price],
    "Kms_Driven": [kms_driven],
    "Owner": [owner],
    "Fuel_Type": [fuel_type],
    "Seller_Type": [seller_type],
    "Transmission": [transmission]
})

# One-hot encoding (must match training)
input_data = pd.get_dummies(input_data, drop_first=True)

# Ensure all training columns exist
model_features = model.feature_names_in_

for col in model_features:
    if col not in input_data.columns:
        input_data[col] = 0

# Reorder columns
input_data = input_data[model_features]

# ---------------- Prediction ----------------
st.divider()

if st.button("🔍 Predict Selling Price"):
    prediction = model.predict(input_data)[0]

    st.success(f"💵 Estimated Selling Price: **₹ {prediction:.2f} Lakhs**")

    st.caption("⚠️ This is an ML-based estimate. Actual price may vary based on market conditions.")

# ---------------- Footer ----------------
st.divider()
st.markdown(
    "Made with ❤️ using **Decision Tree Regression & Streamlit**"
)
