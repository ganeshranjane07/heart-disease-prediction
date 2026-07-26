import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# Load trained model
model = joblib.load("heart_model.pkl")

# Title
st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient details below to estimate heart disease risk.")

st.warning(
    "This application is for educational purposes only and is not a medical diagnosis."
)

# User inputs
age = st.number_input("Age", min_value=1, max_value=120, value=40)

sex = st.selectbox(
    "Sex",
    ["M", "F"]
)

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["TA", "ATA", "NAP", "ASY"]
)

resting_bp = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    min_value=0,
    max_value=250,
    value=120
)

cholesterol = st.number_input(
    "Cholesterol (mg/dL)",
    min_value=0,
    max_value=700,
    value=200
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dL",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.number_input(
    "Maximum Heart Rate",
    min_value=40,
    max_value=250,
    value=150
)

exercise_angina = st.selectbox(
    "Exercise-Induced Angina",
    ["N", "Y"],
    format_func=lambda x: "No" if x == "N" else "Yes"
)

oldpeak = st.number_input(
    "Oldpeak",
    min_value=-5.0,
    max_value=10.0,
    value=1.0,
    step=0.1
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)

# Prediction button
if st.button("Predict Heart Disease", type="primary"):

    # Create input in same format as training dataset
    patient_data = pd.DataFrame({
        "Age": [age],
        "Sex": [sex],
        "ChestPainType": [chest_pain],
        "RestingBP": [resting_bp],
        "Cholesterol": [cholesterol],
        "FastingBS": [fasting_bs],
        "RestingECG": [resting_ecg],
        "MaxHR": [max_hr],
        "ExerciseAngina": [exercise_angina],
        "Oldpeak": [oldpeak],
        "ST_Slope": [st_slope]
    })

    # Make prediction
    prediction = model.predict(patient_data)[0]

    # Show result
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")
        