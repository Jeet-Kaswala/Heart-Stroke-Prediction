import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("heart_disease_logistic_model.pkl")
scaler = joblib.load("heart_disease_scaler.pkl")
features = joblib.load("heart_disease_features.pkl")

st.title("Heart Attack Prediction System")
st.markdown("Provide the Following Medical Details to Predict the Risk of Heart Attack")

age = st.slider("Age", 1, 100, 25)
sex = st.selectbox("Sex", ["Male","Female"])
restingBP =  st.number_input("Resting Blood Pressure (in mm Hg)", min_value=50, max_value=250, value=120)
chestPainType = st.selectbox("Chest Pain Type", ["ASY", "NSP", "ATA", "TA"])
restingECG = st.selectbox("Resting ECG", ["Normal", "LVH", "ST"])
cholesterol = st.number_input("Cholesterol (in mg/dl)", min_value=100, max_value=600, value=200)
fastingBS = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
maxHR = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
exerciseAngina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
oldpeak = st.number_input("Oldpeak (ST depression induced by exercise)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
st_slope = st.selectbox("Slope of the peak exercise ST segment", ["Up", "Flat", "Down"])

if st.button("Predict Heart Attack Risk"):
    input_data = pd.DataFrame({
        'Age': age,
        'Sex': 1 if sex == "Male" else 0,
        'RestingBP': restingBP,
        'ChestPainType_' + chestPainType: 1,
        'Cholesterol': cholesterol,
        'FastingBS': 1 if fastingBS == "Yes" else 0,
        'MaxHR': maxHR,
        'ExerciseAngina': 1 if exerciseAngina == "Yes" else 0,
        'Oldpeak': oldpeak,
        'ST_Slope' : 0 if st_slope == "Down" else (1 if st_slope == "Flat" else 2),
        'RestingECG_' + restingECG: 1
    }, index=[0])

    for feature in features:
        if feature not in input_data.columns:
            input_data[feature] = 0

    input_data = input_data[features]
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("❌ High Risk of Heart Attack")
    else:
        st.success("✅ Low Risk of Heart Attack")