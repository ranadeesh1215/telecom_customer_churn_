import streamlit as st

import pandas as pd
import numpy as np

from tensorflow.keras.models import load_model

import joblib

st.set_page_config(page_title="Telecom Customer Churn Prediction")
st.title("Telecom Customer Churn Prediction")

st.write("Enter customer details to predict whether the customer "
    "is likely to churn.")

model = load_model("telecom_churn_ann.keras")
encoder = joblib.load("telecom_encoder.pkl")
scaler = joblib.load("telecom_scaler.pkl")
columns = joblib.load("telecom_columns.pkl")

cat_cols = columns["cat_cols"]
num_cols = columns["num_cols"]

st.header("Customer Information")

gender = st.selectbox("Gender",["Female", "Male"])

senior_citizen = st.selectbox("Senior Citizen",[0,1])

partner = st.selectbox("Partner",["Yes","No"])

dependents = st.selectbox("Dependents",["Yes","No"])

tenure = st.number_input("Tenure(months)",min_value=0, max_value=100, value=12)

phone_service = st.selectbox("Phone Service",["Yes", "No"])

multiple_lines = st.selectbox("Multiple Lines",["Yes", "No", "No phone service"])

internet_service = st.selectbox("Internet Service",["DSL", "Fiber optic", "No"])

online_security = st.selectbox("Online Security",["Yes", "No", "No internet service"])

online_backup = st.selectbox("Online Backup",["Yes", "No", "No internet service"])

device_protection = st.selectbox("Device Protection",["Yes", "No", "No internet service"])

tech_support = st.selectbox("Tech Support",["Yes", "No", "No internet service"])

streaming_tv = st.selectbox("Streaming TV",["Yes", "No", "No internet service"])

streaming_movies = st.selectbox("Streaming Movies",["Yes", "No", "No internet service"])

contract = st.selectbox("Contract",["Month-to-month","One year","Two year"])

paperless_billing = st.selectbox("Paperless Billing",["Yes", "No"])

payment_method = st.selectbox("Payment Method",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])

monthly_charges = st.number_input("Monthly Charges",min_value=0.0,value=75.50)

total_charges = st.number_input("Total Charges",min_value=0.0,value=900.00)

if st.button("Predict Churn"):
    new_customer = pd.DataFrame({
        'gender': [gender],

        'SeniorCitizen': [senior_citizen],

        'Partner': [partner],

        'Dependents': [dependents],

        'tenure': [tenure],

        'PhoneService': [phone_service],

        'MultipleLines': [multiple_lines],

        'InternetService': [internet_service],

        'OnlineSecurity': [online_security],

        'OnlineBackup': [online_backup],

        'DeviceProtection': [device_protection],

        'TechSupport': [tech_support],

        'StreamingTV': [streaming_tv],

        'StreamingMovies': [streaming_movies],

        'Contract': [contract],

        'PaperlessBilling': [paperless_billing],

        'PaymentMethod': [payment_method],

        'MonthlyCharges': [monthly_charges],

        'TotalCharges': [total_charges]
    })
    
    new_customer_cat = encoder.transform(new_customer[cat_cols])
    new_customer_num = scaler.transform(new_customer[num_cols])
    new_customer_final = np.hstack([new_customer_num,new_customer_cat])
    
    new_probability = model.predict(new_customer_final,verbose=0)
     
    probability = new_probability[0][0]
     
    st.subheader("Prediction Result")
     
    st.write(f"churn Probability:{float(probability):.4f}")
     
    st.progress(float(probability))
     
    if probability >= 0.5:
        st.error("Predicted Churn: YES")
    else:
        st.success("Predicted Churn: NO")
     