import joblib
import pandas as pd
import streamlit as st

model = joblib.load("best5_model.pkl")
imputer = joblib.load("imputer.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("features.pkl")

st.title("Bank Marketing Prediction")

# إدخالات المستخدم (مثال: job + marital + housing ...)
age = st.number_input("Age", 18, 100)
job = st.selectbox("Job", ["admin.", "blue-collar", "technician", "services"])
marital = st.selectbox("Marital", ["married", "single", "divorced"])
housing = st.selectbox("Housing Loan", ["yes", "no"])
balance = st.number_input("Balance", -5000, 100000)
duration = st.number_input("Duration", 0, 5000)
campaign = st.number_input("Campaign", 1, 50)
previous = st.number_input("Previous", 0, 50)

if st.button("Predict"):
    raw = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "housing": housing,
        "balance": balance,
        "duration": duration,
        "campaign": campaign,
        "previous": previous
    }])

    # One-Hot Encoding زي التدريب
    raw_encoded = pd.get_dummies(raw)

    # إعادة ترتيب الأعمدة عشان تطابق التدريب
    raw_encoded = raw_encoded.reindex(columns=feature_names, fill_value=0)

    # تطبيق نفس الـ imputer + scaler
    raw_imputed = imputer.transform(raw_encoded)
    raw_scaled = scaler.transform(raw_imputed)

    pred = model.predict(raw_scaled)[0]
    st.success("✅ Yes" if pred == 1 else "❌ No")





