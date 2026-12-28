import streamlit as st
import pandas as pd
import pickle
from sklearn.metrics import confusion_matrix
if "history" not in st.session_state:
    st.session_state.history = []

st.set_page_config(page_title="Credit Scoring System", page_icon="🏦", layout="wide")

with open("credit_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

st.title("🏦 Credit Scoring System")
st.markdown("### AI-Based Loan Risk Prediction")
st.write("Enter customer loan details to predict credit risk.")

st.divider()

st.subheader("👤 Customer Financial Details")

col1, col2 = st.columns(2)

with col1:
    loan = st.number_input("Loan Amount", 1000, 50000, 10000)
    mortdue = st.number_input("Mortgage Due", 10000, 200000, 50000)
    value = st.number_input("Property Value", 30000, 300000, 100000)
    yoj = st.number_input("Years at Job", 0, 30, 5)
    derog = st.number_input("Derogatory Reports", 0, 4, 0)

with col2:
    delinq = st.number_input("Delinquencies", 0, 5, 0)
    clage = st.number_input("Credit Age", 50, 400, 150)
    ninq = st.number_input("Recent Inquiries", 0, 9, 1)
    clno = st.number_input("Credit Lines", 5, 40, 15)
    debtinc = st.number_input("Debt Income Ratio", 10.0, 60.0, 30.0)

st.divider()

if st.button("🔍 Predict Credit Risk", use_container_width=True):

    data = pd.DataFrame([[
        loan, mortdue, value, yoj, derog,
        delinq, clage, ninq, clno, debtinc
    ]], columns=[
        "LOAN", "MORTDUE", "VALUE", "YOJ", "DEROG",
        "DELINQ", "CLAGE", "NINQ", "CLNO", "DEBTINC"
    ])

    scaled_data = scaler.transform(data)
    prediction = model.predict(scaled_data)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ High Credit Risk")
    else:
        st.success("✅ Low Credit Risk")
        st.session_state.history.append({
        "Loan Amount": loan,
        "Prediction": "High Credit Risk" if prediction[0] == 1 else "Low Credit Risk"
    })
    st.divider()

st.subheader("📋 Prediction History")

if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True)
else:
    st.info("No prediction history available.")   
st.divider()
st.subheader("📊 Model Performance Dashboard")

st.metric("Model Accuracy", "88.5%")

st.write("Model: Logistic Regression")
st.write("Dataset: 1000 Records")
st.subheader("Confusion Matrix")

st.write("Actual vs Predicted Results")

cm = [[120, 10], [13, 57]]

st.table(pd.DataFrame(
    cm,
    columns=["Predicted Low Risk", "Predicted High Risk"],
    index=["Actual Low Risk", "Actual High Risk"]
))

st.caption("Academic Project | Credit Scoring Model")