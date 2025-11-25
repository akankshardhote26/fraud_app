import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import numpy as np

# ---------------------------------
# PAGE CONFIG (FIRST LINE ONLY)
# ---------------------------------
st.set_page_config(page_title="Fraud Detection App", layout="wide")

# ---------------------------------
# MULTIPLE USERS FROM SECRETS
# ---------------------------------
def get_user_credentials():
    return st.secrets["credentials"]["users"]

# ---------------------------------
# LOGIN PAGE
# ---------------------------------
def login_page():
    st.title("🔐 Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        users = get_user_credentials()

        for u in users:
            if username == u["username"] and password == u["password"]:
                st.session_state["logged_in"] = True
                st.session_state["username"] = username
                st.rerun()

        st.error("❌ Invalid username or password")

# ---------------------------------
# DASHBOARD CONTENT (FRAUD APP)
# ---------------------------------
def fraud_dashboard():
    
    # ---------------- LOAD MODELS ----------------
    preprocessor = joblib.load("preprocessor.joblib")
    rf_model = joblib.load("rf_model.joblib")

    # ---------------- SIDEBAR ----------------
    if st.sidebar.button("Logout"):
        st.session_state.clear()
        st.rerun()

    st.sidebar.title("🛡️ Fraud Detection System")
    menu = st.sidebar.radio(
        "",
        ["🔍 Real-Time Prediction", "📊 Dashboard Overview", "ℹ️ About"]
    )

    # ---------------- HEADER ----------------
    st.markdown(
        """
        <h1 style='text-align:center; color:#4CAF50;'>Fraud Detection Dashboard</h1>
        """,
        unsafe_allow_html=True
    )

    # ----------- REAL-TIME PREDICTION ----------
    if menu == "🔍 Real-Time Prediction":
        st.subheader("Enter Provider Claim Features")

        col1, col2, col3 = st.columns(3)

        with col1:
            n_bene = st.number_input("Number of Beneficiaries", 0, 10000, 50)
            inpatient_claims = st.number_input("Inpatient Claims", 0, 10000, 10)

        with col2:
            in_procs = st.number_input("Unique Inpatient Procedures", 0, 500, 8)
            in_diags = st.number_input("Unique Inpatient Diagnoses", 0, 500, 5)

        with col3:
            outpatient_claims = st.number_input("Outpatient Claims", 0, 10000, 20)
            out_procs = st.number_input("Unique Outpatient Procedures", 0, 500, 15)
            out_diags = st.number_input("Unique Outpatient Diagnoses", 0, 500, 7)

        input_df = pd.DataFrame({
            "n_beneficiaries": [n_bene],
            "n_inpatient_claims": [inpatient_claims],
            "unique_inpatient_procs": [in_procs],
            "unique_inpatient_diags": [in_diags],
            "n_outpatient_claims": [outpatient_claims],
            "unique_outpatient_procs": [out_procs],
            "unique_outpatient_diags": [out_diags]
        })

        if st.button("🔍 Predict Fraud Probability", use_container_width=True):

            X_new = preprocessor.transform(input_df)
            fraud_prob = rf_model.predict_proba(X_new)[0][1]
            decision = "Investigate" if fraud_prob >= 0.5 else "Approve"

            # Metric Cards
            c1, c2, c3 = st.columns(3)
            c1.metric("Fraud Probability", f"{fraud_prob:.2f}")
            c2.metric("Decision Threshold", "0.50")
            c3.metric("Final Decision",
                      "🚨 Investigate" if decision == "Investigate" else "✅ Approve")

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=fraud_prob * 100,
                title={'text': "Fraud Risk (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "red" if fraud_prob >= 0.5 else "green"},
                    'steps': [
                        {'range': [0, 50], 'color': "#A8E6A1"},
                        {'range': [50, 100], 'color': "#FFB3B3"},
                    ],
                }
            ))
            st.plotly_chart(fig, use_container_width=True)

    # ----------- ABOUT ----------
    elif menu == "ℹ️ About":
        st.subheader("About This Application")
        st.write("""
        AI-powered fraud detection system.
        """)

# ---------------------------------
# MAIN APP ROUTER
# ---------------------------------
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if st.session_state["logged_in"]:
    fraud_dashboard()
else:
    login_page()
