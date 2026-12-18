import streamlit as st 
import pandas as pd 
import numpy as np 
import joblib 
import shap
import matplotlib.pyplot as plt 

st.set_page_config(
    page_title="SaaS Churn Prediction",
    page_icon="-_-",
    layout="wide"
)

model=joblib.load("churn_model (1).pkl")
model_features=joblib.load("model_features.pkl")

st.title("-_- SaaS Churn Prediction")
st.write("Predict Customer Churn using Mchne learning")

st.divider()


st.subheader("Customer Information")



col1, col2 = st.columns(2)

with col1:
    plan_tier = st.selectbox(
        "Subscription Plan",
        ["Starter", "Growth", "Enterprise"]
    )

    months_active = st.number_input(
        "Months Active", 1, 36, 12
    )

    monthly_spend = st.number_input(
        "Monthly Spend ($)", 29.0, 999.0, 100.0
    )

    seats_purchased = st.number_input(
        "Seats Purchased", 1, 300, 10
    )

    license_utilization_pct = st.slider(
        "License Utilization",
        0.0, 1.0, 0.5
    )

    login_frequency_past_30d = st.slider(
        "Logins in Last 30 Days",
        0, 30, 15
    )

    feature_adoption_pct = st.slider(
        "Feature Adoption",
        0.0, 1.0, 0.5
    )

    avg_session_duration_min = st.number_input(
        "Average Session Duration (Minutes)",
        1.0, 180.0, 30.0
    )

with col2:
    api_error_rate_pct = st.slider(
        "API Error Rate (%)",
        0.0, 10.0, 1.0
    )

    support_tickets_past_30d = st.slider(
        "Support Tickets",
        0, 10, 1
    )

    avg_support_resolution_hours = st.number_input(
        "Support Resolution Time (Hours)",
        0.5, 72.0, 10.0
    )

    payment_delay_days = st.selectbox(
        "Payment Delay (Days)",
        [0, 1, 3, 5, 10, 15, 30]
    )

    failed_payments_past_30d = st.slider(
        "Failed Payments",
        0, 5, 0
    )

    satisfaction_score = st.slider(
        "Satisfaction Score",
        1, 5, 3
    )

    nps_score = st.slider(
        "NPS Score",
        0, 10, 6
    )


st.divider()

if st.button("Predict Customer Churn", type="primary"):

    # Prepare customer information
    customer_data = {
        "months_active": months_active,
        "monthly_spend": monthly_spend,
        "seats_purchased": seats_purchased,
        "license_utilization_pct": license_utilization_pct,
        "login_frequency_past_30d": login_frequency_past_30d,
        "feature_adoption_pct": feature_adoption_pct,
        "avg_session_duration_min": avg_session_duration_min,
        "api_error_rate_pct": api_error_rate_pct,
        "support_tickets_past_30d": support_tickets_past_30d,
        "avg_support_resolution_hours": avg_support_resolution_hours,
        "payment_delay_days": payment_delay_days,
        "failed_payments_past_30d": failed_payments_past_30d,
        "satisfaction_score": satisfaction_score,
        "nps_score": nps_score,
        "plan_tier_Growth": int(plan_tier == "Growth"),
        "plan_tier_Starter": int(plan_tier == "Starter")
    }

    # Convert into DataFrame
    input_df = pd.DataFrame([customer_data])

    # Match training feature order
    input_df = input_df[model_features]

    # Prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    # Display result
    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error(" Customer is likely to churn!")
    else:
        st.success("Customer is likely to stay!")


    
    # SHAP EXPLANATION
   

    st.divider()

    st.subheader("Why did the model make this prediction?")

    try:

        background = joblib.load("shap_background.pkl")

        explainer = shap.LinearExplainer(
            model,
            background
        )

        shap_values = explainer(input_df)

        fig, ax = plt.subplots(figsize=(10, 5))

        shap.plots.waterfall(
            shap_values[0],
            show=False
        )

        st.pyplot(plt.gcf())
        plt.close()

    except Exception as e:

        st.warning(f"SHAP explanation unavailable: {e}")

#Global importance feature
st.divider()

st.subheader("Global Feature Importance")

st.write(
    "This chart shows the feature importance "
    "calculated from the SHAP analysis."
)

try:

    st.image(
        "shap_feature_importance.png",
        caption="SHAP Global Feature Importance",
        use_container_width=True
    )

except Exception:

    st.info("Global SHAP image is not available.")


#FOOTER
st.divider()

st.caption(
    "SaaS Customer Churn Prediction System | "
    "Machine Learning + Explainable AI"
)

st.caption(
    "Educational project using synthetic customer data. "
    "Predictions are not validated on real SaaS customers."
)
