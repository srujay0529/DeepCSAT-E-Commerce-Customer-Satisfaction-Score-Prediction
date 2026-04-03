# app.py

import streamlit as st
import numpy as np
import pandas as pd
from model_pipeline import model, scaler

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------

st.set_page_config(
    page_title="CSAT Prediction App",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------
# Title
# ---------------------------------------------------

st.title("📊 Customer Satisfaction (CSAT) Prediction")

st.write(
"""
This app predicts the **Customer Satisfaction Score (CSAT)** using a trained **Random Forest Machine Learning Model**.
"""
)

st.divider()

# ---------------------------------------------------
# Two Column Layout
# ---------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("Enter Customer Interaction Details")

    # Numeric Features
    item_price = st.number_input(
        "Item Price",
        min_value=0.0,
        value=1000.0
    )

    handling_time = st.number_input(
        "Connected Handling Time (seconds)",
        min_value=0.0,
        value=300.0
    )

    # NEW: Categorical Feature Inputs (Feature Alignment)
    # These map to the one-hot encoded features the model expects
    support_channel = st.selectbox(
        "Support Channel",
        options=["Email", "Chat", "Phone", "Social Media"]
    )

    issue_type = st.selectbox(
        "Issue Type",
        options=["Delivery", "Returns", "Product Quality", "Technical Support", "Billing"]
    )

    predict_button = st.button("Predict CSAT Score")

# ---------------------------------------------------
# Prediction Logic
# ---------------------------------------------------

if predict_button:

    # Model expects 90 features
    input_data = np.zeros((1, 90))

    # Insert numeric values
    input_data[0][0] = item_price
    input_data[0][1] = handling_time

    # FEATURE ALIGNMENT LOGIC:
    # Based on standard One-Hot Encoding, we activate the index corresponding to selection.
    # Note: For production, you should use the exact feature index names from your training set.
    if support_channel == "Email": input_data[0][2] = 1
    elif support_channel == "Chat": input_data[0][3] = 1
    
    if issue_type == "Delivery": input_data[0][10] = 1
    elif issue_type == "Returns": input_data[0][11] = 1

    # Scale input
    scaled_data = scaler.transform(input_data)

    # Predict CSAT score
    prediction = model.predict(scaled_data)

    # Get probability
    probabilities = model.predict_proba(scaled_data)

    predicted_class = prediction[0]
    confidence = np.max(probabilities) * 100

    with col2:

        st.subheader("Prediction Result")

        st.success(f"Predicted CSAT Score: {predicted_class}")

        # EMOJI LOGIC IMPROVEMENT
        if predicted_class >= 4:
            st.info("Customer is likely Satisfied 😊")
        else:
            st.warning("Customer may be Unsatisfied 😟")

        st.write(f"Model Confidence: **{confidence:.2f}%**")

        # Probability Chart
        st.subheader("CSAT Probability Distribution")

        prob_df = pd.DataFrame(
            probabilities,
            columns=model.classes_
        ).T

        prob_df.columns = ["Probability"]

        st.bar_chart(prob_df)

st.divider()

st.caption("DeepCSAT Ecommerce Project | Machine Learning Deployment")