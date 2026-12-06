
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="CUSTOMER CHURN PREDICTION",
    page_icon="📊",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #ffffff;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Header */
.header {
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 18px;
}

.header-icon {
    font-size: 38px;
    background: #F1F1F1;
    padding: 12px;
    border-radius: 10px;
}

.header-text {
    border-left: 3px solid #222222;
    padding-left: 16px;
}

.header-text h1 {
    color: #173b50;
    font-size: 26px;
    margin: 0;
}

/* Divider */
hr {
    border: none;
    border-top: 2px solid #222222;
    margin-bottom: 25px;
}

/* Form title */
.form-title {
    color: #173b50;
    font-size: 21px;
    font-weight: 600;
    margin-bottom: 5px;
}

/* Form container */
div[data-testid="stForm"] {
    border: 1px solid #E5E5E5;
    border-radius: 12px;
    padding: 24px;
    background: rgba(255, 255, 255, 0.96);
    backdrop-filter: blur(2px);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] input {
    border-radius: 7px;
}

/* Black Predict Button */
div[data-testid="stFormSubmitButton"] > button {
    background-color: #222222 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px;
    height: 45px;
    font-weight: 600;
    transition: background-color 0.2s ease;
}

div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #000000 !important;
    color: white !important;
}

/* Hide input instructions */
div[data-testid="InputInstructions"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)


# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("churn_pipeline.pkl")


try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# Header
st.markdown("""
<div class="header">
    <div class="header-icon">📊</div>
    <div class="header-text">
        <h1>CUSTOMER CHURN PREDICTION</h1>
    </div>
</div>
<hr>
""", unsafe_allow_html=True)


# Customer Information Form
with st.container(border=True):

    st.markdown(
        '<div class="form-title">Customer Information</div>',
        unsafe_allow_html=True
    )

    st.caption("* All fields are required.")

    with st.form("customer_form"):

        # All six fields in ONE column

        contract = st.selectbox(
            "Contract *",
            ["Month-to-month", "One year", "Two year"],
            index=None,
            placeholder="Select contract"
        )

        gender = st.selectbox(
            "Gender *",
            ["Female", "Male"],
            index=None,
            placeholder="Select gender"
        )

        tenure = st.number_input(
            "Tenure (Months) *",
            min_value=0,
            step=1,
            value=None,
            placeholder="Enter tenure"
        )

        monthlycharges = st.number_input(
            "Monthly Charges ($) *",
            min_value=0.0,
            step=0.01,
            value=None,
            format="%.2f",
            placeholder="Enter monthly charges"
        )

        totalcharges = st.number_input(
            "Total Charges ($) *",
            min_value=0.0,
            step=0.01,
            value=None,
            format="%.2f",
            placeholder="Enter total charges"
        )

        onlinesecurity = st.selectbox(
            "Online Security *",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select option"
        )

        # Predict button
        submitted = st.form_submit_button(
            "📈 Predict Churn",
            use_container_width=True
        )


# Prediction
if submitted:

    if (
        gender is None
        or tenure is None
        or totalcharges is None
        or contract is None
        or monthlycharges is None
        or onlinesecurity is None
    ):

        st.error("Please complete all required fields.")

    else:

        # Default values for remaining features
        customer = {
            "gender": gender,
            "seniorcitizen": 0,
            "partner": "No",
            "dependents": "No",
            "tenure": int(tenure),
            "phoneservice": "Yes",
            "multiplelines": "No",
            "internetservice": "Fiber optic",
            "onlinesecurity": onlinesecurity,
            "onlinebackup": "No",
            "deviceprotection": "No",
            "techsupport": "No",
            "streamingtv": "Yes",
            "streamingmovies": "Yes",
            "contract": contract,
            "paperlessbilling": "Yes",
            "paymentmethod": "Electronic check",
            "monthlycharges": float(monthlycharges),
            "totalcharges": float(totalcharges)
        }

        # Convert input into DataFrame
        input_data = pd.DataFrame([customer])

        try:

            # Make prediction
            prediction = model.predict(input_data)[0]

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("⚠️ Customer is likely to Churn.")
            else:
                st.success("✅ Customer is likely to Stay.")

            # Display churn probability
            if hasattr(model, "predict_proba"):

                probability = model.predict_proba(input_data)[0][1]

                st.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

        except Exception as e:
            st.error(f"Prediction error: {e}")
