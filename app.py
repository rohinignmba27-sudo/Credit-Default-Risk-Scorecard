
import streamlit as st
import pandas as pd
import joblib

# Page setup
st.set_page_config(
    page_title="Credit Risk Scorecard",
    page_icon="🏦",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("credit_risk_model.pkl")

model = load_model()

st.title("🏦 Credit Default Risk Scorecard")
st.write(
    "A machine-learning decision-support tool using the "
    "German Credit dataset."
)

st.info(
    "This tool estimates the historical bad-risk class. "
    "It is a research prototype, not an actual lending decision system."
)

st.header("Applicant Information")

with st.form("applicant_form"):

    col1, col2 = st.columns(2)

    with col1:
        checking_account = st.selectbox(
            "Checking account",
            ["A11", "A12", "A13", "A14"]
        )

        duration = st.number_input(
            "Loan duration (months)", 1, 100, 24
        )

        credit_history = st.selectbox(
            "Credit history",
            ["A30", "A31", "A32", "A33", "A34"]
        )

        purpose = st.selectbox(
            "Loan purpose",
            ["A40", "A41", "A42", "A43", "A44",
             "A45", "A46", "A47", "A48", "A49", "A410"]
        )

        credit_amount = st.number_input(
            "Credit amount (DM)", 1, 100000, 3000
        )

        savings_account = st.selectbox(
            "Savings account",
            ["A61", "A62", "A63", "A64", "A65"]
        )

        employment = st.selectbox(
            "Employment duration",
            ["A71", "A72", "A73", "A74", "A75"]
        )

        installment_rate = st.selectbox(
            "Installment rate (1–4)",
            [1, 2, 3, 4]
        )

        personal_status = st.selectbox(
            "Personal status and sex category",
            ["A91", "A92", "A93", "A94", "A95"]
        )

        other_debtors = st.selectbox(
            "Other debtors / guarantors",
            ["A101", "A102", "A103"]
        )

    with col2:
        residence_since = st.selectbox(
            "Years at present residence (category)",
            [1, 2, 3, 4]
        )

        property_type = st.selectbox(
            "Property",
            ["A121", "A122", "A123", "A124"]
        )

        age = st.number_input(
            "Age (years)", 18, 100, 35
        )

        other_installment_plans = st.selectbox(
            "Other installment plans",
            ["A141", "A142", "A143"]
        )

        housing = st.selectbox(
            "Housing",
            ["A151", "A152", "A153"]
        )

        existing_credits = st.selectbox(
            "Existing credits at this bank",
            [1, 2, 3, 4]
        )

        job = st.selectbox(
            "Job category",
            ["A171", "A172", "A173", "A174"]
        )

        liable_people = st.selectbox(
            "People liable for maintenance",
            [1, 2]
        )

        telephone = st.selectbox(
            "Telephone",
            ["A191", "A192"]
        )

        foreign_worker = st.selectbox(
            "Foreign worker category",
            ["A201", "A202"]
        )

    submitted = st.form_submit_button(
        "Calculate Risk Score"
    )

if submitted:

    applicant = pd.DataFrame([{
        "checking_account": checking_account,
        "duration": duration,
        "credit_history": credit_history,
        "purpose": purpose,
        "credit_amount": credit_amount,
        "savings_account": savings_account,
        "employment": employment,
        "installment_rate": installment_rate,
        "personal_status": personal_status,
        "other_debtors": other_debtors,
        "residence_since": residence_since,
        "property": property_type,
        "age": age,
        "other_installment_plans": other_installment_plans,
        "housing": housing,
        "existing_credits": existing_credits,
        "job": job,
        "liable_people": liable_people,
        "telephone": telephone,
        "foreign_worker": foreign_worker
    }])

    try:
        probability = model.predict_proba(applicant)[0][1]

        st.header("Risk Assessment")

        st.metric(
            "Estimated bad-risk probability",
            f"{probability:.1%}"
        )

        st.progress(float(probability))

        # Candidate threshold selected during project analysis
        threshold = 0.10

        if probability >= threshold:
            st.warning(
                "Further review recommended. "
                "The estimated probability is at or above "
                "the candidate 10% threshold."
            )
        else:
            st.success(
                "Below the candidate 10% review threshold. "
                "This is not an approval decision."
            )

        st.caption(
            "The 10% threshold is a research candidate based "
            "on the project's assumed error costs. It must "
            "not be used as an automatic lending rule."
        )

    except Exception as e:
        st.error(f"Prediction could not be completed: {e}")

st.divider()

st.subheader("About this project")

st.write(
    "Model: Logistic Regression | "
    "Dataset: German Credit | "
    "Evaluation metric: ROC-AUC"
)

st.write(
    "The dataset contains historical credit classifications. "
    "Its results may not represent future default behaviour. "
    "The model may reflect historical biases and requires "
    "independent validation and human oversight."
)
