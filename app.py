
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PROFESSIONAL DASHBOARD DESIGN
# --------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FB;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    h1, h2, h3 {
        color: #142B49;
    }
    .hero {
        background: linear-gradient(120deg, #142B49, #245B72);
        padding: 28px;
        border-radius: 16px;
        color: white;
        margin-bottom: 22px;
    }
    .hero h1 {
        color: white;
        margin-bottom: 5px;
    }
    .hero p {
        color: #DCEAF3;
        margin-bottom: 0;
    }
    .note {
        background: #E8F1F7;
        border-left: 5px solid #247BA0;
        padding: 14px;
        border-radius: 8px;
        color: #18344D;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E1E8F0;
        padding: 16px;
        border-radius: 12px;
    }
    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #176B68;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 22px;
        font-weight: 600;
    }
    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #125653;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# CATEGORY LABELS
# Original codes are preserved for model prediction.
# Descriptions are based on german.doc.
# --------------------------------------------------
categories = {
    "checking_account": {
        "A11": "Overdrawn account (below 0 DM)",
        "A12": "Balance from 0 to below 200 DM",
        "A13": "Balance of 200 DM or more / salary assignment",
        "A14": "No checking account"
    },
    "credit_history": {
        "A30": "No previous credits / all paid back duly",
        "A31": "All credits at this bank paid back duly",
        "A32": "Existing credits paid back duly so far",
        "A33": "Delay in paying off in the past",
        "A34": "Critical account / other credits existing"
    },
    "purpose": {
        "A40": "New car",
        "A41": "Used car",
        "A42": "Furniture or equipment",
        "A43": "Radio or television",
        "A44": "Domestic appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A47": "Vacation (dataset label)",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Other purposes"
    },
    "savings_account": {
        "A61": "Below 100 DM",
        "A62": "100 to below 500 DM",
        "A63": "500 to below 1,000 DM",
        "A64": "1,000 DM or more",
        "A65": "Unknown / no savings account"
    },
    "employment": {
        "A71": "Unemployed",
        "A72": "Less than 1 year",
        "A73": "1 to below 4 years",
        "A74": "4 to below 7 years",
        "A75": "7 years or more"
    },
    "personal_status": {
        "A91": "Male: divorced / separated",
        "A92": "Female: divorced / separated / married",
        "A93": "Male: single",
        "A94": "Male: married / widowed",
        "A95": "Female: single"
    },
    "other_debtors": {
        "A101": "None",
        "A102": "Co-applicant",
        "A103": "Guarantor"
    },
    "property": {
        "A121": "Real estate",
        "A122": "Building society savings / life insurance",
        "A123": "Car or other property",
        "A124": "Unknown / no property"
    },
    "other_installment_plans": {
        "A141": "Bank",
        "A142": "Stores",
        "A143": "None"
    },
    "housing": {
        "A151": "Rent",
        "A152": "Own house",
        "A153": "Living rent-free"
    },
    "job": {
        "A171": "Unemployed / unskilled non-resident",
        "A172": "Unskilled resident",
        "A173": "Skilled employee / official",
        "A174": "Management / self-employed / highly qualified"
    },
    "telephone": {
        "A191": "No telephone",
        "A192": "Registered telephone"
    },
    "foreign_worker": {
        "A201": "Yes",
        "A202": "No"
    }
}

# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("credit_risk_model.pkl")


try:
    model = load_model()
except Exception as error:
    st.error(
        "The model could not be loaded. "
        "Please check that credit_risk_model.pkl "
        "is present in the GitHub repository."
    )
    st.stop()

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🏦 Credit Risk Intelligence</h1>
    <p>Machine Learning Based Credit Risk Assessment</p>
    <p> MBA Business Analytics Capstone | Logistic Regression | German Credit Dataset</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="note">
<b>Research prototype:</b> This application estimates the historical
bad-credit classification associated with an applicant profile.
It is intended for educational and analytical purposes only.
It is not a lending approval or rejection system.
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.title("🏦 Project Information")
    st.write("**Project:** Credit Default Risk Scorecard")
    st.write("**Model:** Logistic Regression")
    st.write("**Dataset:** German Credit")
    st.write("**Observations:** 1,000")
    st.write("**Predictor variables:** 20")
    st.divider()
    st.caption("MBA Business Analytics Capstone Project")
    st.caption("IILM University")

# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "👤 Applicant Assessment",
    "📊 Model Insights",
    "⚖️ Methodology & Responsible AI"
])

# --------------------------------------------------
# TAB 1: APPLICANT ASSESSMENT
# --------------------------------------------------
with tab1:
    st.header("Applicant Risk Assessment")
    st.write(
        "Enter the applicant's information below to estimate "
        "the probability of the historical bad-risk class."
    )

    with st.form("applicant_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Financial Information")

            checking_account = st.selectbox(
                "Checking account",
                list(categories["checking_account"]),
                format_func=lambda x: (
                    f"{x} — {categories['checking_account'][x]}"
                )
            )

            duration = st.number_input(
                "Loan duration (months)", 1, 100, 24
            )

            credit_history = st.selectbox(
                "Credit history",
                list(categories["credit_history"]),
                format_func=lambda x: (
                    f"{x} — {categories['credit_history'][x]}"
                )
            )

            purpose = st.selectbox(
                "Loan purpose",
                list(categories["purpose"]),
                format_func=lambda x: (
                    f"{x} — {categories['purpose'][x]}"
                )
            )

            credit_amount = st.number_input(
                "Credit amount (DM)", 1, 100000, 3000
            )

            savings_account = st.selectbox(
                "Savings account",
                list(categories["savings_account"]),
                format_func=lambda x: (
                    f"{x} — {categories['savings_account'][x]}"
                )
            )

            employment = st.selectbox(
                "Employment duration",
                list(categories["employment"]),
                format_func=lambda x: (
                    f"{x} — {categories['employment'][x]}"
                )
            )

            installment_rate = st.selectbox(
                "Installment rate (1–4)",
                [1, 2, 3, 4]
            )

            personal_status = st.selectbox(
                "Personal status and sex",
                list(categories["personal_status"]),
                format_func=lambda x: (
                    f"{x} — {categories['personal_status'][x]}"
                )
            )

            other_debtors = st.selectbox(
                "Other debtors / guarantors",
                list(categories["other_debtors"]),
                format_func=lambda x: (
                    f"{x} — {categories['other_debtors'][x]}"
                )
            )

        with col2:
            st.subheader("Personal & Credit Profile")

            residence_since = st.selectbox(
                "Years at present residence (category)",
                [1, 2, 3, 4]
            )

            property_type = st.selectbox(
                "Property",
                list(categories["property"]),
                format_func=lambda x: (
                    f"{x} — {categories['property'][x]}"
                )
            )

            age = st.number_input(
                "Age (years)", 18, 100, 35
            )

            other_installment_plans = st.selectbox(
                "Other installment plans",
                list(categories["other_installment_plans"]),
                format_func=lambda x: (
                    f"{x} — {categories['other_installment_plans'][x]}"
                )
            )

            housing = st.selectbox(
                "Housing",
                list(categories["housing"]),
                format_func=lambda x: (
                    f"{x} — {categories['housing'][x]}"
                )
            )

            existing_credits = st.selectbox(
                "Existing credits at this bank",
                [1, 2, 3, 4]
            )

            job = st.selectbox(
                "Job category",
                list(categories["job"]),
                format_func=lambda x: (
                    f"{x} — {categories['job'][x]}"
                )
            )

            liable_people = st.selectbox(
                "People liable for maintenance",
                [1, 2]
            )

            telephone = st.selectbox(
                "Telephone",
                list(categories["telephone"]),
                format_func=lambda x: (
                    f"{x} — {categories['telephone'][x]}"
                )
            )

            foreign_worker = st.selectbox(
                "Foreign worker category",
                list(categories["foreign_worker"]),
                format_func=lambda x: (
                    f"{x} — {categories['foreign_worker'][x]}"
                )
            )

        submitted = st.form_submit_button(
            "Calculate Risk Score",
            use_container_width=True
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
            probabilities = model.predict_proba(applicant)[0]

            # Confirm that the model's positive class is class 1.
            classes = list(model.classes_)
            if 1 not in classes:
                st.error(
                    "The saved model does not contain the expected "
                    "bad-risk class (1). Please verify model training."
                )
            else:
                probability = float(probabilities[classes.index(1)])
                threshold = 0.10

                st.divider()
                st.subheader("Risk Assessment Result")

                result_col1, result_col2 = st.columns(2)

                with result_col1:
                    st.metric(
                        "Estimated bad-risk probability",
                        f"{probability:.1%}"
                    )
                    st.progress(probability)

                with result_col2:
                    st.metric(
                        "Candidate review threshold",
                        "10%"
                    )
                    if probability >= threshold:
                        st.warning("Further review recommended")
                    else:
                        st.success("Below candidate review threshold")

                if probability >= threshold:
                    st.warning(
                        "The estimated probability is at or above "
                        "the candidate threshold. This profile should "
                        "not be automatically rejected."
                    )
                else:
                    st.info(
                        "The estimated probability is below the "
                        "candidate threshold. This is not an approval."
                    )

                st.caption(
                    "The threshold is a research candidate based on "
                    "assumed error costs. It requires independent "
                    "validation before any operational use."
                )

                with st.expander("View submitted applicant data"):
                    st.dataframe(applicant, use_container_width=True)

        except Exception:
            st.error(
                "Prediction could not be completed. "
                "Please check the input fields and saved model."
            )

# --------------------------------------------------
# TAB 2: MODEL INSIGHTS
# --------------------------------------------------
with tab2:
    st.header("Model Performance & Business Insights")

    st.write(
        "The following figures are from the project's previously "
        "reported held-out test evaluation. They are evaluation "
        "results, not predictions for the applicant currently entered."
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Test ROC-AUC", "0.804")
    metric2.metric("Test applicants", "200")
    metric3.metric("Historical bad-risk share", "30%")

    st.divider()
    st.subheader("Threshold Comparison")

    comparison = pd.DataFrame({
        "Threshold": ["50%", "10%"],
        "False positives": [16, 94],
        "False negatives": [28, 6],
        "Assumed error cost": [156, 124]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    chart_data = comparison.set_index("Threshold")[
        ["False positives", "False negatives"]
    ]

    st.write("**False-positive and false-negative comparison**")
    st.bar_chart(chart_data)

    cost_data = pd.DataFrame({
        "Threshold": ["50%", "10%"],
        "Cost": [156, 124]
    }).set_index("Threshold")

    st.write("**Assumed business error cost**")
    st.bar_chart(cost_data)

    st.info(
        "The 10% candidate threshold reduced the reported test "
        "error cost from 156 to 124 (20.51%) under the assumed "
        "costs: 1 unit for a false positive and 5 units for a "
        "false negative. However, false positives increased "
        "from 16 to 94. This means substantially more good-risk "
        "applicants would be flagged for further review."
    )

    st.subheader("Interpretation")
    st.write(
        "- ROC-AUC of 0.804 indicates the model's ability to rank "
        "good-risk and bad-risk cases in the test sample."
    )
    st.write(
        "- A lower threshold increases bad-risk recall but also "
        "increases false positives."
    )
    st.write(
        "- Threshold selection depends on business costs and "
        "requires review by decision-makers."
    )

# --------------------------------------------------
# TAB 3: METHODOLOGY & RESPONSIBLE AI
# --------------------------------------------------
with tab3:
    st.header("Methodology")

    st.write("**Dataset:** German Credit dataset")
    st.write("**Observations:** 1,000")
    st.write("**Predictor variables:** 20")
    st.write("**Model:** Logistic Regression")
    st.write("**Evaluation metric:** ROC-AUC")
    st.write("**Candidate threshold:** 10%")

    st.divider()
    st.subheader("Target Variable")

    st.write(
        "The original dataset records two historical credit "
        "classification labels: Good (1) and Bad (2). In the "
        "project, these were mapped to 0 and 1 respectively."
    )

    st.warning(
        "The target is a historical credit classification. "
        "It is not a verified future-default outcome over a "
        "defined time period."
    )

    st.divider()
    st.subheader("Responsible AI & Limitations")

    st.markdown("""
    - **Historical bias:** The model may reproduce patterns and
      biases present in the original dataset.
    - **Sensitive attributes:** Personal status/sex and foreign
      worker information appear in the dataset and raise fairness
      concerns.
    - **Human oversight:** The result must not make automatic
      lending decisions.
    - **External validity:** The dataset is historical and may
      not represent current applicants or lending conditions.
    - **Independent validation:** Further testing, fairness
      assessment and governance are required before operational use.
    - **Privacy:** Do not enter real customer personal or
      confidential financial information into this research prototype.
    """)

    st.divider()
    st.subheader("Project Disclaimer")

    st.write(
        "This application is an educational MBA Business Analytics "
        "capstone prototype. It is not a regulated credit scoring "
        "product, a financial recommendation, or a substitute for "
        "professional underwriting."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()

st.caption(
    "Credit Risk Intelligence | MBA Business Analytics Capstone | "
    "IILM University"
)

st.caption(
    "Research prototype only • Historical classification data • "
    "Human review required"
)
