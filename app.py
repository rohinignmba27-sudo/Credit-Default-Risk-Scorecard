
import streamlit as st
import pandas as pd
import joblib

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Credit Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# 2. PROFESSIONAL DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #F4F7FB;
        color: #172B45;
    }

    .block-container {
        max-width: 1450px;
        padding: 2rem 3rem 2rem 3rem;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    header {
        background: transparent !important;
    }

    .hero {
        background: linear-gradient(115deg, #10243E 0%, #173F5F 60%, #176B72 100%);
        padding: 34px 38px;
        border-radius: 18px;
        margin-bottom: 24px;
        box-shadow: 0 8px 28px rgba(16, 36, 62, 0.13);
    }

    .hero-eyebrow {
        color: #9ED9D3;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: 34px !important;
        font-weight: 800 !important;
        margin: 10px 0 7px 0 !important;
    }

    .hero-subtitle {
        color: #D6E4EF;
        font-size: 15px;
        margin: 0;
    }

    .hero-meta {
        color: #B5CDD9;
        font-size: 12px;
        margin-top: 18px;
    }

    .section-heading {
        color: #17324F;
        font-size: 21px;
        font-weight: 700;
        margin: 12px 0 5px 0;
    }

    .section-caption {
        color: #718096;
        font-size: 13px;
        margin-bottom: 18px;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5EBF2;
        border-radius: 13px;
        padding: 17px 18px;
        box-shadow: 0 3px 12px rgba(25, 48, 75, 0.035);
    }

    div[data-testid="stMetricLabel"] {
        color: #718096;
        font-size: 12px;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #17324F;
        font-weight: 800;
    }

    div[data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid #E5EBF2;
        border-radius: 15px;
        padding: 22px;
    }

    div[data-testid="stSelectbox"] label,
    div[data-testid="stNumberInput"] label {
        color: #344A62;
        font-weight: 600;
        font-size: 13px;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background: #176B68;
        color: white;
        border: 0;
        border-radius: 9px;
        padding: 12px 20px;
        font-weight: 700;
        min-height: 45px;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background: #125653;
        color: white;
        border: 0;
    }

    .result-panel {
        background: #FFFFFF;
        border: 1px solid #E2EAF1;
        border-radius: 16px;
        padding: 25px;
        margin-top: 20px;
    }

    .result-label {
        color: #718096;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .result-score {
        color: #17324F;
        font-size: 42px;
        font-weight: 800;
        margin: 7px 0;
    }

    .result-description {
        color: #718096;
        font-size: 13px;
    }

    .status-review {
        background: #FFF5E8;
        color: #A45A13;
        border: 1px solid #F5D7AD;
        border-radius: 9px;
        padding: 12px 15px;
        font-weight: 700;
    }

    .status-low {
        background: #EAF6F1;
        color: #176B54;
        border: 1px solid #C6E6D8;
        border-radius: 9px;
        padding: 12px 15px;
        font-weight: 700;
    }

    .notice {
        background: #EAF1F7;
        border-left: 4px solid #3C7D9B;
        padding: 12px 16px;
        border-radius: 7px;
        color: #34516A;
        font-size: 12px;
        margin-top: 14px;
    }

    .footer {
        color: #8492A3;
        font-size: 11px;
        text-align: center;
        padding: 22px 0 5px 0;
    }

    div[data-testid="stTabs"] button {
        font-weight: 700;
    }

    hr {
        border-color: #E2EAF1;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# 3. CATEGORY LABELS
# Original codes are passed to the model internally.
# =========================================================

categories = {
    "checking_account": {
        "A11": "Overdrawn account (below 0 DM)",
        "A12": "0 to below 200 DM",
        "A13": "200 DM or more / salary assignment",
        "A14": "No checking account"
    },
    "credit_history": {
        "A30": "No previous credits / all paid back",
        "A31": "All credits at this bank paid back",
        "A32": "Existing credits paid back so far",
        "A33": "Payment delays in the past",
        "A34": "Critical account / other credits"
    },
    "purpose": {
        "A40": "New car",
        "A41": "Used car",
        "A42": "Furniture / equipment",
        "A43": "Radio / television",
        "A44": "Domestic appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A47": "Vacation (dataset category)",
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
        "A122": "Savings agreement / life insurance",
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

# =========================================================
# 4. MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load("credit_risk_model.pkl")

try:
    model = load_model()
except Exception:
    st.error(
        "Unable to load the saved model. "
        "Please check the model file and package versions."
    )
    st.stop()

# =========================================================
# 5. HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">MBA Business Analytics · IILM</div>
    <h1>Credit Risk Intelligence</h1>
    <p class="hero-subtitle">
        An analytical decision-support interface for historical
        credit risk classification.
    </p>
    <div class="hero-meta">
        LOGISTIC REGRESSION &nbsp; • &nbsp;
        GERMAN CREDIT DATASET &nbsp; • &nbsp;
        MACHINE LEARNING
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 6. EXECUTIVE KPI STRIP
# =========================================================

k1, k2, k3, k4 = st.columns(4)

k1.metric("Dataset observations", "1,000")
k2.metric("Model predictors", "20")
k3.metric("Test ROC-AUC", "0.804")
k4.metric("Candidate threshold", "10%")

st.markdown(
    '<div class="notice">Educational research prototype. '
    'The model estimates a historical credit classification; '
    'it does not approve or reject loan applications.</div>',
    unsafe_allow_html=True
)

st.write("")

# =========================================================
# 7. MAIN NAVIGATION
# =========================================================

tab1, tab2 = st.tabs([
    "  Applicant Assessment  ",
    "  Model Performance  "
])

# =========================================================
# 8. APPLICANT ASSESSMENT
# =========================================================

with tab1:

    st.markdown(
        '<div class="section-heading">Applicant Assessment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">Enter the applicant profile '
        'to calculate the model-estimated probability of the '
        'historical bad-risk class.</div>',
        unsafe_allow_html=True
    )

    def category_input(label, field):
        codes = list(categories[field].keys())
        return st.selectbox(
            label,
            codes,
            format_func=lambda code:
                categories[field][code]
        )

    with st.form("credit_application_form"):

        left, right = st.columns(2, gap="large")

        with left:
            st.subheader("Financial Profile")

            checking_account = category_input(
                "Checking account", "checking_account"
            )

            duration = st.number_input(
                "Loan duration (months)",
                min_value=1, max_value=100, value=24
            )

            credit_history = category_input(
                "Credit history", "credit_history"
            )

            purpose = category_input(
                "Loan purpose", "purpose"
            )

            credit_amount = st.number_input(
                "Credit amount (DM)",
                min_value=1, max_value=100000, value=3000
            )

            savings_account = category_input(
                "Savings account", "savings_account"
            )

            employment = category_input(
                "Employment duration", "employment"
            )

            installment_rate = st.selectbox(
                "Installment rate category",
                [1, 2, 3, 4]
            )

            other_installment_plans = category_input(
                "Other installment plans",
                "other_installment_plans"
            )

        with right:
            st.subheader("Applicant Profile")

            residence_since = st.selectbox(
                "Years at present residence (category)",
                [1, 2, 3, 4]
            )

            property_type = category_input(
                "Property", "property"
            )

            age = st.number_input(
                "Age (years)",
                min_value=18, max_value=100, value=35
            )

            housing = category_input(
                "Housing", "housing"
            )

            existing_credits = st.selectbox(
                "Existing credits at this bank",
                [1, 2, 3, 4]
            )

            job = category_input(
                "Job category", "job"
            )

            liable_people = st.selectbox(
                "People liable for maintenance",
                [1, 2]
            )

            telephone = category_input(
                "Telephone", "telephone"
            )

            other_debtors = category_input(
                "Other debtors / guarantors",
                "other_debtors"
            )

            personal_status = category_input(
                "Personal status and sex",
                "personal_status"
            )

            foreign_worker = category_input(
                "Foreign worker category",
                "foreign_worker"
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
            model_classes = list(model.classes_)

            if 1 not in model_classes:
                st.error(
                    "Expected historical bad-risk class 1 "
                    "was not found in the saved model."
                )
            else:
                probability = float(
                    probabilities[model_classes.index(1)]
                )

                threshold = 0.10

                st.markdown(
                    '<div class="result-panel">',
                    unsafe_allow_html=True
                )

                st.markdown(
                    '<div class="result-label">'
                    'MODEL RISK ESTIMATE</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="result-score">'
                    f'{probability:.1%}</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    "Estimated probability of the historical "
                    "bad-risk class"
                )

                st.progress(probability)

                if probability >= threshold:
                    st.markdown(
                        '<div class="status-review">'
                        'Further review recommended'
                        '</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        '<div class="status-low">'
                        'Below the candidate review threshold'
                        '</div>',
                        unsafe_allow_html=True
                    )

                st.write("")
                a, b = st.columns(2)

                a.metric(
                    "Estimated bad-risk probability",
                    f"{probability:.1%}"
                )

                b.metric(
                    "Candidate review threshold",
                    "10.0%"
                )

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    "The 10% threshold is a research candidate "
                    "based on assumed error costs. It is not an "
                    "automatic lending rule or approval decision."
                )

                with st.expander("View applicant input summary"):
                    readable = applicant.copy()

                    for field, mapping in categories.items():
                        if field in readable.columns:
                            readable[field] = readable[field].map(
                                mapping
                            )

                    st.dataframe(
                        readable,
                        use_container_width=True,
                        hide_index=True
                    )

        except Exception:
            st.error(
                "Prediction failed. Please check the saved model, "
                "input columns and package compatibility."
            )

# =========================================================
# 9. MODEL PERFORMANCE
# =========================================================

with tab2:

    st.markdown(
        '<div class="section-heading">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">Reported held-out test '
        'results and the business-cost comparison from the '
        'project analysis.</div>',
        unsafe_allow_html=True
    )

    p1, p2, p3 = st.columns(3)

    p1.metric("ROC-AUC", "0.804")
    p2.metric("Recall at 10%", "90%")
    p3.metric("Reported cost reduction", "20.51%")

    st.divider()

    st.subheader("Business Threshold Comparison")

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

    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.write("**Classification errors**")

        error_chart = comparison.set_index("Threshold")[
            ["False positives", "False negatives"]
        ]

        st.bar_chart(error_chart)

    with chart_right:
        st.write("**Assumed business error cost**")

        cost_chart = comparison.set_index("Threshold")[
            ["Assumed error cost"]
        ]

        st.bar_chart(cost_chart)

    st.divider()

    st.subheader("Business Interpretation")

    st.write(
        "The candidate 10% threshold reduced the reported "
        "test error cost from 156 to 124 under the project's "
        "assumed error costs."
    )

    st.warning(
        "The lower threshold also increased false positives "
        "from 16 to 94. This means substantially more good-risk "
        "applicants would be flagged for review. Threshold "
        "selection involves a business trade-off."
    )

    st.caption(
        "Reported results are from the project's earlier "
        "evaluation. They should be checked against the final "
        "notebook before formal submission."
    )

# =========================================================
# 10. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    CREDIT RISK INTELLIGENCE &nbsp; | &nbsp;
    MBA BUSINESS ANALYTICS CAPSTONE &nbsp; | &nbsp;
    IILM UNIVERSITY
    <br>
    Educational research prototype · Human review required
</div>
""", unsafe_allow_html=True)
