import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ============================================================
# CREDIT RISK INTELLIGENCE | IILM UNIVERSITY
# Educational prototype using the UCI German Credit dataset.
# IMPORTANT: this predicts the dataset's historical bad-risk
# class, not a verified future default over a defined time period.
# ============================================================

st.set_page_config(
    page_title="Credit Risk Intelligence | IILM",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------- DESIGN -------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #F4F7FB; color: #172B45; }
    .block-container { max-width: 1450px; padding: 1.8rem 2.6rem 2rem; }
    #MainMenu, footer { visibility: hidden; }
    .hero { background: linear-gradient(115deg,#10243E 0%,#173F5F 60%,#176B72 100%);
        padding: 34px 38px; border-radius: 18px; margin-bottom: 22px;
        box-shadow: 0 8px 28px rgba(16,36,62,.13); }
    .hero-eyebrow { color:#9ED9D3; font-size:12px; font-weight:800; letter-spacing:2px; }
    .hero h1 { color:#fff !important; font-size:34px !important; font-weight:800 !important; margin:10px 0 7px !important; }
    .hero-subtitle { color:#D6E4EF; font-size:15px; margin:0; }
    .hero-meta { color:#B5CDD9; font-size:12px; margin-top:17px; letter-spacing:.5px; }
    .section-title { color:#17324F; font-size:22px; font-weight:800; margin:8px 0 3px; }
    .section-subtitle { color:#718096; font-size:13px; margin-bottom:16px; }
    div[data-testid="stMetric"] { background:#fff; border:1px solid #E5EBF2; border-radius:13px;
        padding:16px 18px; box-shadow:0 3px 12px rgba(25,48,75,.035); }
    div[data-testid="stMetricLabel"] { color:#718096; font-size:12px; font-weight:600; }
    div[data-testid="stMetricValue"] { color:#17324F; font-weight:800; }
    div[data-testid="stForm"] { background:#fff; border:1px solid #E5EBF2; border-radius:15px; padding:20px; }
    .notice { background:#EAF1F7; border-left:4px solid #3C7D9B; padding:12px 16px;
        border-radius:7px; color:#34516A; font-size:12px; margin:12px 0 18px; }
    .footer { color:#8492A3; font-size:11px; text-align:center; padding:24px 0 4px; }
    div.stButton > button, div.stFormSubmitButton > button { background:#176B68; color:#fff;
        border:0; border-radius:9px; min-height:44px; font-weight:700; }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover { background:#125653; color:#fff; }
    div[data-testid="stTabs"] button { font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- CATEGORY LABELS -------------------
CATEGORIES = {
    "checking_account": {"A11":"Overdrawn / below 0 DM", "A12":"0 to below 200 DM", "A13":"200 DM or more / salary assignment", "A14":"No checking account"},
    "credit_history": {"A30":"No previous credits / all paid back", "A31":"All credits at this bank paid back", "A32":"Existing credits paid back so far", "A33":"Payment delays in the past", "A34":"Critical account / other credits"},
    "purpose": {"A40":"New car", "A41":"Used car", "A42":"Furniture / equipment", "A43":"Radio / television", "A44":"Domestic appliances", "A45":"Repairs", "A46":"Education", "A47":"Vacation (dataset category)", "A48":"Retraining", "A49":"Business", "A410":"Other purposes"},
    "savings_account": {"A61":"Below 100 DM", "A62":"100 to below 500 DM", "A63":"500 to below 1,000 DM", "A64":"1,000 DM or more", "A65":"Unknown / no savings account"},
    "employment": {"A71":"Unemployed", "A72":"Less than 1 year", "A73":"1 to below 4 years", "A74":"4 to below 7 years", "A75":"7 years or more"},
    "personal_status": {"A91":"Male: divorced / separated", "A92":"Female: divorced / separated / married", "A93":"Male: single", "A94":"Male: married / widowed", "A95":"Female: single"},
    "other_debtors": {"A101":"None", "A102":"Co-applicant", "A103":"Guarantor"},
    "property": {"A121":"Real estate", "A122":"Savings agreement / life insurance", "A123":"Car or other property", "A124":"Unknown / no property"},
    "other_installment_plans": {"A141":"Bank", "A142":"Stores", "A143":"None"},
    "housing": {"A151":"Rent", "A152":"Own house", "A153":"Living rent-free"},
    "job": {"A171":"Unemployed / unskilled non-resident", "A172":"Unskilled resident", "A173":"Skilled employee / official", "A174":"Management / self-employed / highly qualified"},
    "telephone": {"A191":"No telephone", "A192":"Registered telephone"},
    "foreign_worker": {"A201":"Yes", "A202":"No"},
}

FEATURE_COLUMNS = [
    "checking_account", "duration", "credit_history", "purpose", "credit_amount",
    "savings_account", "employment", "installment_rate", "personal_status",
    "other_debtors", "residence_since", "property", "age",
    "other_installment_plans", "housing", "existing_credits", "job",
    "liable_people", "telephone", "foreign_worker",
]

# German Credit data file has 20 predictors followed by target: 1=Good, 2=Bad.
DATA_COLUMNS = FEATURE_COLUMNS + ["original_credit_class"]

@st.cache_resource
def load_model():
    candidates = [Path("credit_risk_model.pkl"), Path("models/credit_risk_model.pkl")]
    for path in candidates:
        if path.exists():
            return joblib.load(path)
    raise FileNotFoundError("credit_risk_model.pkl was not found in the app folder.")

@st.cache_data

def load_dataset():
    candidates = [Path("german.data"), Path("data/german.data")]
    for path in candidates:
        if path.exists():
            data = pd.read_csv(path, sep=r"\s+", header=None, names=DATA_COLUMNS)
            data["historical_bad_risk"] = (data["original_credit_class"] == 2).astype(int)
            return data
    return None

# ----------------------------- HEADER ------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-eyebrow">DATA ANALYTICS · IILM UNIVERSITY</div>
      <h1>Credit Risk Intelligence</h1>
      <p class="hero-subtitle">A machine-learning decision-support prototype for historical credit-risk classification.</p>
      <div class="hero-meta">LOGISTIC REGRESSION &nbsp; • &nbsp; GERMAN CREDIT DATASET &nbsp; • &nbsp; MBA BUSINESS ANALYTICS CAPSTONE</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- LOAD --------------------------
try:
    model = load_model()
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}")
    st.info("Keep credit_risk_model.pkl in the same GitHub folder as app.py. Use the matching scikit-learn version in requirements.txt.")
    st.stop()

data = load_dataset()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Dataset observations", "1,000" if data is None else f"{len(data):,}")
m2.metric("Model predictors", "20")
m3.metric("Test ROC-AUC", "0.804")
m4.metric("Candidate threshold", "10%")
st.markdown(
    '<div class="notice"><b>Important:</b> This prototype estimates the German Credit dataset\'s historical bad-risk class. The dataset does not establish a defined future-default period. The score is not a loan approval or rejection decision; human review is required.</div>',
    unsafe_allow_html=True,
)

# ----------------------------- TABS --------------------------
tab_overview, tab_data, tab_model, tab_assess = st.tabs([
    "Executive Overview", "Data Exploration", "Model Performance", "Applicant Assessment"
])

with tab_overview:
    st.markdown('<div class="section-title">Executive Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">The business question, model approach and decision trade-off at a glance.</div>', unsafe_allow_html=True)
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Business question")
        st.write("Can applicant information help distinguish records historically labelled as good-risk versus bad-risk, and how does the review threshold change the cost of classification errors?")
        st.subheader("Analytical approach")
        st.write("A Logistic Regression classifier was evaluated using a held-out test set. ROC-AUC summarises ranking ability; a separate threshold comparison illustrates the effect of different assumed error costs.")
    with right:
        st.subheader("Reported test results")
        st.metric("ROC-AUC", "0.804", help="Area under the ROC curve reported by the project analysis.")
        st.metric("Accuracy at 50% threshold", "78%")
        st.metric("Recall at 10% threshold", "90%")
    st.divider()
    st.subheader("Decision insight")
    st.write("The 10% candidate threshold lowered the reported assumed test error cost from 156 to 124, but it also raised false positives from 16 to 94. That means many more historically good-risk records would be sent for review.")
    st.warning("A lower threshold is not automatically better. The final threshold should reflect a justified business cost matrix, review capacity, fairness testing and validation on suitable data.")

with tab_data:
    st.markdown('<div class="section-title">Data Exploration</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Descriptive views of the dataset included with this project.</div>', unsafe_allow_html=True)
    if data is None:
        st.warning("Dataset file not found. Add german.data beside app.py (or inside a data folder) to activate this tab.")
    else:
        good = int((data["historical_bad_risk"] == 0).sum())
        bad = int((data["historical_bad_risk"] == 1).sum())
        a, b, c = st.columns(3)
        a.metric("Records", f"{len(data):,}")
        b.metric("Historical good-risk", f"{good:,}")
        c.metric("Historical bad-risk", f"{bad:,}")
        st.subheader("Historical class distribution")
        class_counts = data["historical_bad_risk"].map({0:"Good-risk class", 1:"Bad-risk class"}).value_counts()
        st.bar_chart(class_counts)
        st.subheader("Numeric variable distributions")
        numeric_cols = ["duration", "credit_amount", "installment_rate", "residence_since", "age", "existing_credits", "liable_people"]
        selected_numeric = st.selectbox("Choose a numeric variable", numeric_cols)
        st.bar_chart(data[selected_numeric].value_counts().sort_index())
        st.subheader("Dataset quality checks")
        q1, q2, q3 = st.columns(3)
        q1.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
        q2.metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
        q3.metric("Predictor columns", "20")
        with st.expander("Preview dataset"):
            st.dataframe(data.head(20), use_container_width=True, hide_index=True)

with tab_model:
    st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Held-out test metrics and the reported business-cost comparison.</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("ROC-AUC", "0.804")
    b.metric("Recall · 10% threshold", "90%")
    c.metric("Assumed cost reduction", "20.51%")
    st.subheader("Threshold comparison on the test set")
    comparison = pd.DataFrame({
        "Threshold": ["50%", "10%"],
        "False positives": [16, 94],
        "False negatives": [28, 6],
        "Assumed error cost": [156, 124],
    }).set_index("Threshold")
    st.dataframe(comparison, use_container_width=True)
    x, y = st.columns(2)
    with x:
        st.write("**Classification errors**")
        st.bar_chart(comparison[["False positives", "False negatives"]])
    with y:
        st.write("**Assumed error cost**")
        st.bar_chart(comparison[["Assumed error cost"]])
    st.info("Cost assumption used in the project: false positive = 1 cost unit; false negative = 5 cost units. At 50%: 16×1 + 28×5 = 156. At 10%: 94×1 + 6×5 = 124.")
    st.warning("The 10% threshold flags substantially more good-risk records. It should be treated as a candidate for human review, not an automatic lending cutoff.")
    st.caption("These are the previously reported project evaluation results. Confirm them against the final notebook and final model before submission. The threshold was selected using validation results; the project should document the final refit/evaluation procedure clearly.")

with tab_assess:
    st.markdown('<div class="section-title">Applicant Assessment</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Enter all 20 model inputs to estimate the probability of the historical bad-risk class.</div>', unsafe_allow_html=True)
    def category_input(label, field):
        codes = list(CATEGORIES[field].keys())
        return st.selectbox(label, codes, format_func=lambda code: CATEGORIES[field][code])

    with st.form("applicant_assessment_form"):
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.subheader("Financial profile")
            checking_account = category_input("Checking account", "checking_account")
            duration = st.number_input("Loan duration (months)", 1, 100, 24)
            credit_history = category_input("Credit history", "credit_history")
            purpose = category_input("Loan purpose", "purpose")
            credit_amount = st.number_input("Credit amount (DM)", 1, 100000, 3000)
            savings_account = category_input("Savings account", "savings_account")
            employment = category_input("Employment duration", "employment")
            installment_rate = st.selectbox("Installment rate category", [1, 2, 3, 4], index=1)
            other_installment_plans = category_input("Other installment plans", "other_installment_plans")
        with col2:
            st.subheader("Applicant profile")
            personal_status = category_input("Personal status and sex", "personal_status")
            other_debtors = category_input("Other debtors / guarantors", "other_debtors")
            residence_since = st.selectbox("Years at present residence (category)", [1, 2, 3, 4], index=2)
            property_type = category_input("Property", "property")
            age = st.number_input("Age (years)", 18, 100, 35)
            housing = category_input("Housing", "housing")
            existing_credits = st.selectbox("Existing credits at this bank", [1, 2, 3, 4], index=0)
            job = category_input("Job category", "job")
            liable_people = st.selectbox("People liable for maintenance", [1, 2], index=0)
            telephone = category_input("Telephone", "telephone")
            foreign_worker = category_input("Foreign worker category", "foreign_worker")
        submitted = st.form_submit_button("Calculate historical risk score", use_container_width=True)

    if submitted:
        applicant = pd.DataFrame([{
            "checking_account": checking_account, "duration": duration,
            "credit_history": credit_history, "purpose": purpose,
            "credit_amount": credit_amount, "savings_account": savings_account,
            "employment": employment, "installment_rate": installment_rate,
            "personal_status": personal_status, "other_debtors": other_debtors,
            "residence_since": residence_since, "property": property_type,
            "age": age, "other_installment_plans": other_installment_plans,
            "housing": housing, "existing_credits": existing_credits,
            "job": job, "liable_people": liable_people,
            "telephone": telephone, "foreign_worker": foreign_worker,
        }], columns=FEATURE_COLUMNS)
        try:
            probabilities = model.predict_proba(applicant)[0]
            classes = list(model.classes_)
            # Training target mapping in this project: 0=Good, 1=Bad.
            if 1 not in classes:
                st.error(f"The saved model classes are {classes}; expected class 1 for historical bad-risk.")
            else:
                risk_probability = float(probabilities[classes.index(1)])
                threshold = 0.10
                st.divider()
                st.subheader("Assessment result")
                r1, r2 = st.columns(2)
                r1.metric("Estimated historical bad-risk probability", f"{risk_probability:.1%}")
                r2.metric("Candidate review threshold", "10.0%")
                st.progress(min(max(risk_probability, 0.0), 1.0))
                if risk_probability >= threshold:
                    st.warning("Above the candidate threshold — further human review may be appropriate.")
                else:
                    st.success("Below the candidate threshold — this is not an approval recommendation.")
                st.caption("The probability is a model estimate for a historical dataset class, not a calibrated forecast of future default. Do not use this output as the sole basis for a credit decision.")
                with st.expander("View submitted applicant inputs"):
                    readable = applicant.copy()
                    for field, mapping in CATEGORIES.items():
                        if field in readable.columns:
                            readable[field] = readable[field].map(mapping)
                    st.dataframe(readable, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info("Check that the model was trained with the same 20 feature names and scikit-learn version listed in requirements.txt.")

st.markdown(
    '<div class="footer">CREDIT RISK INTELLIGENCE &nbsp; | &nbsp; MBA BUSINESS ANALYTICS CAPSTONE &nbsp; | &nbsp; IILM UNIVERSITY<br>Educational research prototype · Human review required</div>',
    unsafe_allow_html=True,
)
