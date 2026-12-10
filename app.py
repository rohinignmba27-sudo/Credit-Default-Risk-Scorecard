
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Credit Risk Intelligence | IILM",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# 2. PROFESSIONAL DESIGN SYSTEM
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F3F6FA;
    color: #18324B;
}

.block-container {
    max-width: 1500px;
    padding: 1.6rem 2.5rem 2rem;
}

#MainMenu, footer {
    visibility: hidden;
}

header {
    background: transparent !important;
}

.hero {
    background: linear-gradient(
        112deg,
        #10243E 0%,
        #174461 58%,
        #14716F 100%
    );
    padding: 34px 40px;
    border-radius: 20px;
    margin: 4px 0 22px;
    box-shadow: 0 12px 32px rgba(16,36,62,.14);
}

.hero-top {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 22px;
}

.brand-mark {
    width: 48px;
    height: 48px;
    border-radius: 13px;
    background: #FFFFFF;
    color: #123A55;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
    font-weight: 800;
}

.eyebrow {
    color: #A9E0D9;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.brand-sub {
    color: #D5E6EE;
    font-size: 11px;
    margin-top: 3px;
    letter-spacing: 1px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 36px !important;
    font-weight: 800 !important;
    margin: 0 0 8px !important;
}

.hero-subtitle {
    color: #DCEAF1;
    font-size: 15px;
    margin: 0;
}

.hero-meta {
    color: #B9D6DF;
    font-size: 11px;
    margin-top: 19px;
    letter-spacing: .8px;
}

.section-title {
    color: #173650;
    font-size: 22px;
    font-weight: 800;
    margin: 10px 0 3px;
}

.section-subtitle {
    color: #74869A;
    font-size: 13px;
    margin-bottom: 18px;
}

div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E4EAF0;
    border-radius: 15px;
    padding: 17px 18px;
    box-shadow: 0 4px 14px rgba(22,48,73,.035);
}

div[data-testid="stMetricLabel"] {
    color: #6E8295;
    font-size: 12px;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #173650;
    font-weight: 800;
}

div[data-testid="stTabs"] button {
    font-weight: 700;
    color: #496176;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #087D79;
}

div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E3EAF0;
    border-radius: 16px;
    padding: 22px;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    color: #344F66;
    font-weight: 600;
    font-size: 13px;
}

div.stFormSubmitButton > button,
div.stButton > button {
    background: #087D79;
    color: #FFFFFF;
    border: 0;
    border-radius: 10px;
    min-height: 46px;
    padding: 10px 20px;
    font-weight: 700;
}

div.stFormSubmitButton > button:hover,
div.stButton > button:hover {
    background: #066560;
    color: #FFFFFF;
    border: 0;
}

.result-panel {
    background: linear-gradient(135deg,#FFFFFF,#F4FAFA);
    border: 1px solid #DDEBEA;
    border-radius: 17px;
    padding: 24px;
    margin-top: 18px;
}

.result-label {
    color: #708496;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.3px;
}

.result-score {
    color: #123B57;
    font-size: 44px;
    font-weight: 800;
    margin: 5px 0;
}

.status-review {
    background: #FFF4E6;
    color: #9A5A14;
    border: 1px solid #F1D5AE;
    border-radius: 9px;
    padding: 12px 14px;
    font-weight: 700;
}

.status-low {
    background: #EAF6F1;
    color: #176B54;
    border: 1px solid #C8E6D9;
    border-radius: 9px;
    padding: 12px 14px;
    font-weight: 700;
}

.notice {
    background: #E8F1F7;
    border-left: 4px solid #3985A2;
    padding: 12px 16px;
    border-radius: 8px;
    color: #35566F;
    font-size: 12px;
    margin: 12px 0 18px;
}

.footer {
    color: #8796A5;
    font-size: 11px;
    text-align: center;
    padding: 26px 0 6px;
}

hr {
    border-color: #E3EAF0;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. DATASET AND MODEL
# =====================================================

DATA_COLUMNS = [
    "checking_account", "duration", "credit_history",
    "purpose", "credit_amount", "savings_account",
    "employment", "installment_rate", "personal_status",
    "other_debtors", "residence_since", "property",
    "age", "other_installment_plans", "housing",
    "existing_credits", "job", "liable_people",
    "telephone", "foreign_worker", "credit_risk"
]


@st.cache_resource
def load_model():
    return joblib.load("credit_risk_model.pkl")


@st.cache_data
def load_dataset():

    possible_files = [
        Path("german.data"),
        Path("data/german.data")
    ]

    for file_path in possible_files:

        if file_path.exists():

            df = pd.read_csv(
                file_path,
                sep=r"\s+",
                header=None,
                names=DATA_COLUMNS
            )

            return df

    return None


try:
    model = load_model()

except Exception as error:

    st.error(
        "Unable to load the saved model. "
        "Please check credit_risk_model.pkl and package versions."
    )

    st.exception(error)
    st.stop()


data = load_dataset()


# =====================================================
# 4. CATEGORY LABELS
# =====================================================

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


def category_input(label, field):

    codes = list(categories[field].keys())

    return st.selectbox(
        label,
        codes,
        format_func=lambda code: categories[field][code]
    )


# =====================================================
# 5. DASHBOARD HEADER
# =====================================================

st.markdown("""
<div class="hero">

    <div class="hero-top">

        <div class="brand-mark">
            IILM
        </div>

        <div>

            <div class="eyebrow">
                DATA ANALYTICS · IILM UNIVERSITY
            </div>

            <div class="brand-sub">
                MBA CAPSTONE PROJECT
            </div>

        </div>

    </div>

    <h1>Credit Risk Intelligence</h1>

    <p class="hero-subtitle">
        Turning credit data into responsible,
        evidence-based risk insights.
    </p>

    <div class="hero-meta">
        LOGISTIC REGRESSION &nbsp; • &nbsp;
        GERMAN CREDIT DATASET &nbsp; • &nbsp;
        MACHINE LEARNING
    </div>

</div>
""", unsafe_allow_html=True)


# =====================================================
# 6. EXECUTIVE KPI CARDS
# =====================================================

k1, k2, k3, k4 = st.columns(4)

k1.metric("Dataset observations", "1,000")
k2.metric("Model predictors", "20")
k3.metric("Test ROC-AUC", "0.804")
k4.metric("Candidate review threshold", "10%")


st.markdown("""
<div class="notice">

<b>Research prototype:</b>

This model estimates membership in the historical
bad-credit class in the German Credit dataset.

It is not a verified future-default forecast and
must not make lending decisions.

</div>
""", unsafe_allow_html=True)


# =====================================================
# 7. FOUR MAIN DASHBOARD SECTIONS
# =====================================================

overview_tab, exploration_tab, performance_tab, applicant_tab = st.tabs([
    "Executive Overview",
    "Data Exploration",
    "Model Performance",
    "Applicant Assessment"
])


# =====================================================
# 8. EXECUTIVE OVERVIEW
# =====================================================

with overview_tab:

    st.markdown(
        '<div class="section-title">Executive Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'A concise view of the dataset, modelling approach '
        'and decision-support objective.</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.05, 1])

    with left:

        st.subheader("Project Objective")

        st.write(
            "Assess how applicant and loan characteristics "
            "relate to the historical good/bad credit classification, "
            "then examine how a decision threshold changes "
            "the balance between false positives and false negatives."
        )

        st.markdown("""
        **Model:** Logistic Regression

        **Dataset:** German Credit (1,000 observations)

        **Target:** Historical credit class (Good / Bad)
        """)

    with right:

        st.subheader("Historical Class Composition")

        if data is not None:

            class_counts = (
                data["credit_risk"]
                .map({
                    1: "Good credit class",
                    2: "Bad credit class"
                })
                .value_counts()
            )

            fig = px.pie(
                names=class_counts.index,
                values=class_counts.values,
                hole=0.62,
                color_discrete_sequence=[
                    "#167D79",
                    "#E5A34B"
                ]
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            fig.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=15, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.warning(
                "Dataset file not found. Add german.data "
                "to the repository root."
            )

    st.divider()

    st.subheader("How the Analysis Works")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("#### 01 · Explore")
        st.write(
            "Review applicant characteristics and "
            "historical class patterns."
        )

    with c2:
        st.markdown("#### 02 · Estimate")
        st.write(
            "Use the trained Logistic Regression model "
            "to estimate the bad-risk class probability."
        )

    with c3:
        st.markdown("#### 03 · Evaluate")
        st.write(
            "Compare classification thresholds using "
            "assumed business costs."
        )


# =====================================================
# 9. DATA EXPLORATION
# =====================================================

with exploration_tab:

    st.markdown(
        '<div class="section-title">Data Exploration</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Explore the actual German Credit dataset.</div>',
        unsafe_allow_html=True
    )

    if data is None:

        st.error(
            "The file german.data was not found. "
            "Upload it to the root of the GitHub repository."
        )

    else:

        e1, e2, e3 = st.columns(3)

        e1.metric("Rows", f"{len(data):,}")
        e2.metric("Input attributes", "20")
        e3.metric(
            "Missing values",
            f"{int(data.isna().sum().sum())}"
        )

        chart_a, chart_b = st.columns(2)

        with chart_a:

            st.subheader("Credit Amount Distribution")

            fig = px.histogram(
                data,
                x="credit_amount",
                nbins=28,
                color_discrete_sequence=["#167D79"],
                labels={
                    "credit_amount": "Credit amount (DM)",
                    "count": "Applicants"
                }
            )

            fig.update_layout(
                height=330,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white"
            )

            st.plotly_chart(fig, use_container_width=True)

        with chart_b:

            st.subheader("Applicant Age Distribution")

            fig = px.histogram(
                data,
                x="age",
                nbins=24,
                color_discrete_sequence=["#2E6F95"],
                labels={
                    "age": "Age (years)",
                    "count": "Applicants"
                }
            )

            fig.update_layout(
                height=330,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white"
            )

            st.plotly_chart(fig, use_container_width=True)

        chart_c, chart_d = st.columns(2)

        with chart_c:

            st.subheader("Loan Duration")

            fig = px.histogram(
                data,
                x="duration",
                nbins=24,
                color_discrete_sequence=["#4B8F8C"],
                labels={
                    "duration": "Duration (months)",
                    "count": "Applicants"
                }
            )

            fig.update_layout(
                height=330,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white"
            )

            st.plotly_chart(fig, use_container_width=True)

        with chart_d:

            st.subheader("Historical Credit Class by Purpose")

            purpose_summary = (
                data.assign(
                    credit_class=data["credit_risk"].map({
                        1: "Good",
                        2: "Bad"
                    })
                )
                .groupby(
                    ["purpose", "credit_class"]
                )
                .size()
                .reset_index(name="Applicants")
            )

            fig = px.bar(
                purpose_summary,
                x="purpose",
                y="Applicants",
                color="credit_class",
                barmode="group",
                color_discrete_map={
                    "Good": "#167D79",
                    "Bad": "#E5A34B"
                },
                labels={
                    "purpose": "Purpose code",
                    "Applicants": "Applicants",
                    "credit_class": "Historical class"
                }
            )

            fig.update_layout(
                height=350,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                legend_title_text=""
            )

            st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Charts describe the historical dataset. "
            "They do not establish causal relationships."
        )

        with st.expander("Preview Dataset"):

            preview = data.copy()

            preview["credit_risk"] = (
                preview["credit_risk"]
                .map({
                    1: "Good credit class",
                    2: "Bad credit class"
                })
            )

            st.dataframe(
                preview.head(15),
                use_container_width=True,
                hide_index=True
            )


# =====================================================
# 10. MODEL PERFORMANCE
# =====================================================

with performance_tab:

    st.markdown(
        '<div class="section-title">'
        'Model Performance & Business Trade-off</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Reported held-out test results from the project analysis.'
        '</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("ROC-AUC", "0.804")
    m2.metric("Recall at 10%", "90.0%")
    m3.metric("Precision at 10%", "36.5%")
    m4.metric("Cost reduction", "20.51%")

    comparison = pd.DataFrame({

        "Threshold": ["50%", "10%"],

        "False positives": [16, 94],

        "False negatives": [28, 6],

        "Assumed error cost": [156, 124]

    })

    st.divider()

    st.subheader("Threshold Comparison")

    left, right = st.columns(2)

    with left:

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                name="False positives",
                x=comparison["Threshold"],
                y=comparison["False positives"],
                marker_color="#4A91A8"
            )
        )

        fig.add_trace(
            go.Bar(
                name="False negatives",
                x=comparison["Threshold"],
                y=comparison["False negatives"],
                marker_color="#E3A34B"
            )
        )

        fig.update_layout(
            barmode="group",
            height=340,
            xaxis_title="Classification threshold",
            yaxis_title="Number of cases",
            legend_title_text="Error type",
            paper_bgcolor="white",
            plot_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        fig = px.bar(
            comparison,
            x="Threshold",
            y="Assumed error cost",
            text="Assumed error cost",
            color="Threshold",
            color_discrete_map={
                "50%": "#4A91A8",
                "10%": "#167D79"
            }
        )

        fig.update_traces(textposition="outside")

        fig.update_layout(
            height=340,
            showlegend=False,
            yaxis_title="Assumed cost units",
            paper_bgcolor="white",
            plot_bgcolor="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "The 10% candidate threshold lowers the reported "
        "assumed test cost from 156 to 124, but increases "
        "false positives from 16 to 94. This means many "
        "more good historical-class applicants would be "
        "flagged for further review. It is a business trade-off."
    )

    with st.expander("How to Interpret the Metrics"):

        st.write("""
        - ROC-AUC of 0.804 summarises the model's ability
          to rank the two historical classes across thresholds.

        - Recall of 90% at the 10% threshold means the model
          identified 90% of the bad historical class in the
          reported test evaluation.

        - Precision of about 36.5% means a substantial share
          of cases flagged at this threshold belonged to the
          good historical class.

        - The cost comparison assumes a false negative costs
          five units and a false positive costs one unit.
        """)

    st.caption(
        "Reported results are from the project's earlier evaluation. "
        "Check them against the final validated notebook before submission."
    )


# =====================================================
# 11. APPLICANT ASSESSMENT
# =====================================================

with applicant_tab:

    st.markdown(
        '<div class="section-title">Applicant Risk Assessment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Enter an applicant profile to estimate the model '
        'probability of the historical bad-credit class.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.form("credit_application_form"):

        left, right = st.columns(2, gap="large")

        with left:

            st.subheader("Financial Profile")

            checking_account = category_input(
                "Checking account",
                "checking_account"
            )

            duration = st.number_input(
                "Loan duration (months)",
                min_value=1,
                max_value=100,
                value=24
            )

            credit_history = category_input(
                "Credit history",
                "credit_history"
            )

            purpose = category_input(
                "Loan purpose",
                "purpose"
            )

            credit_amount = st.number_input(
                "Credit amount (DM)",
                min_value=1,
                max_value=100000,
                value=3000
            )

            savings_account = category_input(
                "Savings account",
                "savings_account"
            )

            employment = category_input(
                "Employment duration",
                "employment"
            )

            installment_rate = st.selectbox(
                "Installment rate (% of disposable income)",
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
                "Property",
                "property"
            )

            age = st.number_input(
                "Age (years)",
                min_value=18,
                max_value=100,
                value=35
            )

            housing = category_input(
                "Housing",
                "housing"
            )

            existing_credits = st.selectbox(
                "Existing credits at this bank",
                [1, 2, 3, 4]
            )

            job = category_input(
                "Job category",
                "job"
            )

            liable_people = st.selectbox(
                "People liable for maintenance",
                [1, 2]
            )

            telephone = category_input(
                "Telephone",
                "telephone"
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
            "Calculate Risk Estimate",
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
                    "Expected historical bad-risk class "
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
                    'MODEL-ESTIMATED HISTORICAL BAD-RISK '
                    'CLASS PROBABILITY</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="result-score">'
                    f'{probability:.1%}</div>',
                    unsafe_allow_html=True
                )

                st.progress(probability)

                if probability >= threshold:

                    st.markdown(
                        '<div class="status-review">'
                        'At or above the 10% candidate threshold '
                        '· Further human review suggested'
                        '</div>',
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        '<div class="status-low">'
                        'Below the 10% candidate threshold '
                        '· Not a lending approval'
                        '</div>',
                        unsafe_allow_html=True
                    )

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

                r1, r2 = st.columns(2)

                r1.metric(
                    "Estimated bad-class probability",
                    f"{probability:.1%}"
                )

                r2.metric(
                    "Candidate review threshold",
                    "10.0%"
                )

                st.caption(
                    "The threshold is a research candidate based "
                    "on assumed error costs. It is not an automatic "
                    "lending rule, approval, or rejection."
                )

                with st.expander("View Applicant Input Summary"):

                    readable = applicant.copy()

                    for field, mapping in categories.items():

                        if field in readable.columns:

                            readable[field] = (
                                readable[field].map(mapping)
                            )

                    st.dataframe(
                        readable,
                        use_container_width=True,
                        hide_index=True
                    )

        except Exception as error:

            st.error(
                "Prediction failed. Check model compatibility "
                "and the 20 input column names."
            )

            st.exception(error)


# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("""
<div class="footer">

CREDIT RISK INTELLIGENCE
&nbsp; | &nbsp;
DATA ANALYTICS · IILM UNIVERSITY

<br>

Educational research prototype · Human review required

</div>
""", unsafe_allow_html=True)
