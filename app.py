from pathlib import Path
import warnings
import json

import joblib
import pandas as pd
import numpy as np
import streamlit as st

# ============================================================
# CREDIT RISK INTELLIGENCE | IILM DATA ANALYTICS
# Educational decision-support prototype; not a lending system.
# ============================================================

st.set_page_config(
    page_title="Credit Risk Intelligence | IILM",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
DATA_CANDIDATES = [BASE_DIR / "german.data", BASE_DIR / "data" / "german.data"]
CONFIG_PATH = BASE_DIR / "model_config.json"
DEFAULT_CONFIG = {"selected_threshold": 0.10, "cost_false_positive": 1, "cost_false_negative": 5}
try:
    MODEL_CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else DEFAULT_CONFIG
except Exception:
    MODEL_CONFIG = DEFAULT_CONFIG
THRESHOLD = float(MODEL_CONFIG.get("selected_threshold", 0.10))
COST_FP = int(MODEL_CONFIG.get("cost_false_positive", 1))
COST_FN = int(MODEL_CONFIG.get("cost_false_negative", 5))
T0 = f"{THRESHOLD:.0%}"    # e.g. "10%"
T1 = f"{THRESHOLD:.1%}"    # e.g. "10.0%"

COLUMNS = [
    "checking_account", "duration", "credit_history", "purpose",
    "credit_amount", "savings_account", "employment", "installment_rate",
    "personal_status", "other_debtors", "residence_since", "property",
    "age", "other_installment_plans", "housing", "existing_credits",
    "job", "liable_people", "telephone", "foreign_worker", "credit_risk",
]
FEATURES = COLUMNS[:-1]

LABELS = {
    "checking_account": {"A11":"Overdrawn / below 0 DM", "A12":"0 to below 200 DM", "A13":"200 DM or more / salary assignment", "A14":"No checking account"},
    "credit_history": {"A30":"No previous credits / paid duly", "A31":"All credits at this bank paid duly", "A32":"Existing credits paid duly", "A33":"Past payment delays", "A34":"Critical account / other credits"},
    "purpose": {"A40":"New car", "A41":"Used car", "A42":"Furniture / equipment", "A43":"Radio / television", "A44":"Domestic appliances", "A45":"Repairs", "A46":"Education", "A47":"Vacation (dataset category)", "A48":"Retraining", "A49":"Business", "A410":"Other purposes"},
    "savings_account": {"A61":"Below 100 DM", "A62":"100 to below 500 DM", "A63":"500 to below 1,000 DM", "A64":"1,000 DM or more", "A65":"Unknown / no savings"},
    "employment": {"A71":"Unemployed", "A72":"Less than 1 year", "A73":"1 to below 4 years", "A74":"4 to below 7 years", "A75":"7 years or more"},
    "personal_status": {"A91":"Male: divorced / separated", "A92":"Female: divorced / separated / married", "A93":"Male: single", "A94":"Male: married / widowed", "A95":"Female: single"},
    "other_debtors": {"A101":"None", "A102":"Co-applicant", "A103":"Guarantor"},
    "property": {"A121":"Real estate", "A122":"Savings agreement / life insurance", "A123":"Car / other property", "A124":"Unknown / no property"},
    "other_installment_plans": {"A141":"Bank", "A142":"Stores", "A143":"None"},
    "housing": {"A151":"Rent", "A152":"Own house", "A153":"Living rent-free"},
    "job": {"A171":"Unemployed / unskilled non-resident", "A172":"Unskilled resident", "A173":"Skilled employee / official", "A174":"Management / self-employed / highly qualified"},
    "telephone": {"A191":"No telephone", "A192":"Registered telephone"},
    "foreign_worker": {"A201":"Yes", "A202":"No"},
}

# ----------------------------- Design -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root { --navy:#10243E; --teal:#176B68; --ink:#18324D; --muted:#6F8194; --line:#E4EBF2; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#F4F7FB; color:var(--ink); }
.block-container { max-width:1480px; padding:2rem 3rem 2.5rem; }
#MainMenu, footer {visibility:hidden;}
.hero { background:linear-gradient(115deg,#10243E 0%,#173F5F 58%,#176B68 100%); padding:34px 38px; border-radius:20px; margin-bottom:22px; box-shadow:0 12px 34px rgba(16,36,62,.13); }
.eyebrow { color:#9ED9D3; font-size:11px; font-weight:800; letter-spacing:2px; text-transform:uppercase; }
.hero h1 { color:#fff !important; font-size:34px !important; font-weight:800 !important; margin:9px 0 5px !important; }
.hero p { color:#D7E5EF; font-size:14px; margin:0; }
.hero-meta { color:#B5CDD9; font-size:11px; margin-top:17px; letter-spacing:1px; }
.section-title { color:#17324F; font-size:22px; font-weight:800; margin:8px 0 3px; }
.section-sub { color:#718096; font-size:13px; margin-bottom:16px; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 18px; box-shadow:0 3px 14px rgba(25,48,75,.035); }
div[data-testid="stMetricLabel"] { color:#718096; font-size:12px; font-weight:700; }
div[data-testid="stMetricValue"] { color:#17324F; font-weight:800; }
div[data-testid="stForm"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:22px; }
.stTabs [data-baseweb="tab-list"] { gap:7px; background:#EAF0F6; border-radius:12px; padding:6px; }
.stTabs [data-baseweb="tab"] { border-radius:8px; padding:9px 14px; font-weight:700; }
.stTabs [aria-selected="true"] { background:#fff !important; color:#176B68 !important; }
.stButton>button, .stFormSubmitButton>button { background:#176B68; color:#fff; border:0; border-radius:9px; font-weight:700; min-height:44px; }
.stButton>button:hover, .stFormSubmitButton>button:hover { background:#125653; color:#fff; border:0; }
.card { background:#fff; border:1px solid #E4EBF2; border-radius:15px; padding:19px 21px; margin:7px 0 13px; }
.card-kicker { color:#718096; font-size:11px; font-weight:800; letter-spacing:1px; text-transform:uppercase; }
.card-value { color:#17324F; font-size:30px; font-weight:800; margin:3px 0; }
.card-copy { color:#718096; font-size:12px; }
.note { background:#EAF1F7; border-left:4px solid #3C7D9B; border-radius:7px; padding:12px 15px; color:#34516A; font-size:12px; margin:10px 0; }
.warning { background:#FFF5E8; border-left:4px solid #D99A3D; border-radius:7px; padding:12px 15px; color:#855018; font-size:12px; margin:10px 0; }
.good { background:#EAF6F1; border-left:4px solid #319477; border-radius:7px; padding:12px 15px; color:#176B54; font-size:12px; margin:10px 0; }
.footer { color:#8795A5; font-size:11px; text-align:center; padding:25px 0 4px; }
hr { border-color:#E4EBF2; }
</style>
""", unsafe_allow_html=True)

# ----------------------------- Helpers -----------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_dataset(path_string):
    data = pd.read_csv(path_string, sep=r"\s+", header=None, names=COLUMNS)
    data["default"] = data["credit_risk"].map({1: 0, 2: 1})
    return data

def section(title, subtitle):
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)

def get_bad_probability(estimator, frame):
    probabilities = estimator.predict_proba(frame[FEATURES])[0]
    classes = list(estimator.classes_)
    if 1 not in classes:
        raise ValueError("The saved model does not contain class 1 (historical bad-risk class).")
    return float(probabilities[classes.index(1)])

def confusion_counts(y_true, y_pred):
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)

def known_codes(field):
    """Codes offered in the form: only categories the model was trained on.
    (A47 'Vacation' and A95 'Female: single' never occur in german.data, so the model has no coefficient for them.)"""
    try:
        pre = model.named_steps["preprocessing"]
        enc = pre.named_transformers_["categorical"]
        cols = list(pre.transformers_[0][2])
        seen = set(enc.categories_[cols.index(field)])
        return [c for c in LABELS[field] if c in seen]
    except Exception:
        return list(LABELS[field])

# ----------------------------- Load assets -----------------------------
if not MODEL_PATH.exists():
    st.error("Model file not found. Add credit_risk_model.pkl beside app.py in your GitHub repository.")
    st.stop()
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_model()
except Exception as exc:
    st.error("The saved model could not be loaded. Check that requirements.txt uses the same scikit-learn version used to train the model (1.6.1).")
    st.code(str(exc))
    st.stop()

data_path = next((p for p in DATA_CANDIDATES if p.exists()), None)
df = None
if data_path:
    try:
        df = load_dataset(str(data_path))
    except Exception as exc:
        st.warning(f"Dataset file could not be read: {exc}")
else:
    st.warning("german.data was not found. Dataset Exploration and calculated validation panels need this file.")

# Calculate reproducible held-out metrics from the same documented split when data exists.
evaluation = None
if df is not None:
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import (accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score, roc_curve)
        X = df[FEATURES]
        y = df["default"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        probs = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
        pred_050 = (probs >= 0.50).astype(int)
        pred_010 = (probs >= THRESHOLD).astype(int)
        tn50, fp50, fn50, tp50 = confusion_counts(y_test, pred_050)
        tn10, fp10, fn10, tp10 = confusion_counts(y_test, pred_010)
        evaluation = {
            "n": len(df), "train_n": len(X_train), "test_n": len(X_test),
            "bad_pct": float(y.mean() * 100), "auc": float(roc_auc_score(y_test, probs)),
            "acc50": float(accuracy_score(y_test, pred_050)),
            "prec50": float(precision_score(y_test, pred_050, zero_division=0)),
            "rec50": float(recall_score(y_test, pred_050, zero_division=0)),
            "f150": float(f1_score(y_test, pred_050, zero_division=0)),
            "acc10": float(accuracy_score(y_test, pred_010)),
            "prec10": float(precision_score(y_test, pred_010, zero_division=0)),
            "rec10": float(recall_score(y_test, pred_010, zero_division=0)),
            "f110": float(f1_score(y_test, pred_010, zero_division=0)),
            "cm50": (tn50, fp50, fn50, tp50), "cm10": (tn10, fp10, fn10, tp10),
            "cost50": fp50 * COST_FP + fn50 * COST_FN,
            "cost10": fp10 * COST_FP + fn10 * COST_FN,
            "fpr": None, "tpr": None,
        }
        fpr, tpr, _ = roc_curve(y_test, probs)
        evaluation["fpr"], evaluation["tpr"] = fpr, tpr
    except Exception as exc:
        st.warning(f"Could not calculate the held-out metrics from the dataset/model: {exc}")

# ----------------------------- Header -----------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">DATA ANALYTICS · IILM UNIVERSITY</div>
  <h1>Credit Risk Intelligence</h1>
  <p>A data-driven decision-support dashboard for understanding historical credit risk patterns.</p>
  <div class="hero-meta">LOGISTIC REGRESSION &nbsp; • &nbsp; GERMAN CREDIT DATASET &nbsp; • &nbsp; MODEL INTERPRETATION</div>
</div>
""", unsafe_allow_html=True)

if evaluation:
    a,b,c,d = st.columns(4)
    a.metric("Dataset observations", f"{evaluation['n']:,}")
    b.metric("Model predictors", "20")
    c.metric("Held-out ROC-AUC", f"{evaluation['auc']:.3f}")
    d.metric("Candidate review threshold", T0)
else:
    a,b,c,d = st.columns(4)
    a.metric("Dataset observations", "1,000")
    b.metric("Model predictors", "20")
    c.metric("Reported ROC-AUC", "0.804")
    d.metric("Candidate review threshold", T0)

st.markdown('<div class="note">Educational prototype only. The model estimates membership in a historical bad-risk class in the German Credit dataset. It does not establish future default probability, determine creditworthiness, or make lending decisions.</div>', unsafe_allow_html=True)

# ----------------------------- Navigation -----------------------------
tabs = st.tabs(["Executive Overview", "Data Exploration", "Model Performance", "Business Decision", "Applicant Assessment"])

# TAB 1: EXECUTIVE OVERVIEW
with tabs[0]:
    section("Executive Overview", "The project question, analytical approach and decision implications at a glance.")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("#### Business question")
        st.write("How can historical applicant information help identify records associated with the bad-risk class, and how should a bank balance missed bad-risk cases against unnecessary reviews?")
        st.markdown("#### Analytical approach")
        st.write("A Logistic Regression pipeline combines categorical encoding and numerical standardisation. A stratified 80/20 train-test split is used for the reported held-out evaluation.")
        st.markdown("#### Project outputs")
        st.markdown("- Cleaned and documented dataset\n- Exploratory data analysis\n- Logistic Regression score model\n- Threshold and assumed error-cost comparison\n- Interactive applicant assessment")
    with right:
        st.markdown(f'<div class="card"><div class="card-kicker">Candidate operating point</div><div class="card-value">{T0}</div><div class="card-copy">Probability threshold used to flag records for further review in the project analysis.</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="card"><div class="card-kicker">Model discrimination</div><div class="card-value">0.804</div><div class="card-copy">Previously reported ROC-AUC. Recalculated from the saved model and dataset when available.</div></div>', unsafe_allow_html=True)
    st.markdown("#### Key findings")
    if evaluation:
        reduction = (evaluation['cost50'] - evaluation['cost10']) / evaluation['cost50'] * 100 if evaluation['cost50'] else 0
        k1,k2,k3 = st.columns(3)
        k1.metric("ROC-AUC", f"{evaluation['auc']:.3f}", help="Measures ranking/discrimination, not calibration.")
        k2.metric("Cost at 50%", f"{evaluation['cost50']}", help="Relative units under FP=1 and FN=5.")
        k3.metric(f"Cost at {T0}", f"{evaluation['cost10']}", delta=f"{reduction:.1f}% vs 50%", delta_color="normal")
        st.write(f"At the candidate {T0} threshold, the held-out test set has {evaluation['cm10'][1]} false positives and {evaluation['cm10'][2]} false negatives. The lower threshold catches more bad-risk records but sends more good-risk records to review.")
    else:
        st.write("The project analysis reported ROC-AUC 0.804 and a lower assumed error cost at 10% than at 50%. Add german.data beside app.py to calculate these metrics dynamically.")
    st.markdown('<div class="warning">Interpret the score as a model output for the dataset’s historical class label, not as a calibrated probability of future loan default. The threshold is illustrative and depends on assumed error costs.</div>', unsafe_allow_html=True)

# TAB 2: DATA EXPLORATION
with tabs[1]:
    section("Data Exploration", "Understand the composition, distributions and quality of the German Credit dataset.")
    if df is None:
        st.info("Place german.data in the same folder as app.py to enable these charts.")
    else:
        n = len(df)
        good = int((df.default == 0).sum())
        bad = int((df.default == 1).sum())
        q1,q2,q3,q4 = st.columns(4)
        q1.metric("Records", f"{n:,}")
        q2.metric("Predictors", "20")
        q3.metric("Good-risk class", f"{good:,}")
        q4.metric("Bad-risk class", f"{bad:,}")
        st.markdown("#### Target class distribution")
        target = pd.DataFrame({"Applicants": [good,bad]}, index=["Good-risk class", "Bad-risk class"])
        st.bar_chart(target, horizontal=True)
        # Build readable numeric ranges instead of showing raw pandas interval objects.
        def readable_histogram(series, bins=10, number_format="{:,.0f}"):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            counts, edges = np.histogram(numeric, bins=bins)
            labels = [
                f"{i + 1:02d}. {number_format.format(edges[i])}–{number_format.format(edges[i + 1])}"
                for i in range(len(edges) - 1)
            ]
            return pd.DataFrame({"Applicants": counts}, index=labels)

        c1,c2 = st.columns(2)
        with c1:
            st.markdown("#### Credit amount distribution")
            credit_hist = readable_histogram(df["credit_amount"], bins=10)
            st.bar_chart(credit_hist, y="Applicants", height=320)
            st.caption("Credit amount ranges are shown in Deutsche Marks (DM).")
        with c2:
            st.markdown("#### Loan duration distribution")
            duration_hist = readable_histogram(
                df["duration"], bins=10, number_format="{:.0f}"
            )
            st.bar_chart(duration_hist, y="Applicants", height=320)
            st.caption("Loan duration ranges are shown in months.")
        c3,c4 = st.columns(2)
        with c3:
            st.markdown("#### Age distribution")
            age_hist = readable_histogram(
                df["age"], bins=10, number_format="{:.0f}"
            )
            st.bar_chart(age_hist, y="Applicants", height=320)
            st.caption("Applicant age ranges are shown in years.")
        with c4:
            st.markdown("#### Checking account category")
            order = list(LABELS["checking_account"])
            checking_counts = df["checking_account"].value_counts().reindex(order).fillna(0).astype(int)
            checking_counts.index = [f"{i + 1}. {LABELS['checking_account'][c]}" for i, c in enumerate(order)]
            checking_counts = checking_counts.to_frame("Applicants")
            st.bar_chart(checking_counts, y="Applicants", height=320)
        st.markdown("#### Data quality")
        quality = pd.DataFrame({"Check":["Missing values","Duplicate rows","Rows","Categorical predictors","Numeric predictors"],"Result":[int(df[FEATURES].isna().sum().sum()),int(df.duplicated(subset=FEATURES).sum()),len(df),int(df[FEATURES].select_dtypes(include="object").shape[1]),int(df[FEATURES].select_dtypes(include="number").shape[1])]})
        st.dataframe(quality, width="stretch", hide_index=True)
        st.caption("The displayed bins are descriptive groupings for visualisation, not model features or decision thresholds.")

# TAB 3: MODEL PERFORMANCE
with tabs[2]:
    section("Model Performance", "Evaluate model discrimination and classification performance on a held-out test set.")
    if evaluation:
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("ROC-AUC", f"{evaluation['auc']:.3f}")
        m2.metric("Accuracy · 50%", f"{evaluation['acc50']:.1%}")
        m3.metric("Precision · 50%", f"{evaluation['prec50']:.1%}")
        m4.metric("Recall · 50%", f"{evaluation['rec50']:.1%}")
        st.markdown("#### ROC curve")
        roc_frame = pd.DataFrame({"False positive rate": evaluation["fpr"], "True positive rate": evaluation["tpr"]})
        st.line_chart(roc_frame, x="False positive rate", y="True positive rate")
        st.caption("The diagonal reference for a random classifier corresponds to TPR = FPR. ROC-AUC measures ranking ability across thresholds.")
        st.markdown("#### Confusion matrix · baseline threshold 50%")
        tn,fp,fn,tp = evaluation["cm50"]
        cm = pd.DataFrame([[tn,fp],[fn,tp]], index=["Actual good-risk", "Actual bad-risk"], columns=["Predicted good-risk", "Predicted bad-risk"])
        st.dataframe(cm, width="stretch")
        st.markdown("#### Classification metrics by threshold")
        metric_table = pd.DataFrame([
            {"Metric":"Accuracy","50% threshold":evaluation["acc50"],f"{T0} threshold":evaluation["acc10"]},
            {"Metric":"Precision","50% threshold":evaluation["prec50"],f"{T0} threshold":evaluation["prec10"]},
            {"Metric":"Recall","50% threshold":evaluation["rec50"],f"{T0} threshold":evaluation["rec10"]},
            {"Metric":"F1-score","50% threshold":evaluation["f150"],f"{T0} threshold":evaluation["f110"]},
        ])
        st.dataframe(metric_table.style.format({"50% threshold":"{:.3f}",f"{T0} threshold":"{:.3f}"}), width="stretch", hide_index=True)
    else:
        st.info("Performance charts require german.data. The previously reported test ROC-AUC was 0.804; confirm it against your final notebook.")
    st.markdown('<div class="note">ROC-AUC is not the same as accuracy and does not prove that predicted probabilities are calibrated. The test set is held out from model fitting in the notebook workflow.</div>', unsafe_allow_html=True)

# TAB 4: BUSINESS DECISION
with tabs[3]:
    section("Business Decision & Threshold Analysis", "Show how the probability cut-off changes the balance between missed bad-risk cases and unnecessary reviews.")
    if evaluation:
        tn50,fp50,fn50,tp50 = evaluation["cm50"]
        tn10,fp10,fn10,tp10 = evaluation["cm10"]
        cost50, cost10 = evaluation["cost50"], evaluation["cost10"]
        reduction = (cost50-cost10)/cost50*100 if cost50 else 0
        a,b,c = st.columns(3)
        a.metric("Assumed cost · 50%", f"{cost50} units")
        b.metric(f"Assumed cost · {T0}", f"{cost10} units")
        c.metric("Cost change", f"{reduction:.1f}%", delta=f"{reduction:.1f}%", delta_color="normal")
        st.markdown("#### Error comparison")
        err = pd.DataFrame({"False positives":[fp50,fp10],"False negatives":[fn50,fn10]}, index=["50% threshold",f"{T0} threshold"])
        st.bar_chart(err)
        st.markdown("#### Assumed relative error cost")
        st.bar_chart(pd.DataFrame({"Cost units":[cost50,cost10]}, index=["50% threshold",f"{T0} threshold"]))
        st.markdown(f"#### Confusion matrix · candidate {T0} threshold")
        cm10 = pd.DataFrame([[tn10,fp10],[fn10,tp10]], index=["Actual good-risk","Actual bad-risk"], columns=["Predicted good-risk","Predicted bad-risk"])
        st.dataframe(cm10, width="stretch")
        st.markdown(f'<div class="warning">A {T0} threshold can flag many applicants who belong to the good-risk class. It should be interpreted as a possible review trigger, not an automatic rejection rule.</div>', unsafe_allow_html=True)
        st.write("Cost assumption used: one relative cost unit for a false positive and five for a false negative. These are project assumptions, not observed bank losses.")
    else:
        st.write("The project notebook reports the following test comparison: 50% threshold: 16 false positives, 28 false negatives, cost 156. 10% threshold: 94 false positives, 6 false negatives, cost 124. These values are based on assumed error weights of 1 and 5.")
    st.markdown("#### Decision recommendation")
    st.write("Use the candidate threshold only to prioritise manual review in this educational demonstration. A real lender would need validated outcome data, calibrated probabilities, policy constraints, fairness testing, and a formally approved cost model before setting an operating threshold.")

# TAB 5: APPLICANT ASSESSMENT
with tabs[4]:
    section("Applicant Risk Assessment", "Enter an illustrative applicant profile and view the saved model’s estimate for the historical bad-risk class.")
    st.markdown('<div class="note">Use this tool for demonstration only. Some fields describe sensitive or proxy characteristics in the source dataset. They should not be used to make real lending decisions.</div>', unsafe_allow_html=True)
    st.caption("Inputs are limited to the ranges and categories observed in the training dataset (duration 4–72 months, credit amount 250–20,000 DM, age 19–75).")
    def cat_input(label, field):
        codes = known_codes(field)
        return st.selectbox(label, codes, format_func=lambda code: LABELS[field][code])
    with st.form("applicant_form"):
        col1,col2 = st.columns(2, gap="large")
        with col1:
            st.markdown("#### Financial information")
            checking_account = cat_input("Checking account", "checking_account")
            duration = st.number_input("Loan duration (months)", 4, 72, 24)
            credit_history = cat_input("Credit history", "credit_history")
            purpose = cat_input("Loan purpose", "purpose")
            credit_amount = st.number_input("Credit amount (DM)", 250, 20000, 3000)
            savings_account = cat_input("Savings account", "savings_account")
            employment = cat_input("Employment duration", "employment")
            installment_rate = st.selectbox("Installment rate category", [1,2,3,4], index=1)
            other_installment_plans = cat_input("Other installment plans", "other_installment_plans")
        with col2:
            st.markdown("#### Applicant and household information")
            personal_status = cat_input("Personal status and sex", "personal_status")
            other_debtors = cat_input("Other debtors / guarantors", "other_debtors")
            residence_since = st.selectbox("Years at present residence (category)", [1,2,3,4], index=2)
            property_type = cat_input("Property", "property")
            age = st.number_input("Age (years)", 19, 75, 35)
            housing = cat_input("Housing", "housing")
            existing_credits = st.selectbox("Existing credits at this bank", [1,2,3,4], index=0)
            job = cat_input("Job category", "job")
            liable_people = st.selectbox("People liable for maintenance", [1,2], index=0)
            telephone = cat_input("Telephone", "telephone")
            foreign_worker = cat_input("Foreign worker category", "foreign_worker")
        submitted = st.form_submit_button("Calculate illustrative risk estimate", width="stretch")
    if submitted:
        applicant = pd.DataFrame([{
            "checking_account":checking_account,"duration":duration,"credit_history":credit_history,
            "purpose":purpose,"credit_amount":credit_amount,"savings_account":savings_account,
            "employment":employment,"installment_rate":installment_rate,"personal_status":personal_status,
            "other_debtors":other_debtors,"residence_since":residence_since,"property":property_type,
            "age":age,"other_installment_plans":other_installment_plans,"housing":housing,
            "existing_credits":existing_credits,"job":job,"liable_people":liable_people,
            "telephone":telephone,"foreign_worker":foreign_worker,
        }], columns=FEATURES)
        try:
            probability = get_bad_probability(model, applicant)
            st.markdown("#### Model output")
            r1,r2 = st.columns([1,1])
            with r1:
                st.metric("Estimated historical bad-risk class probability", f"{probability:.1%}")
                st.progress(min(max(probability,0.0),1.0))
            with r2:
                st.metric("Candidate review threshold", T1)
                if probability >= THRESHOLD:
                    st.markdown('<div class="warning"><b>Above candidate threshold</b><br>Further human review would be triggered in this demonstration.</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="good"><b>Below candidate threshold</b><br>The score is below the illustrative review cut-off.</div>', unsafe_allow_html=True)
            st.markdown("#### Applicant input summary")
            readable = applicant.copy()
            for field, mapping in LABELS.items():
                if field in readable:
                    readable[field] = readable[field].map(mapping)
            st.dataframe(readable, width="stretch", hide_index=True)
        except Exception as exc:
            st.error("Prediction could not be completed. Confirm the model file and package versions.")
            st.code(str(exc))

st.markdown('<div class="footer">CREDIT RISK INTELLIGENCE &nbsp; | &nbsp; DATA ANALYTICS CAPSTONE &nbsp; | &nbsp; IILM UNIVERSITY<br>Educational prototype · Human review required</div>', unsafe_allow_html=True)
