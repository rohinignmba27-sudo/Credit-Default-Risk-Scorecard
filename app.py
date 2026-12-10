        ])
        st.dataframe(metric_table.style.format({"50% threshold":"{:.3f}","10% threshold":"{:.3f}"}), use_container_width=True, hide_index=True)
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
        b.metric("Assumed cost · 10%", f"{cost10} units")
        c.metric("Cost change", f"{reduction:.1f}%", delta=f"{reduction:.1f}%" if reduction >= 0 else f"{reduction:.1f}%", delta_color="normal")
        st.markdown("#### Error comparison")
        err = pd.DataFrame({"False positives":[fp50,fp10],"False negatives":[fn50,fn10]}, index=["50% threshold","10% threshold"])
        st.bar_chart(err)
        st.markdown("#### Assumed relative error cost")
        st.bar_chart(pd.DataFrame({"Cost units":[cost50,cost10]}, index=["50% threshold","10% threshold"]))
        st.markdown("#### Confusion matrix · candidate 10% threshold")
        cm10 = pd.DataFrame([[tn10,fp10],[fn10,tp10]], index=["Actual good-risk","Actual bad-risk"], columns=["Predicted good-risk","Predicted bad-risk"])
        st.dataframe(cm10, use_container_width=True)
        st.markdown('<div class="warning">A 10% threshold can flag many applicants who belong to the good-risk class. It should be interpreted as a possible review trigger, not an automatic rejection rule.</div>', unsafe_allow_html=True)
        st.write("Cost assumption used: one relative cost unit for a false positive and five for a false negative. These are project assumptions, not observed bank losses.")
    else:
        st.write("The project notebook reports the following test comparison: 50% threshold: 16 false positives, 28 false negatives, cost 156. 10% threshold: 94 false positives, 6 false negatives, cost 124. These values are based on assumed error weights of 1 and 5.")
    st.markdown("#### Decision recommendation")
    st.write("Use the candidate threshold only to prioritise manual review in this educational demonstration. A real lender would need validated outcome data, calibrated probabilities, policy constraints, fairness testing, and a formally approved cost model before setting an operating threshold.")

# TAB 5: APPLICANT ASSESSMENT
with tabs[4]:
    section("Applicant Risk Assessment", "Enter an illustrative applicant profile and view the saved model’s estimate for the historical bad-risk class.")
    st.markdown('<div class="note">Use this tool for demonstration only. Some fields describe sensitive or proxy characteristics in the source dataset. They should not be used to make real lending decisions.</div>', unsafe_allow_html=True)
    def cat_input(label, field):
        codes = list(LABELS[field].keys())
        return st.selectbox(label, codes, format_func=lambda code: LABELS[field][code])
    with st.form("applicant_form"):
        col1,col2 = st.columns(2, gap="large")
        with col1:
            st.markdown("#### Financial information")
            checking_account = cat_input("Checking account", "checking_account")
            duration = st.number_input("Loan duration (months)", 1, 100, 24)
            credit_history = cat_input("Credit history", "credit_history")
            purpose = cat_input("Loan purpose", "purpose")
            credit_amount = st.number_input("Credit amount (DM)", 1, 100000, 3000)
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
            age = st.number_input("Age (years)", 18, 100, 35)
            housing = cat_input("Housing", "housing")
            existing_credits = st.selectbox("Existing credits at this bank", [1,2,3,4], index=0)
            job = cat_input("Job category", "job")
            liable_people = st.selectbox("People liable for maintenance", [1,2], index=0)
            telephone = cat_input("Telephone", "telephone")
            foreign_worker = cat_input("Foreign worker category", "foreign_worker")
        submitted = st.form_submit_button("Calculate illustrative risk estimate", use_container_width=True)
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
                st.metric("Candidate review threshold", "10.0%")
                if probability >= THRESHOLD:
                    st.markdown('<div class="warning"><b>Above candidate threshold</b><br>Further human review would be triggered in this demonstration.</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="good"><b>Below candidate threshold</b><br>The score is below the illustrative review cut-off.</div>', unsafe_allow_html=True)
            st.markdown("#### Applicant input summary")
            readable = applicant.copy()
            for field, mapping in LABELS.items():
                if field in readable:
                    readable[field] = readable[field].map(mapping)
            st.dataframe(readable, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error("Prediction could not be completed. Confirm the model file and package versions.")
            st.code(str(exc))

# TAB 6: RESPONSIBLE AI
with tabs[5]:
    section("Responsible AI & Project Notes", "Document the limits of the data, model and proposed decision workflow.")
    st.markdown("#### Important limitations")
    st.markdown("- **Historical label:** the dataset labels applicants as good or bad credit risk; it is not a verified future-default outcome over a stated time horizon.\n- **Age and other attributes:** the data contains personal and potentially sensitive or proxy characteristics. Their inclusion requires careful review.\n- **Dataset age and context:** this is a historical German dataset and may not represent current lending populations, products, or economic conditions.\n- **Probability calibration:** a predicted class probability should not be assumed to be a calibrated real-world default probability.\n- **Cost assumptions:** the 1:5 false-positive/false-negative cost ratio is an educational assumption, not a measured financial loss.\n- **No causal explanation:** Logistic Regression associations do not establish that a feature causes credit risk.")
    st.markdown("#### Responsible use safeguards")
    st.markdown("1. Keep a human reviewer responsible for any real decision.\n2. Test model performance across relevant applicant groups before any operational use.\n3. Review whether sensitive or proxy variables should be excluded or treated differently.\n4. Monitor data drift, prediction quality and error rates over time.\n5. Provide transparent explanations and a route for applicants to challenge or correct data.\n6. Do not use this classroom prototype to approve, price, or reject real credit applications.")
    st.markdown("#### Project methodology")
    st.write("The saved Logistic Regression pipeline uses one-hot encoding for categorical predictors and standardisation for numerical predictors. The notebook documents a stratified 80/20 train-test split with random_state=42. Threshold selection was explored on a validation split, then the candidate 10% threshold was compared on the held-out test set.")
    st.markdown('<div class="warning">The notebook’s threshold-selection workflow should be strengthened before claiming a final production threshold: select the threshold using validation data, refit the final model on the full training portion, and evaluate once on an untouched test set. This dashboard reports the existing project analysis and does not silently claim that this refinement has been completed.</div>', unsafe_allow_html=True)

st.markdown('<div class="footer">CREDIT RISK INTELLIGENCE &nbsp; | &nbsp; MBA BUSINESS ANALYTICS CAPSTONE &nbsp; | &nbsp; IILM UNIVERSITY<br>Educational prototype · Human review required</div>', unsafe_allow_html=True)
