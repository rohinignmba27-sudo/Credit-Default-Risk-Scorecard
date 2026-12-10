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

st.markdown('<div class="footer">CREDIT RISK INTELLIGENCE &nbsp; | &nbsp; DATA ANALYTICS CAPSTONE &nbsp; | &nbsp; IILM UNIVERSITY<br>Educational prototype · Human review required</div>', unsafe_allow_html=True)
