"""
main.py — Streamlit UI
Customer Churn Predictor + AI Retention Agent
"""

import sys, os
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from churn_model import generate_sample_data, train_model, score_all_customers, load_model
from retention_agent import generate_retention_message

st.set_page_config(page_title="Churn Predictor AI", page_icon="📉", layout="wide")

st.markdown("""
<style>
.main-header{background:linear-gradient(135deg,#1e1b4b,#312e81);padding:2rem;border-radius:12px;text-align:center;margin-bottom:2rem}
.main-header h1{color:#a78bfa;margin:0}
.main-header p{color:#94a3b8;margin:.5rem 0 0}
.risk-high{background:#fee2e2;border-left:4px solid #ef4444;padding:.5rem 1rem;border-radius:4px}
.risk-med{background:#fef3c7;border-left:4px solid #f59e0b;padding:.5rem 1rem;border-radius:4px}
.risk-low{background:#d1fae5;border-left:4px solid #10b981;padding:.5rem 1rem;border-radius:4px}
</style>""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
  <h1>📉 Customer Churn Predictor + AI Retention Agent</h1>
  <p>Predict which customers will leave — then automatically generate personalized retention messages</p>
</div>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    api_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY",""))
    if api_key: os.environ["OPENAI_API_KEY"] = api_key
    st.markdown("---")
    st.markdown("### 📊 Model Info")
    model_path = Path(__file__).parent.parent / "data" / "models" / "churn_model.pkl"
    if model_path.exists():
        st.success("Model loaded ✅")
    else:
        st.warning("No model yet — train one first")

tab1, tab2, tab3 = st.tabs(["🎯 Train & Score", "👤 Single Customer", "📧 Retention Campaigns"])

with tab1:
    st.markdown("#### Upload Customer Data or Use Demo Data")
    use_demo = st.checkbox("Use demo data (1,000 synthetic customers)", value=True)
    uploaded = None if use_demo else st.file_uploader("Upload CSV", type="csv")

    if st.button("🚀 Train Model & Score All Customers"):
        with st.spinner("Loading data..."):
            if use_demo:
                df = generate_sample_data(1000)
                st.success("Demo data loaded: 1,000 customers")
            else:
                df = pd.read_csv(uploaded)

        with st.spinner("Training XGBoost model..."):
            result = train_model(df)
            m = result["metrics"]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ROC-AUC", m["roc_auc"])
        col2.metric("Churn Rate", f"{m['churn_rate']*100:.1f}%")
        col3.metric("Precision (Churn)", f"{m['classification_report']['1']['precision']:.2f}")
        col4.metric("Recall (Churn)", f"{m['classification_report']['1']['recall']:.2f}")

        with st.spinner("Scoring all customers..."):
            try:
                model, encoders = load_model()
                scored = score_all_customers(df, model, encoders)
            except Exception as e:
                st.error(f"Scoring error: {e}")
                st.stop()

        st.session_state["scored_df"] = scored

        st.markdown("#### Feature Importance (SHAP)")
        fi = result["feature_importance"]
        fi_df = pd.DataFrame(list(fi.items()), columns=["Feature","Importance"]).sort_values("Importance")
        fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Purples")
        fig.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                          font_color="#94a3b8", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Risk Distribution")
        risk_counts = scored["risk_tier"].value_counts()
        fig2 = go.Figure(go.Pie(
            labels=risk_counts.index, values=risk_counts.values,
            marker_colors=["#ef4444","#f59e0b","#10b981"],
            hole=0.4
        ))
        fig2.update_layout(paper_bgcolor="#0d1117", font_color="#94a3b8")
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### High Risk Customers (Top 20)")
        high_risk = scored[scored["risk_tier"]=="High"].head(20)
        st.dataframe(high_risk[["customer_id","churn_probability","risk_tier",
                                 "tenure_months","monthly_charges","last_login_days_ago"]],
                     use_container_width=True)

with tab2:
    st.markdown("#### Score a Single Customer")
    c1, c2 = st.columns(2)
    with c1:
        tenure       = st.slider("Tenure (months)", 1, 72, 12)
        monthly      = st.slider("Monthly Charges ($)", 20, 120, 65)
        total        = st.number_input("Total Charges ($)", 50.0, 9000.0, 800.0)
        num_products = st.slider("Number of Products", 1, 5, 2)
    with c2:
        tickets      = st.slider("Support Tickets (90 days)", 0, 10, 2)
        last_login   = st.slider("Days Since Last Login", 0, 180, 30)
        open_rate    = st.slider("Email Open Rate", 0.0, 1.0, 0.3)
        contract     = st.selectbox("Contract Type", ["Month-to-Month","One Year","Two Year"])
        payment      = st.selectbox("Payment Method", ["Credit Card","Bank Transfer","Electronic Check"])

    customer = {"customer_id":"DEMO_001","tenure_months":tenure,"monthly_charges":monthly,
                "total_charges":total,"num_products":num_products,
                "support_tickets_last_90d":tickets,"last_login_days_ago":last_login,
                "email_open_rate":open_rate,"contract_type":contract,"payment_method":payment}

    if st.button("🔍 Predict Churn Risk"):
        if not model_path.exists():
            st.error("Train the model first (Tab 1)")
        else:
            model, encoders = load_model()
            from churn_model import predict_churn
            pred = predict_churn(customer, model, encoders)
            st.session_state["last_customer"] = customer
            st.session_state["last_pred"]     = pred

            risk_class = {"High":"risk-high","Medium":"risk-med","Low":"risk-low"}[pred["risk_tier"]]
            st.markdown(f"""
<div class="{risk_class}">
  <h3>Churn Probability: {pred['churn_probability']*100:.1f}% — {pred['risk_tier']} Risk</h3>
</div>""", unsafe_allow_html=True)

            st.markdown("**Top Risk Drivers:**")
            for f in pred["top_risk_factors"]:
                st.markdown(f"- `{f['feature']}` (impact: {f['impact']:+.4f})")

with tab3:
    st.markdown("#### AI-Generated Retention Messages")
    if "last_customer" not in st.session_state:
        st.info("Score a customer in Tab 2 first, then come back here.")
    else:
        st.markdown(f"**Customer:** {st.session_state['last_pred']['customer_id']}  |  "
                    f"Risk: **{st.session_state['last_pred']['risk_tier']}**  |  "
                    f"Churn Prob: **{st.session_state['last_pred']['churn_probability']*100:.1f}%**")
        if st.button("✉️ Generate Retention Email"):
            if not os.getenv("OPENAI_API_KEY"):
                st.error("Add OpenAI API key in sidebar")
            else:
                with st.spinner("Writing personalized retention email..."):
                    msg = generate_retention_message(
                        st.session_state["last_customer"],
                        st.session_state["last_pred"]
                    )
                st.markdown("**Generated Email:**")
                st.text_area("", value=msg, height=200)
                st.download_button("⬇️ Download Email", msg, "retention_email.txt")
