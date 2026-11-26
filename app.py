"""Streamlit app.  Run: streamlit run app.py   (after python train.py)"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from genai import ask_data, explain_customer, top_drivers
from train import encode

ART = Path("artifacts")
st.set_page_config(page_title="Churn Copilot", layout="wide")
st.title("Customer Churn Copilot")
st.caption("XGBoost predicts risk - SHAP explains it - an LLM writes the retention plan.")

if not (ART / "model.joblib").exists():
    st.error("Run `python train.py` first."); st.stop()

b = joblib.load(ART / "model.joblib")
metrics = json.loads((ART / "metrics.json").read_text())
df = pd.read_csv(ART / "test_customers.csv")
X = encode(df).reindex(columns=b["columns"], fill_value=0.0)
df["risk"] = b["model"].predict_proba(X)[:, 1]
thr = b["threshold"]

t1, t2, t3, t4 = st.tabs(["At-risk customers", "Customer copilot", "Ask the data", "Model & business impact"])

with t1:
    flagged = df[df.risk >= thr].sort_values("risk", ascending=False)
    st.metric("Customers flagged for outreach", f"{len(flagged)} of {len(df)}")
    st.dataframe(flagged[["customerID", "risk", "tenure", "Contract", "MonthlyCharges"]].head(50))

with t2:
    cid = st.selectbox("Customer", df.sort_values("risk", ascending=False).customerID.head(100))
    i = df.index[df.customerID == cid][0]
    prob = float(df.loc[i, "risk"])
    st.metric("Churn probability", f"{prob:.0%}")
    up, down = top_drivers(b["xgb"], b["columns"], X.loc[[i]])
    c1, c2 = st.columns(2)
    c1.write("**Raises risk**"); c1.dataframe(up.rename("SHAP"))
    c2.write("**Lowers risk**"); c2.dataframe(down.rename("SHAP"))
    if st.button("Generate retention plan"):
        with st.spinner("Thinking..."):
            st.markdown(explain_customer(df.loc[i], prob, up, down))

with t3:
    q = st.text_input("Ask a question, e.g. 'average monthly charges of customers on month-to-month contracts'")
    if q:
        st.markdown(ask_data(q, df))

with t4:
    st.write(f"**Model:** {metrics['best']} | **AUC:** {metrics['test']['auc']} | **Threshold:** {metrics['threshold']:.2f}")
    st.write(f"Expected profit with model-targeted offers: **{metrics['test']['profit_model']:.0f}** vs contacting everyone: **{metrics['test']['profit_contact_everyone']:.0f}**")
    st.caption(f"Assumptions: {metrics['assumptions']}")
    st.image(str(ART / "shap_summary.png"))
