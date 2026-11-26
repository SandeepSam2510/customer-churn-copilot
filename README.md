# Customer Churn Copilot

A churn-prediction app that does three things:
1. **Predicts** which telecom customers are likely to leave (XGBoost).
2. **Explains** why, for each customer (SHAP).
3. **Recommends** what to do, in plain English (Google Gemini LLM), including a draft outreach message.

An extra "Ask the data" tab lets you query the customer table in natural language.

**Design choice:** the ML model decides *who* is at risk, because tabular prediction is where gradient boosting is more accurate, cheaper and more reliable than an LLM. The LLM is used only as an explanation and action layer, and it receives only the facts and SHAP drivers it should talk about.

## Screenshots
| At-risk customers | Model and business impact (SHAP) |
|---|---|
| ![At-risk](screenshots/1_at_risk_customers.png) | ![SHAP](screenshots/2_model_and_shap.png) |

**LLM-generated retention plan for one customer**

![Retention plan](screenshots/3_retention_plan.png)

## Data
IBM Telco Customer Churn dataset: 7,043 customers, 20 features, about 26.5% churn (`data/telco.csv`).

## Method
- Stratified 80/20 train/test split; 5-fold cross-validation on the training set only.
- Class imbalance handled with class weights (`class_weight`, `scale_pos_weight`); models compared on PR-AUC.
- Compared Logistic Regression and XGBoost; XGBoost selected.
- **Profit-based decision threshold** chosen from out-of-fold predictions, instead of the default 0.5.
- SHAP for global feature effects and per-customer explanations.
- LLM prompt includes customer facts and top SHAP drivers, and tells the model not to invent information. If the API call fails, the app falls back to a rule-based template.

## Results (held-out test set, 1,409 customers)
| Metric | Value |
|---|---|
| ROC-AUC | 0.8455 |
| PR-AUC | 0.663 |
| Decision threshold (profit-optimal) | 0.45 |
| Churn recall / precision | 0.83 / 0.50 |
| Customers flagged for outreach | 624 of 1,409 |
| Expected campaign profit (targeted) | 15,330 |
| Expected campaign profit (contact everyone) | 5,480 |

Profit assumptions (adjustable in `train.py`): offer cost 20, customer value 300, 30% of true churners saved by an offer. **These numbers are assumptions, not real company data.**

## Run it
```bash
python -m venv venv
venv\Scripts\activate            # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python train.py                  # trains and saves ./artifacts

# optional: enable live LLM output (get a key at aistudio.google.com/apikey)
set GEMINI_API_KEY=your_key      # PowerShell: $env:GEMINI_API_KEY="your_key"
streamlit run app.py
```
Without a key the app still runs and uses template text.

## Findings and limitations
- The LLM text is not automatically evaluated. In manual checks I found a case where the plan mentioned risk factors (payment method, no tech support) that were true of the customer but were not among the top SHAP drivers shown, so grounding is imperfect.
- The "Ask the data" feature first ignored a filter because the LLM did not know the column values; adding the allowed values to the prompt fixed it. It also runs LLM-written pandas code (restricted, no builtins), which is not production-safe.
- The dataset is a static snapshot: no time-based validation, no drift monitoring.
- Flagging 44% of customers favours recall; a real campaign would also weigh capacity and offer cost.

## Possible next steps
Add LightGBM, probability calibration, an automated LLM evaluation rubric, unit tests, and Streamlit Cloud deployment (API key via secrets).
