"""GenAI layer: turns model output (probability + SHAP drivers) into plain-language
explanations and a retention plan. Uses Google Gemini if GEMINI_API_KEY is set;
otherwise falls back to a rule-based template so the app always runs.

Design rule: the ML model decides WHO is at risk; the LLM only explains and
drafts actions from facts we pass in. It is told not to invent facts.
"""
import os

import numpy as np
import pandas as pd
import shap

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")  # override via env var if needed

FACT_COLS = ["tenure", "Contract", "MonthlyCharges", "InternetService",
             "TechSupport", "OnlineSecurity", "PaymentMethod", "PaperlessBilling",
             "SeniorCitizen", "Partner", "Dependents"]


def top_drivers(xgb, columns, x_row, k=4):
    """Top-k SHAP features pushing churn risk up or down for ONE customer."""
    sv = shap.TreeExplainer(xgb).shap_values(x_row)[0]
    s = pd.Series(sv, index=columns)
    up = s[s > 0].nlargest(k)
    down = s[s < 0].nsmallest(2)
    return up, down


def build_prompt(customer: pd.Series, prob: float, up, down) -> str:
    facts = "\n".join(f"- {c}: {customer[c]}" for c in FACT_COLS if c in customer)
    ups = "\n".join(f"- {n} (impact +{v:.2f})" for n, v in up.items())
    downs = "\n".join(f"- {n} (impact {v:.2f})" for n, v in down.items())
    return f"""You are a customer-retention analyst at a telecom company.
A churn model scored this customer at {prob:.0%} probability of leaving.

Customer facts:
{facts}

Factors increasing churn risk (from SHAP):
{ups}
Factors reducing churn risk:
{downs}

Write, using ONLY the information above (do not invent facts or offers' prices):
1. WHY: 2 sentences explaining the risk in plain English for a non-technical manager.
2. ACTIONS: 3 concrete, prioritised retention actions tailored to this customer.
3. MESSAGE: a short, friendly 3-sentence outreach message to the customer.
Keep it under 200 words."""


def fallback(customer, prob, up):
    reasons = ", ".join(up.index[:3]) or "no strong risk factors"
    acts = ["Offer a discounted 1-year contract" if customer.get("Contract") == "Month-to-month"
            else "Send a loyalty reward",
            "Offer a free trial of Tech Support / Online Security" if customer.get("TechSupport") == "No"
            else "Schedule a satisfaction call",
            "Review the plan for a cheaper fit" if customer.get("MonthlyCharges", 0) > 70
            else "Send a usage-tips email"]
    return (f"(Template mode - set ANTHROPIC_API_KEY for AI-generated text)\n\n"
            f"WHY: Risk is {prob:.0%}, mainly driven by: {reasons}.\n\nACTIONS:\n"
            + "\n".join(f"{i+1}. {a}" for i, a in enumerate(acts)))


def _llm(prompt: str, max_tokens: int = 600) -> str:
    """Single place that talks to the LLM (easy to swap providers)."""
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resp = client.models.generate_content(
        model=MODEL_NAME, contents=prompt,
        config=types.GenerateContentConfig(max_output_tokens=max_tokens))
    return resp.text.strip()


def explain_customer(customer, prob, up, down) -> str:
    if not os.getenv("GEMINI_API_KEY"):
        return fallback(customer, prob, up)
    try:
        return _llm(build_prompt(customer, prob, up, down))
    except Exception as e:  # network/key/model errors should not crash the app
        return fallback(customer, prob, up) + f"\n\n[LLM call failed: {e}]"


def ask_data(question: str, df: pd.DataFrame) -> str:
    """Natural-language analytics: LLM writes a pandas expression, we run it.
    NOTE: eval of model-written code is unsafe in production; here it is
    restricted to a copy of the DataFrame with no builtins."""
    if not os.getenv("GEMINI_API_KEY"):
        return "Set GEMINI_API_KEY to enable natural-language questions."
    try:
        cats = {c: df[c].dropna().unique().tolist()[:8]
                for c in df.columns if df[c].dtype == object and c != "customerID"}
        prompt = prompt = (f"DataFrame `df` columns: {list(df.columns)}\n"
                  f"Allowed values for text columns: {cats}\n"
                  f"Write ONE pandas expression (no imports, no assignment) answering: {question}\n"
                  "Apply any filters the question mentions, using the exact values above. "
                  "Return only the expression, no explanation, no code fences.")
        expr = _llm(prompt, 200).strip("`").strip()
        if expr.startswith("python"):
            expr = expr[6:].strip()
        res = eval(expr, {"__builtins__": {}}, {"df": df.copy(), "pd": pd, "np": np})
        return f"`{expr}`\n\n{res}"
    except Exception as e:
        return f"Could not answer: {e}"
