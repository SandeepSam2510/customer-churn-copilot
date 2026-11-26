"""Train and evaluate churn models, pick a business-driven threshold, save artifacts.

Run: python train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
OUT = Path("artifacts"); OUT.mkdir(exist_ok=True)

# Assumed business economics (state these in your README / interviews; tweak them)
COST_RETENTION_OFFER = 20    # cost of contacting + discounting one customer
VALUE_SAVED_CUSTOMER = 300   # value of keeping a customer who would have left
SAVE_RATE = 0.30             # fraction of true churners an offer actually saves


def load_raw():
    df = pd.read_csv("data/telco.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def encode(df):
    X = df.drop(columns=["customerID", "Churn"], errors="ignore")
    return pd.get_dummies(X, drop_first=True).astype(float)


def profit_at(y_true, proba, t):
    flagged = proba >= t
    tp = (flagged & (y_true == 1)).sum()
    return tp * SAVE_RATE * VALUE_SAVED_CUSTOMER - flagged.sum() * COST_RETENTION_OFFER


def main():
    raw = load_raw()
    X, y = encode(raw), raw["Churn"]
    idx_tr, idx_te = train_test_split(raw.index, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_te, y_tr, y_te = X.loc[idx_tr], X.loc[idx_te], y.loc[idx_tr], y.loc[idx_te]

    spw = (y_tr == 0).sum() / (y_tr == 1).sum()  # class imbalance weight
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced")),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            eval_metric="logloss", random_state=SEED),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    summary = {}
    for n, m in models.items():
        auc = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
        ap = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="average_precision").mean()
        summary[n] = {"cv_auc": round(auc, 4), "cv_pr_auc": round(ap, 4)}
        print(f"{n:20s} CV AUC={auc:.3f}  PR-AUC={ap:.3f}")
        m.fit(X_tr, y_tr)

    best = max(summary, key=lambda k: summary[k]["cv_pr_auc"])
    model = models[best]
    proba_te = model.predict_proba(X_te)[:, 1]

    # choose threshold that maximises expected profit using out-of-fold train predictions
    proba_tr = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    ts = np.linspace(0.05, 0.95, 91)
    best_t = float(ts[int(np.argmax([profit_at(y_tr.values, proba_tr, t) for t in ts]))])
    pred = (proba_te >= best_t).astype(int)
    print(f"\nBest model: {best} | profit-optimal threshold: {best_t:.2f}")
    print(classification_report(y_te, pred, target_names=["stay", "churn"]))
    test = {"auc": round(roc_auc_score(y_te, proba_te), 4),
            "pr_auc": round(average_precision_score(y_te, proba_te), 4),
            "profit_model": round(float(profit_at(y_te.values, proba_te, best_t)), 0),
            "profit_contact_everyone": round(float(profit_at(y_te.values,
                np.ones(len(y_te)), 0.5)), 0)}
    print("Test:", test)

    # ---- SHAP explanations (use XGBoost for exact tree SHAP) ----
    xgb = models["XGBoost"]
    explainer = shap.TreeExplainer(xgb)
    sv = explainer.shap_values(X_te)
    shap.summary_plot(sv, X_te, show=False, max_display=12)
    plt.savefig(OUT / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()

    joblib.dump({"model": model, "xgb": xgb, "columns": list(X.columns),
                 "threshold": best_t, "best_name": best}, OUT / "model.joblib")
    raw.loc[idx_te].to_csv(OUT / "test_customers.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(
        {"cv": summary, "best": best, "threshold": best_t, "test": test,
         "assumptions": {"offer_cost": COST_RETENTION_OFFER,
                         "customer_value": VALUE_SAVED_CUSTOMER,
                         "save_rate": SAVE_RATE}}, indent=2))


if __name__ == "__main__":
    main()
