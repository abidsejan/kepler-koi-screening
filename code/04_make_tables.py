"""Writes every numeric LaTeX table body from results/*.csv|json so the paper has no hand-typed results.
Run:  python code/04_make_tables.py"""
import re
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from koi_utils import pretty, MODEL_NAMES
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, TAB = os.path.join(ROOT, "results"), os.path.join(ROOT, "tables")
os.makedirs(TAB, exist_ok=True)
S = json.load(open(f"{RES}/summary.json"))
PROP = S["proposed_name"]
w = lambda name, rows: open(f"{TAB}/{name}.tex", "w").write(re.sub(r"\s*\\\\\s*$", "", "\n".join(rows)) + "\n")  # last row has no \\; the paper adds it
b = lambda v, bold, nd=3: (f"\\textbf{{{v:.{nd}f}}}" if bold else f"{v:.{nd}f}")

# ---- ablation (CV on the development split): feature sets and imbalance strategies
fs = pd.read_csv(f"{RES}/ablation_feature_sets.csv")
im = pd.read_csv(f"{RES}/ablation_imbalance.csv")
def line(label, d):
    x = d[d.model == "XGBoost"].iloc[0]
    return (f"{label} & {d.f1_macro_mean.mean():.3f} & {x.f1_macro_mean:.3f} & "
            f"{d.rec_mean.mean():.3f} & {d.prec_mean.mean():.3f} \\\\")
rows = [line(l.replace("%", "\\%"), fs[fs.feature_set == l]) for l in
        ["Base (13)", "Base+Err (33)", "RFECV-selected", "PCA (95% var.)"]]
rows.append("\\midrule")
for lab, key in [("No correction", "No correction"), ("Class weights\\textsuperscript{a}", "Class weights"),
                 ("SMOTE", "SMOTE"), ("Random oversampling", "Random oversampling")]:
    rows.append(line(lab, im[im.strategy == key]))
w("ablation_rows", rows)

# ---- all-model comparison on the held-out test split (proposed model last, bold, starred)
T = pd.read_csv(f"{RES}/test_results.csv").set_index("model")
ab = {"Logistic Regression": "Logistic Regression", "KNN": "KNN", "SVM (RBF)": "SVM (RBF)", "Decision Tree": "Decision Tree",
      "Random Forest": "Random Forest", "AdaBoost": "AdaBoost", "XGBoost": "XGBoost"}
rows = []
for m in MODEL_NAMES + [PROP]:
    r, bold = T.loc[m], m == PROP
    name = "\\textbf{Proposed tuned stack*}" if bold else ab[m]
    rows.append(f"{name} & {b(r.acc, bold)} & {b(r.prec, bold)} & {b(r.rec, bold)} & {b(r.f1, bold)} & "
                f"{b(r.f1_macro, bold)} & {b(r.auc, bold)} & {b(r.mcc, bold)} \\\\")
    if m == MODEL_NAMES[-1]:
        rows.append("\\midrule")
w("models_rows", rows)

# ---- progression of techniques (5-fold CV on the development split)
P = pd.read_csv(f"{RES}/progression.csv")
rows = []
for i, r in P.iterrows():
    bold = i == len(P) - 1
    mark = "\\checkmark" if r.kept else "--"
    name = r.technique.replace("&", "\\&")
    name = f"\\textbf{{{name}*}}" if bold else name
    rows.append(f"{name} & {b(r.acc_mean, bold)} & {b(r.prec_mean, bold)} & {b(r.rec_mean, bold)} & "
                f"{b(r.f1_mean, bold)} & {b(r.f1_macro_mean, bold)} & {b(r.auc_mean, bold)} & {mark} \\\\")
w("progression_rows", rows)

# ---- 5-fold validation of the proposed model
F = pd.read_csv(f"{RES}/proposed_5fold.csv", index_col=0)
rows = []
for lab, c in [("Accuracy", "acc"), ("F1-score", "f1"), ("Macro-F1", "f1_macro"), ("ROC-AUC", "auc")]:
    rows.append(f"{lab} & " + " & ".join(f"{v:.3f}" for v in F[c]) + f" & {F[c].mean():.3f}$\\pm${F[c].std(ddof=1):.3f} \\\\")
w("folds_rows", rows)

# ---- last row for the previous-work comparison
r = T.loc[PROP]
w("prior_last_row", [f"\\textbf{{This work*}} & \\textbf{{KOI, star split}} & "
                     f"\\textbf{{{r.acc*100:.1f}}} & \\textbf{{{r.f1*100:.1f}}} & \\textbf{{{r.auc:.3f}}} & \\textbf{{5 methods}} \\\\"])

# ---- XAI summary table
R = pd.read_csv(f"{RES}/feature_rankings.csv", index_col=0)
rho, jac = S["spearman_vs_shap"], S["jaccard_top5_vs_shap"]
def top3(c):
    return ", ".join(pretty(n) for n in R[c].sort_values(ascending=False).index[:3])
spec = [("xgb_shap", "SHAP", "XGB"), ("stack_perm", "Permutation", "Stack"),
        ("xgb_perm", "Permutation", "XGB"), ("rf_mdi", "MDI", "RF"),
        ("lr_abs", "Coefficients", "LR")]
rows = []
for c, meth, mod in spec:
    rr = "--" if c == "xgb_shap" else f"{rho[c + '-xgb_shap']:.2f}"
    jj = "--" if c == "xgb_shap" else f"{jac[c + '-xgb_shap']:.2f}"
    rows.append(f"{meth} ({mod}) & {top3(c)} & {rr} & {jj} \\\\")
w("xai_rows", rows)

# ---- sensitivity of uncertainty columns (used in text only; csv kept for the reader)
for n in ["ablation_rows", "models_rows", "progression_rows", "folds_rows", "prior_last_row", "xai_rows"]:
    print("----", n); print(open(f"{TAB}/{n}.tex").read())
