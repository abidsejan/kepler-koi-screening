"""Draws the data/result figures from the files written by 01_run_experiments.py.
Run:  python code/02_make_figures.py     (writes PDF + PNG into figures/)"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from koi_utils import load_binary, pretty, MODEL_NAMES, FULL_FEATURES  # noqa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
summ = json.load(open(f"{RES}/summary.json"))
BEST = summ["proposed_name"]  # the proposed tuned stacking ensemble

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.4,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, GRAY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#7a7a7a"
C_CONF, C_FP, C_CAND = BLUE, VERM, "#9a9a9a"
MCOL = {"Logistic Regression": GRAY, "KNN": SKY, "SVM (RBF)": GREEN, "Decision Tree": PURPLE,
        "Random Forest": ORANGE, "AdaBoost": "#8c6d31", "XGBoost": BLUE, BEST: VERM}
ALL = MODEL_NAMES + [BEST]
SHORT = {"Logistic Regression": "LR", "KNN": "KNN", "SVM (RBF)": "SVM", "Decision Tree": "DT",
         "Random Forest": "RF", "AdaBoost": "AdaBoost", "XGBoost": "XGBoost", BEST: "Proposed"}


def panel(ax, tag):
    ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf")
    fig.savefig(f"{FIG}/{name}.png")
    plt.close(fig)
    print("saved", name)


raw, df, cand, log = load_binary(os.path.join(ROOT, "data", "koi_cumulative_kaggle_mirror.csv"))
conf, fp = df[df.y == 1], df[df.y == 0]

# ------------------------------------------------------------------ Fig. 2  exploratory analysis
fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.5), gridspec_kw={"wspace": 0.42})
ax = axs[0]
cnt = raw["koi_disposition"].value_counts().reindex(["FALSE POSITIVE", "CONFIRMED", "CANDIDATE"])
bars = ax.bar(["FP", "CONF", "CAND"], cnt.values, color=[C_FP, C_CONF, C_CAND], width=0.7)
for b, v in zip(bars, cnt.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 80, f"{v:,}", ha="center", fontsize=6.6)
ax.set_ylabel("Number of KOIs"); ax.set_ylim(0, 5900); panel(ax, "(a)")
ax.tick_params(axis="x", length=0)
specs = [("koi_model_snr", r"$\log_{10}$ model SNR", axs[1], "(b)"),
         ("koi_prad", r"$\log_{10}$ planet radius ($R_\oplus$)", axs[2], "(c)"),
         ("koi_period", r"$\log_{10}$ orbital period (d)", axs[3], "(d)")]
for col, lab, ax, tag in specs:
    a, b = np.log10(fp[col].clip(lower=1e-3).dropna()), np.log10(conf[col].clip(lower=1e-3).dropna())
    lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
    bins = np.linspace(lo, hi, 36)
    ax.hist(a, bins=bins, density=True, histtype="stepfilled", alpha=0.45, color=C_FP, label="False positive")
    ax.hist(b, bins=bins, density=True, histtype="stepfilled", alpha=0.45, color=C_CONF, label="Confirmed")
    ax.hist(a, bins=bins, density=True, histtype="step", color=C_FP, lw=0.8)
    ax.hist(b, bins=bins, density=True, histtype="step", color=C_CONF, lw=0.8)
    ax.set_xlabel(lab); ax.set_ylabel("Density"); panel(ax, tag)
axs[1].legend(frameon=False, loc="upper right", handlelength=1.0, borderaxespad=0.1)
save(fig, "fig_eda")

# ------------------------------------------------------------------ Fig. 3  evaluation curves + confusion matrix
P = np.load(f"{RES}/test_predictions.npz")
yte = P["y_test"]
res = pd.read_csv(f"{RES}/test_results.csv").set_index("model")
fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.7), gridspec_kw={"wspace": 0.5, "width_ratios": [1, 1, 0.9]})
ax = axs[0]
for m in ALL:
    fpr, tpr, _ = roc_curve(yte, P[f"proba_{m}"])
    ax.plot(fpr, tpr, color=MCOL[m], lw=1.6 if m == BEST else 0.9, zorder=3 if m == BEST else 2,
            label=f"{SHORT[m]} ({res.loc[m, 'auc']:.3f})")
ax.plot([0, 1], [0, 1], ls=":", color="k", lw=0.6)
ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate (recall)")
ax.legend(frameon=True, framealpha=0.95, edgecolor="none", facecolor="white", loc="lower right", handlelength=1.3, title="Model (AUC)", title_fontsize=6.4).set_zorder(5)
ax.set_xlim(-0.01, 1); ax.set_ylim(0, 1.01); panel(ax, "(a)")
ax = axs[1]
for m in ALL:
    p, r, _ = precision_recall_curve(yte, P[f"proba_{m}"])
    ax.plot(r, p, color=MCOL[m], lw=1.6 if m == BEST else 0.9, zorder=3 if m == BEST else 2,
            label=f"{SHORT[m]} ({res.loc[m, 'pr_auc']:.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.legend(frameon=True, framealpha=0.95, edgecolor="none", facecolor="white", loc="lower left", handlelength=1.3, title="Model (AP)", title_fontsize=6.4).set_zorder(5)
ax.set_xlim(0, 1); ax.set_ylim(0.3, 1.01); panel(ax, "(b)")
ax = axs[2]
cm = confusion_matrix(yte, P[f"pred_{BEST}"])
cmn = cm / cm.sum(axis=1, keepdims=True)
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}\n({cmn[i, j]*100:.1f}%)", ha="center", va="center", fontsize=7,
                color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xticks([0, 1], ["False\npositive", "Confirmed"]); ax.set_yticks([0, 1], ["False\npositive", "Confirmed"], rotation=90, va="center")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for s in ax.spines.values():
    s.set_visible(True)
ax.set_title("Proposed model", fontsize=7, pad=3); panel(ax, "(c)")
save(fig, "fig_eval")

# ------------------------------------------------------------------ Fig. 4  explainability
import shap
rank = pd.read_csv(f"{RES}/feature_rankings.csv", index_col=0)
norm = rank[["rf_mdi", "stack_perm", "xgb_perm", "xgb_shap"]].clip(lower=0)
norm = norm / norm.max()
top = norm.mean(axis=1).sort_values(ascending=False).index[:10]
fig = plt.figure(figsize=(7.16, 2.05))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.08], wspace=0.62)
ax = fig.add_subplot(gs[0])
labels = [("rf_mdi", "RF impurity (MDI)", ORANGE), ("stack_perm", "Proposed: permutation", GREEN),
          ("xgb_perm", "XGBoost permutation", SKY), ("xgb_shap", "XGBoost mean |SHAP|", BLUE)]
h = 0.2
for k, (c, lab, col) in enumerate(labels):
    ax.barh(np.arange(len(top)) + (k - 1.5) * h, norm.loc[top, c].values, height=h * 0.92, color=col, label=lab)
ax.set_yticks(np.arange(len(top)), [pretty(t) for t in top]); ax.invert_yaxis()
ax.set_xlabel("Importance (scaled to the largest value per method)")
ax.set_xlim(0, 1.05); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.1, columnspacing=1.0, fontsize=6.2); panel(ax, "(a)")
ax2 = fig.add_subplot(gs[1])
S = np.load(f"{RES}/shap_xgb.npz", allow_pickle=True)
names = [pretty(n) for n in S["names"]]
plt.sca(ax2)
shap.summary_plot(S["shap_values"], S["X"], feature_names=names, max_display=10, show=False,
                  plot_size=None, color_bar=True, alpha=0.6)
ax2 = plt.gca()
ax2.set_xlabel("SHAP value (impact on P(planet))", fontsize=7.5)
ax2.tick_params(labelsize=6.8)
for t in ax2.get_yticklabels():
    t.set_fontsize(6.8)
cb = [a for a in fig.axes if a is not ax and a is not ax2]
for c in cb:
    c.tick_params(labelsize=6); c.set_ylabel("Feature value", fontsize=6.5, labelpad=-6)
panel(ax2, "(b)")
save(fig, "fig_xai")

# ------------------------------------------------------------------ Fig. 5  candidate screening
pc = np.load(f"{RES}/candidate_probabilities.npy")
fig, ax = plt.subplots(figsize=(3.45, 1.45))
ax.hist(pc, bins=np.linspace(0, 1, 26), color=C_CAND, edgecolor="white", lw=0.4)
ax.axvline(0.5, color="k", ls=":", lw=0.7)
ax.set_xlabel(f"Predicted probability of CONFIRMED ({BEST})"); ax.set_ylabel("Number of candidates")
sc = summ["candidate_screening"]
ax.text(0.97, 0.93, f"$P\\geq0.9$: {sc['p>=0.9']:,}\n$P\\geq0.5$: {sc['p>=0.5']:,}\n$P\\leq0.1$: {sc['p<=0.1']:,}\n(of {sc['n_candidates']:,})",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.6)
save(fig, "fig_candidates")
