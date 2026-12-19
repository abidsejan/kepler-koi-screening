"""Draws the full system-architecture figure (Fig. 1) as a flowchart with matplotlib.
Run:  python code/03_draw_architecture.py   (needs results/ from 01_run_experiments.py)"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Rectangle, Ellipse, Polygon)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
S = json.load(open(os.path.join(RES, "summary.json")))
L = S["data_log"]
T = pd.read_csv(os.path.join(RES, "test_results.csv")).set_index("model")
BEST = S["proposed_name"]
r = T.loc[BEST]
pc = np.load(os.path.join(RES, "candidate_probabilities.npy"))

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "savefig.dpi": 400})
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, GRAY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#7a7a7a"
INK = "#1b1b1b"
W, H = 7.16, 4.87
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def rbox(x, y, w, h, fc, ec="#222222", lw=0.8, ls="-", rs=0.05, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rs}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p); return p


def rect(x, y, w, h, fc, ec="#222222", lw=0.8, z=3):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))


def txt(x, y, s, fs=6.0, bold=False, ha="center", va="center", color=INK, z=6, **kw):
    ax.text(x, y, s, fontsize=fs, fontweight="bold" if bold else "normal", ha=ha, va=va, color=color, zorder=z, **kw)


def arrow(p, q, rad=0.0, lw=1.0, color="#222222", ms=8, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


def line(xs, ys, lw=1.0, color="#222222", z=5):
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="butt")


def multiline(x, y, lines, fs=5.8, step=0.125, ha="center", bold_first=False):
    for i, s in enumerate(lines):
        txt(x, y - i * step, s, fs=fs, ha=ha, bold=(bold_first and i == 0))


# =============================================================== ROW 1
# database cylinder icon
cx, cw, ch = 0.62, 0.78, 0.17
for k, yy in enumerate([3.94, 4.12, 4.30]):
    ax.add_patch(Rectangle((cx - cw / 2, yy), cw, 0.18, fc="#FFF1C9", ec=INK, lw=0.8, zorder=2 + k * 0.01))
    ax.add_patch(Ellipse((cx, yy), cw, ch, fc="#FFF1C9", ec=INK, lw=0.8, zorder=2 + k * 0.01))
    ax.add_patch(Ellipse((cx + 0.2, yy + 0.0), 0.07, 0.045, fc="white", ec=INK, lw=0.6, zorder=3))
ax.add_patch(Ellipse((cx, 4.48), cw, ch, fc="#FFF1C9", ec=INK, lw=0.8, zorder=4))
txt(0.62, 4.68, "Input Dataset", fs=7.2, bold=True)
txt(0.62, 3.72, "NASA Kepler KOI", fs=6.0, bold=True)
txt(0.62, 3.60, "cumulative table", fs=6.0, bold=True)
txt(0.62, 3.46, f"{L['rows_raw']:,} rows, 50 columns", fs=5.6)

# scroll with label summary
sx, sy, sw, sh = 1.62, 3.70, 1.52, 0.82
rbox(sx, sy, sw, sh, "white", rs=0.07)
ax.add_patch(Ellipse((sx + 0.04, sy + sh - 0.02), 0.16, 0.11, fc="white", ec=INK, lw=0.8, zorder=3))
ax.add_patch(Ellipse((sx + sw - 0.04, sy + 0.02), 0.16, 0.11, fc="white", ec=INK, lw=0.8, zorder=3))
multiline(sx + sw / 2, sy + sh - 0.15, ["3 disposition labels", f"Confirmed  {L['class_counts_raw']['CONFIRMED']:,}",
          f"False positive  {L['class_counts_raw']['FALSE POSITIVE']:,}", f"Candidate  {L['class_counts_raw']['CANDIDATE']:,}"],
          fs=5.8, step=0.15)
arrow((1.06, 4.22), (1.60, 4.22))

# Data preparation group
gx, gy, gw, gh = 3.55, 3.42, 3.46, 1.17
rbox(gx, gy, gw, gh, "white", ls=(0, (4, 2.5)), lw=0.9, rs=0.12, z=1)
txt(gx + gw / 2, gy + gh + 0.12, "Data Preparation", fs=7.2, bold=True)
rbox(gx + 0.12, gy + 0.72, gw - 0.24, 0.36, "#DCE8F7", rs=0.02)
txt(gx + gw / 2, gy + 0.90, f"Binary task: Confirmed (1) vs False positive (0), {L['rows_binary']:,} rows", fs=5.9, bold=True)
line([gx + 0.12, gx + gw - 0.12], [gy + 0.66, gy + 0.66], lw=0.6, color="#555555")
ax.lines[-1].set_linestyle((0, (3, 2)))
bw3 = (gw - 0.24 - 0.12) / 3
rbox(gx + 0.12, gy + 0.27, bw3, 0.33, "#E8F6F0", rs=0.02)
txt(gx + 0.12 + bw3 / 2, gy + 0.435, "EDA", fs=5.6, bold=True)
txt(gx + 0.12 + bw3 / 2, gy + 0.335, "counts, gaps, shapes", fs=5.0)
rbox(gx + 0.18 + bw3, gy + 0.27, bw3, 0.33, "#FBD9C0", rs=0.02)
txt(gx + 0.18 + bw3 * 1.5, gy + 0.435, "Leakage control", fs=5.6, bold=True)
txt(gx + 0.18 + bw3 * 1.5, gy + 0.335, "IDs, flags, score out", fs=5.0)
rbox(gx + 0.24 + 2 * bw3, gy + 0.27, bw3, 0.33, "#DCE8F7", rs=0.02)
txt(gx + 0.24 + bw3 * 2.5, gy + 0.435, "Host-star split", fs=5.6, bold=True)
txt(gx + 0.24 + bw3 * 2.5, gy + 0.335, f"{L['n_train']:,} / {L['n_test']:,} (80/20)", fs=5.0)
txt(gx + gw / 2, gy + 0.11, f"{L['n_candidates']:,} CANDIDATE rows held out; split precedes all fitting", fs=5.5, color="#444444", style="italic")
arrow((3.14, 4.11), (3.53, 4.11))

# =============================================================== ROW 2
# environment box
ex, ew, eh = 0.15, 1.5, 0.80
ty, th = 1.86, 1.30
ey = ty + th / 2 - eh / 2
txt(ex + ew / 2, ey + eh + 0.13, "Environment Setup", fs=7.2, bold=True)
rect(ex, ey, ew, eh, "#DCE8F7")
multiline(ex + ew / 2, ey + eh - 0.12, ["Python 3.13, 2 CPU cores", "scikit-learn, imbalanced-learn,", "XGBoost, SHAP", "no GPU, random seed 42"], fs=5.6, step=0.14)

# model training group
tx, tw = 1.95, 3.85
txt(tx + tw / 2, ty + th + 0.13, "Model Training", fs=7.2, bold=True)
rect(tx, ty, tw, th, "#E3EFD8", ec="#333333", lw=0.9, z=2)
rect(tx + 0.12, ty + th - 0.30, tw - 0.24, 0.22, "#FFD98A")
txt(tx + tw / 2, ty + th - 0.19, "Fold-wise preprocessing: median impute, signed log, z-score", fs=5.7, bold=True)
rect(tx + 0.12, ty + 0.08, tw - 0.24, th - 0.46, "#EDEDED", ec="#666666", lw=0.7)
multiline(tx + tw / 2, ty + 0.80, ["Features: Base 13 | Base+Err 33 | RFECV | PCA",
                                        "Imbalance: none | weights | SMOTE | oversampling",
                                        "LR, KNN, SVM, DT, RF, AdaBoost, XGBoost",
                                        "Stacking ensemble: RF + XGB + SVM, LR meta",
                                        "Grid search, 5-fold StratifiedGroupKFold"], fs=5.6, step=0.13)
arrow((ex + ew + 0.01, ty + th / 2), (tx - 0.01, ty + th / 2))
# prep -> training
arrow((5.1, gy - 0.0), (5.1, ty + th + 0.01))
# held-out test set (snip-corner document)
dx, dy, dw, dh = 6.12, 2.14, 0.92, 0.72
ax.add_patch(Polygon([[dx, dy], [dx + dw, dy], [dx + dw, dy + dh - 0.14], [dx + dw - 0.14, dy + dh], [dx, dy + dh]],
                     closed=True, fc="#EDEDED", ec=INK, lw=0.8, zorder=3))
multiline(dx + dw / 2, dy + dh - 0.17, ["Held-out", f"test set", f"{L['n_test']:,} KOIs", "used once"], fs=5.7, step=0.13, bold_first=True)
arrow((6.58, gy), (6.58, dy + dh + 0.01))

# =============================================================== ROW 3
# best model selection
bx, by, bw, bh = 0.15, 1.25, 1.5, 0.42
txt(bx + bw / 2, by + bh + 0.13, "Best Model Selection", fs=7.2, bold=True)
rbox(bx, by, bw, bh, "#8A4B1E", ec="#4a2a10", rs=0.06)
txt(bx + bw / 2, by + bh / 2 + 0.06, "Proposed: tuned stack", fs=6.2, bold=True, color="white")
txt(bx + bw / 2, by + bh / 2 - 0.08, "RF + XGB + SVM, LR meta", fs=5.4, color="white")
# model file (pentagon-style tag)
fx, fy, fw, fh = 0.38, 0.62, 1.05, 0.3
ax.add_patch(Polygon([[fx, fy], [fx + fw, fy], [fx + fw, fy + fh], [fx + 0.14, fy + fh], [fx, fy + fh - 0.12]],
                     closed=True, fc="#2D4F8E", ec="#1a2f57", lw=0.8, zorder=3))
txt(fx + fw / 2 + 0.03, fy + fh / 2, "best_model.pkl", fs=6.2, color="white")
arrow((bx + bw / 2, by), (bx + bw / 2, fy + fh + 0.01))
# training -> best model (diagonal) and -> validation
line([2.07, 2.07], [ty, by + bh / 2], lw=1.0)
arrow((2.07, by + bh / 2), (bx + bw + 0.01, by + bh / 2))
vx, vy, vw, vh = 5.45, 0.92, 1.6, 0.98

# XAI group
xx, xy, xw, xh = 2.2, 0.07, 2.5, 1.68
rbox(xx, xy, xw, xh, "white", ls=(0, (5, 3)), lw=1.0, rs=0.14, z=1)
hx, hy = xx + xw / 2, xy + 0.74
ax.add_patch(Ellipse((hx, hy), 0.74, 0.40, fc="#3F7F2A", ec="#2c5a1c", lw=0.8, zorder=4))
txt(hx, hy, "XAI Module", fs=5.8, bold=True, color="white")


def node(cxn, cyn, w, h, label, fc):
    rbox(cxn - w / 2, cyn - h / 2, w, h, fc, rs=0.05, z=3)
    txt(cxn, cyn, label, fs=5.9, bold=True)


node(xx + 0.50, xy + 1.40, 0.76, 0.26, "SHAP", "#DCE8F7")
node(xx + xw - 0.52, xy + 1.40, 0.84, 0.26, "Permutation", "#E3EFD8")
node(xx + 0.47, hy, 0.66, 0.26, "RF impurity", "#FBD9C0")
node(xx + xw - 0.47, hy, 0.66, 0.26, "LR coef.", "#F6DDEA")
node(hx, xy + 0.18, 1.2, 0.26, "Tree rules (depth 3)", "#FFF1C9")
ac = "#2f6db5"
arrow((xx + 0.62, xy + 1.27), (hx - 0.18, hy + 0.17), lw=0.9, color=ac, ms=7)
arrow((xx + xw - 0.66, xy + 1.27), (hx + 0.18, hy + 0.17), lw=0.9, color=ac, ms=7)
arrow((xx + 0.81, hy), (hx - 0.38, hy), lw=0.9, color=ac, ms=7)
arrow((xx + xw - 0.81, hy), (hx + 0.38, hy), lw=0.9, color=ac, ms=7)
arrow((hx, xy + 0.32), (hx, hy - 0.22), lw=0.9, color=ac, ms=7)
arrow((fx + fw + 0.01, fy + fh / 2), (xx - 0.01, fy + fh / 2))

# feature ranking pages icon (right of XAI)
px, py = 4.88, 0.34
for k in range(3):
    ax.add_patch(Rectangle((px + k * 0.07, py + k * 0.07), 0.46, 0.38, fc="white", ec=INK, lw=0.7, zorder=3 + k))
    if k == 2:
        for j, wv in enumerate([0.36, 0.28, 0.20, 0.12]):
            ax.add_patch(Rectangle((px + 0.14 + 0.02, py + 0.14 + 0.06 + 0.075 * j), wv * 0.7, 0.04, fc=BLUE, ec="none", zorder=7))
txt(px + 0.32, py - 0.1, "Ranked", fs=5.8, bold=True)
txt(px + 0.32, py - 0.2, "features", fs=5.8, bold=True)
arrow((xx + xw + 0.01, 0.55), (px - 0.04, 0.55))

# validation group
vx, vy, vw, vh = 5.57, 0.72, 1.48, 0.92
arrow((5.72, ty), (5.72, vy + vh + 0.01))
arrow((6.9, dy), (6.9, vy + vh + 0.01))
txt(6.35, vy + vh + 0.12, "Model Validation", fs=7.2, bold=True)
rbox(vx, vy, vw, vh, "white", ls=(0, (5, 3)), lw=1.0, rs=0.1, z=1)
rect(vx + 0.18, vy + vh - 0.24, vw - 0.36, 0.17, "#FFD98A")
txt(vx + vw / 2, vy + vh - 0.155, "Test Results", fs=6.2, bold=True)
rect(vx + 0.1, vy + 0.06, vw - 0.2, vh - 0.36, "#DCE8F7")
multiline(vx + 0.16, vy + vh - 0.355, [f"Accuracy: {r['acc']:.4f}", f"Precision: {r['prec']:.4f}",
          f"Recall: {r['rec']:.4f}", f"F1-score: {r['f1']:.4f}", f"ROC-AUC: {r['auc']:.4f}"],
          fs=5.4, step=0.10, ha="left")
arrow((vx + vw / 2, vy), (vx + vw / 2, 0.57))

# screening output (snip-corner box with mini histogram)
ox, oy, ow, oh = 5.57, 0.04, 1.48, 0.52
ax.add_patch(Polygon([[ox + 0.14, oy], [ox + ow, oy], [ox + ow, oy + oh], [ox, oy + oh], [ox, oy + 0.14]],
                     closed=True, fc="#EDEDED", ec=INK, lw=0.8, zorder=3))
txt(ox + 0.55, oy + oh - 0.10, "Screening output", fs=5.9, bold=True)
txt(ox + 0.55, oy + oh - 0.20, f"P(planet) for {L['n_candidates']:,}", fs=5.4)
txt(ox + 0.55, oy + oh - 0.29, "CANDIDATE rows", fs=5.4)
txt(ox + 0.55, oy + oh - 0.41, "decision support only", fs=5.2, style="italic", color="#444444")
ia = fig.add_axes([(ox + 1.0) / W, (oy + 0.08) / H, 0.46 / W, 0.40 / H])
ia.hist(pc, bins=np.linspace(0, 1, 11), color=BLUE, edgecolor="white", lw=0.3)
ia.set_xticks([]); ia.set_yticks([])
for s in ["top", "right"]:
    ia.spines[s].set_visible(False)
ia.patch.set_alpha(0)
for s in ["left", "bottom"]:
    ia.spines[s].set_linewidth(0.5)

os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figures", "fig_architecture.pdf"))
fig.savefig(os.path.join(ROOT, "figures", "fig_architecture.png"))
print("saved fig_architecture")
