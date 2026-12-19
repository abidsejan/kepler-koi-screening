"""Sensitivity of XGBoost to groups of uncertainty (error) columns and to the transit epoch.
Same host-star-aware split and folds as 01_run_experiments.py.   Run: python code/01b_sensitivity.py"""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, recall_score, precision_score
sys.path.insert(0, os.path.dirname(__file__))
from koi_utils import *  # noqa
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw, df, cand, log = load_binary(os.path.join(ROOT, "data", "koi_cumulative_kaggle_mirror.csv"))
df = df.reset_index(drop=True)
itr, ite = group_split(df["y"].values, df["kepid"].values)
tr, te = df.iloc[itr].reset_index(drop=True), df.iloc[ite].reset_index(drop=True)
ytr, yte, gtr = tr["y"].values, te["y"].values, tr["kepid"].values
CV = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tr, ytr, gtr))
err = lambda names: [f"{c}_err{k}" for c in names for k in (1, 2)]
TRANSIT = ["koi_period", "koi_time0bk", "koi_impact", "koi_duration", "koi_depth", "koi_prad"]
STELLAR = ["koi_steff", "koi_slogg", "koi_srad"]
no_epoch = [c for c in BASE_FEATURES if c != "koi_time0bk"]
groups = {
    "Base (13)": BASE_FEATURES,
    "Base minus epoch (12)": no_epoch,
    "Base + transit/planet errors (25)": BASE_FEATURES + err(TRANSIT),
    "Base + stellar errors (19)": BASE_FEATURES + err(STELLAR),
    "Base + all errors (33)": FULL_FEATURES,
    "Base + all errors minus epoch (30)": [c for c in FULL_FEATURES if not c.startswith("koi_time0bk")],
}
def pipe(cols_):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("slog", SignedLog()),
                     ("scale", StandardScaler()), ("clf", make_model("XGBoost", class_weight=False))])
rows = []
for name, cols in groups.items():
    cvf = []
    for a, b in CV:
        p = pipe(cols).fit(tr.iloc[a][cols], ytr[a])
        cvf.append(f1_score(ytr[b], p.predict(tr.iloc[b][cols]), average="macro"))
    p = pipe(cols).fit(tr[cols], ytr); ph = p.predict(te[cols])
    rows.append({"feature_group": name, "n_features": len(cols), "cv_macro_f1": np.mean(cvf), "cv_std": np.std(cvf, ddof=1),
                 "test_macro_f1": f1_score(yte, ph, average="macro"), "test_recall": recall_score(yte, ph),
                 "test_precision": precision_score(yte, ph)})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "sensitivity_feature_groups.csv"), index=False)
