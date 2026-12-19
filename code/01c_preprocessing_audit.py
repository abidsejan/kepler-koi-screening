"""Preprocessing audit against a standard tabular checklist: schema, missingness, duplicates,
zero-variance, collinearity, missing-indicator test, dataset hash and package versions.
Writes results/preprocessing_audit.json and results/missingness_audit.csv."""
import os, sys, json, hashlib, platform
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import koi_utils as K
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
import sklearn, xgboost

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "koi_cumulative_kaggle_mirror.csv")
RES = os.path.join(ROOT, "results")
raw, df, cand, log = K.load_binary(DATA)
feats = K.feature_columns("full")
X = df[feats].astype(float); y = df["y"].values; g = df["kepid"].values

# missingness audit: share missing and confirmed rate among missing vs observed rows
rows = []
for c in feats:
    m = X[c].isna()
    if m.any():
        rows.append({"column": c, "pct_missing": round(100 * m.mean(), 2),
                     "confirmed_rate_if_missing": round(float(y[m].mean()), 3),
                     "confirmed_rate_if_observed": round(float(y[~m].mean()), 3)})
miss = pd.DataFrame(rows).sort_values("pct_missing", ascending=False)
miss.to_csv(os.path.join(RES, "missingness_audit.csv"), index=False)

audit = {"n_features": len(feats), "duplicates_raw": log["duplicates"],
         "n_columns_with_missing": int(len(miss)), "max_pct_missing": float(miss.pct_missing.max()) if len(miss) else 0.0,
         "zero_variance_features": [c for c in feats if X[c].nunique(dropna=True) <= 1]}
cor = X.corr(method="spearman").abs()
pairs = [(a, b, round(float(cor.loc[a, b]), 3)) for i, a in enumerate(feats) for b in feats[i + 1:] if cor.loc[a, b] > 0.90]
audit["n_pairs_abs_spearman_gt_0.90"] = len(pairs); audit["top_pairs"] = sorted(pairs, key=lambda t: -t[2])[:6]

# does adding binary missing-indicator flags help? (XGBoost, dev split, 5-fold group CV, same preprocessing)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=K.SEED)
tr_idx, te_idx = next(sgkf.split(X, y, g))
Xd, yd, gd = X.iloc[tr_idx], y[tr_idx], g[tr_idx]
flags = Xd[list(miss.column)].isna().astype(int).add_suffix("_missing")
res = {}
for name, XX in [("no_flags", Xd), ("with_flags", pd.concat([Xd, flags], axis=1))]:
    sc = []
    for a, b in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=K.SEED).split(XX, yd, gd):
        pipe = K.build_pipeline(K.make_model("XGBoost", class_weight=False), feature_mode="all_cols", imbalance="none") \
            if False else None
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        p = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", K.make_model("XGBoost", class_weight=False))])
        p.fit(XX.iloc[a], yd[a]); sc.append(f1_score(yd[b], p.predict(XX.iloc[b]), average="macro"))
    res[name] = [round(float(np.mean(sc)), 4), round(float(np.std(sc)), 4)]
audit["missing_indicator_macroF1_mean_sd"] = res

audit["dataset_sha256"] = hashlib.sha256(open(DATA, "rb").read()).hexdigest()
audit["versions"] = {"python": platform.python_version(), "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__, "seed": K.SEED}
json.dump(audit, open(os.path.join(RES, "preprocessing_audit.json"), "w"), indent=1)
print(json.dumps(audit, indent=1)); print(miss.head(8).to_string())
