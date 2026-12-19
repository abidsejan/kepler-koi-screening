"""
Explainable ML for Kepler KOI screening: CONFIRMED vs FALSE POSITIVE (host-star-aware protocol).

Run:  python code/01_run_experiments.py          (about 40 minutes on 2 CPU cores, seed 42)
Outputs go to results/ and are consumed by 01b_sensitivity.py, 02_make_figures.py,
03_draw_architecture.py and 04_make_tables.py.

Protocol
  * One stratified, group-aware split by host star (kepid): 80% development, 20% held-out test.
  * Every preprocessing step (median imputation, signed-log, scaling, RFECV / PCA, SMOTE) is fitted
    on the training part of each fold only.  Folds are StratifiedGroupKFold(5) on kepid.
  A. feature-set ablation   (7 classifiers x raw/base/full/RFECV/PCA, 5-fold CV)
  B. imbalance study        (7 classifiers x none/class weight/SMOTE/random oversampling, 5-fold CV)
  C. grid-search tuning     (macro-F1, 5-fold CV), then ONE evaluation of every model on the test split
  D. proposed model         (RFECV + tuned stacking ensemble: RF + XGBoost + SVM, logistic meta-learner)
  E. progression table, n-fold results, bootstrap CIs, McNemar tests
  F. explainability         (SHAP, permutation importance, RF impurity, LR coefficients, tree rules)
  G. extras                 (leakage sanity check, screening of CANDIDATE rows)
"""
import json, os, sys, time, warnings, pickle
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.model_selection import StratifiedGroupKFold, ParameterGrid
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, balanced_accuracy_score, matthews_corrcoef,
                             average_precision_score)
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, RandomOverSampler

sys.path.insert(0, os.path.dirname(__file__))
from koi_utils import *  # noqa

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "koi_cumulative_kaggle_mirror.csv")
OUT = os.path.join(ROOT, "results")
CACHE = os.path.join(OUT, "_cache")
os.makedirs(CACHE, exist_ok=True)
T0 = time.time()
rng = np.random.RandomState(SEED)


def tick(msg):
    print(f"[{time.time()-T0:6.0f}s] {msg}", flush=True)


def cached(name, fn):
    p = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(p):
        tick(f"cache hit: {name}")
        return pickle.load(open(p, "rb"))
    out = fn()
    pickle.dump(out, open(p, "wb"))
    return out


# ------------------------------------------------------------------------------------ data + split
raw, df, cand, log = load_binary(DATA)
df = df.reset_index(drop=True)
y_all, g_all = df["y"].values, df["kepid"].values
idx_tr, idx_te = group_split(y_all, g_all)
tr, te = df.iloc[idx_tr].reset_index(drop=True), df.iloc[idx_te].reset_index(drop=True)
ytr, yte, gtr = tr["y"].values, te["y"].values, tr["kepid"].values
assert not set(gtr) & set(te["kepid"].values), "host star in both train and test"
log.update(n_stars=int(df["kepid"].nunique()), n_multi_koi_stars=int((df.groupby("kepid").size() > 1).sum()),
           n_train=int(len(tr)), n_test=int(len(te)), train_pos=int(ytr.sum()), test_pos=int(yte.sum()),
           train_stars=int(len(set(gtr))), test_stars=int(te["kepid"].nunique()), n_candidates=int(len(cand)),
           n_columns_raw=int(raw.shape[1]), missing_prad_rows=int(df["koi_prad"].isna().sum()))
tick(str(log))
CV = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(tr, ytr, gtr))


def prep_pipe():
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("slog", SignedLog()),
                     ("scale", StandardScaler())])


def metrics(y, yhat, score):
    return {"acc": accuracy_score(y, yhat), "prec": precision_score(y, yhat, zero_division=0),
            "rec": recall_score(y, yhat), "f1": f1_score(y, yhat), "f1_macro": f1_score(y, yhat, average="macro"),
            "auc": roc_auc_score(y, score), "mcc": matthews_corrcoef(y, yhat)}


def score_of(model, Z):
    return model.predict_proba(Z)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(Z)


# ------------------------------------------------------------------------------------ fold cache
_fold_cache = {}


def fold_matrices(i, mode):
    """Fold-i train/validation matrices for a feature mode, every transformer fitted on fold-train only."""
    key = (i, mode)
    if key in _fold_cache:
        return _fold_cache[key]
    a, b = CV[i]
    if mode == "raw":                              # no preprocessing at all (XGBoost handles NaN natively)
        Za, Zb = tr.iloc[a][BASE_FEATURES].values.astype(float), tr.iloc[b][BASE_FEATURES].values.astype(float)
    else:
        cols = feature_columns("base" if mode == "base" else "full")
        p = prep_pipe().fit(tr.iloc[a][cols])
        Za, Zb = p.transform(tr.iloc[a][cols]), p.transform(tr.iloc[b][cols])
        if mode == "rfecv":
            sel = make_rfecv().fit(Za, ytr[a])
            Za, Zb = Za[:, sel.support_], Zb[:, sel.support_]
        elif mode == "pca":
            pc = PCA(n_components=0.95, random_state=SEED).fit(Za)
            Za, Zb = pc.transform(Za), pc.transform(Zb)
    _fold_cache[key] = (Za, Zb)
    return Za, Zb


def resample(Z, y, imb):
    if imb == "smote":
        return SMOTE(random_state=SEED, k_neighbors=5).fit_resample(Z, y)
    if imb == "ros":
        return RandomOverSampler(random_state=SEED).fit_resample(Z, y)
    return Z, y


def inner_splits(Z, y, g):
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Z, y, g))


def run_cv(factory, mode, imb="none", needs_groups=False):
    """5-fold CV; factory(groups_or_None) -> unfitted estimator. Returns per-fold metric list."""
    per = []
    for i, (a, b) in enumerate(CV):
        Za, Zb = fold_matrices(i, mode)
        Zr, yr = resample(Za, ytr[a], imb)
        m = factory(inner_splits(Za, ytr[a], gtr[a]) if needs_groups else None).fit(Zr, yr)
        per.append(metrics(ytr[b], m.predict(Zb), score_of(m, Zb)))
    return per


def summarise(per):
    d = pd.DataFrame(per)
    return {**{f"{k}_mean": float(d[k].mean()) for k in d}, **{f"{k}_std": float(d[k].std(ddof=1)) for k in d}}


MODE_LABEL = {"base": "Base (13)", "full": "Base+Err (33)", "rfecv": "RFECV-selected", "pca": "PCA (95% var.)"}
LABEL_MODE = {v: k for k, v in MODE_LABEL.items()}

# ------------------------------------------------------------------------------------ A. feature sets
def stage_A():
    rows = []
    for mode in ["base", "full", "rfecv", "pca"]:
        for m in MODEL_NAMES:
            s = summarise(run_cv(lambda g, m=m: make_model(m, class_weight=False), mode, "none"))
            rows.append({"feature_set": MODE_LABEL[mode], "model": m, **s})
            tick(f"A {mode:6s} {m:20s} macro-F1 {s['f1_macro_mean']:.4f}")
    return pd.DataFrame(rows)


abl = cached("A", stage_A)
abl.to_csv(f"{OUT}/ablation_feature_sets.csv", index=False)
piv = abl.groupby("feature_set")["f1_macro_mean"].mean().sort_values(ascending=False)
BEST_MODE = LABEL_MODE[piv.index[0]]
tick(f"feature sets (mean macro-F1 over models):\n{piv}\n -> selected {BEST_MODE}")

# ------------------------------------------------------------------------------------ B. imbalance
def stage_B():
    rows = []
    for strat, label in [("none", "No correction"), ("class_weight", "Class weights"),
                         ("smote", "SMOTE"), ("ros", "Random oversampling")]:
        for m in MODEL_NAMES:
            if strat == "class_weight" and m in ("KNN", "AdaBoost"):
                continue   # no class-weight option
            cw = strat == "class_weight"
            s = summarise(run_cv(lambda g, m=m, cw=cw: make_model(m, class_weight=cw), BEST_MODE, strat))
            rows.append({"strategy": label, "model": m, **s})
            tick(f"B {strat:12s} {m:20s} macro-F1 {s['f1_macro_mean']:.4f}")
    return pd.DataFrame(rows)


imb = cached("B", stage_B)
imb.to_csv(f"{OUT}/ablation_imbalance.csv", index=False)
imb_mean = imb.groupby("strategy")[["f1_macro_mean", "rec_mean", "prec_mean", "f1_mean", "acc_mean"]].mean()
imb_mean.to_csv(f"{OUT}/ablation_imbalance_mean.csv")
BEST_IMB = {"No correction": "none", "Class weights": "class_weight", "SMOTE": "smote",
            "Random oversampling": "ros"}[imb_mean["f1_macro_mean"].idxmax()]
tick(f"imbalance (means):\n{imb_mean}\n -> selected {BEST_IMB}")
CW = BEST_IMB == "class_weight"
FINAL_IMB = BEST_IMB if BEST_IMB in ("smote", "ros") else "none"

# ------------------------------------------------------------------------------------ C. tuning
GRIDS = {
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10, 100]},
    "KNN": {"n_neighbors": [5, 9, 15, 25], "weights": ["uniform", "distance"]},
    "SVM (RBF)": {"C": [1, 10, 100], "gamma": [0.01, 0.03, 0.1]},
    "Decision Tree": {"max_depth": [4, 6, 8, 12, None], "min_samples_leaf": [1, 5, 10]},
    "Random Forest": {"max_depth": [None, 16, 24], "min_samples_leaf": [1, 2], "max_features": ["sqrt", 0.5]},
    "AdaBoost": {"n_estimators": [100, 300], "learning_rate": [0.3, 1.0]},
    "XGBoost": {"n_estimators": [300, 600], "max_depth": [4, 6], "learning_rate": [0.05, 0.1]},
}


def stage_C():
    best = {}
    for m in MODEL_NAMES:
        t1 = time.time(); bs, bp = -1, None
        for params in ParameterGrid(GRIDS[m]):
            f1m = np.mean([x["f1_macro"] for x in run_cv(
                lambda g, m=m, p=params: make_model(m, class_weight=CW, **p), BEST_MODE, FINAL_IMB)])
            if f1m > bs:
                bs, bp = f1m, params
        best[m] = {"params": bp, "cv_macro_f1": float(bs), "seconds": time.time() - t1}
        tick(f"C tuned {m:20s} {bp} cv macro-F1 {bs:.4f}")
    return best


tuned = cached("C", stage_C)

# ------------------------------------------------------------------------------------ final fits
cols = feature_columns("base" if BEST_MODE == "base" else "full")


def final_prep_and_mask():
    p = prep_pipe().fit(tr[cols])
    Z = p.transform(tr[cols])
    mask = np.ones(Z.shape[1], dtype=bool)
    if BEST_MODE == "rfecv":
        sel = make_rfecv().fit(Z, ytr)
        mask = sel.support_
    return mask


mask = cached("mask", final_prep_and_mask)
kept_names = [c for c, k in zip(cols, mask) if k] if BEST_MODE != "pca" else None
tick(f"features kept: {int(mask.sum())}/{len(cols)}" + ("" if kept_names is None else f" -> {kept_names}"))


def final_pipeline(clf):
    steps = [("impute", SimpleImputer(strategy="median")), ("slog", SignedLog()), ("scale", StandardScaler())]
    if FINAL_IMB == "smote":
        steps.append(("resample", SMOTE(random_state=SEED, k_neighbors=5)))
    elif FINAL_IMB == "ros":
        steps.append(("resample", RandomOverSampler(random_state=SEED)))
    if BEST_MODE == "pca":
        steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
    elif BEST_MODE in ("rfecv",):
        steps.append(("select", FixedSelector(mask)))
    steps.append(("clf", clf))
    return ImbPipeline(steps) if FINAL_IMB in ("smote", "ros") else Pipeline(steps)


def fit_final(m):
    return final_pipeline(make_model(m, class_weight=CW, **tuned[m]["params"])).fit(tr[cols], ytr)


def fitted_models():
    return {m: fit_final(m) for m in MODEL_NAMES}


fitted = fitted_models()

# ------------------------------------------------------------------------------------ D. proposed model
STACK_PARAMS = {k: tuned[k]["params"] for k in ("Random Forest", "XGBoost", "SVM (RBF)")}
PROPOSED = "Proposed (RFECV + tuned stack)" if BEST_MODE == "rfecv" else "Proposed (tuned stack)"


def stack_factory(params):
    return lambda splits: make_stack(params, splits, class_weight=CW)


def stage_D_cv():
    # untuned stack (default base-learner settings) and tuned stack, both with host-star-aware inner folds
    return {"stack_default": run_cv(stack_factory({}), BEST_MODE, FINAL_IMB, needs_groups=True),
            "stack_tuned": run_cv(stack_factory(STACK_PARAMS), BEST_MODE, FINAL_IMB, needs_groups=True)}


stackcv = cached("D_cv", stage_D_cv)
for k, v in stackcv.items():
    tick(f"D {k}: macro-F1 {np.mean([x['f1_macro'] for x in v]):.4f}")
inner_full = inner_splits(np.zeros(len(tr)), ytr, gtr)
proposed = final_pipeline(make_stack(STACK_PARAMS, inner_full, class_weight=CW)).fit(tr[cols], ytr)
tick("proposed stack fitted")

# ------------------------------------------------------------------------------------ test evaluation
probas, preds, results = {}, {}, []
all_models = dict(fitted)
all_models[PROPOSED] = proposed
for m, mod in all_models.items():
    p = score_of(mod, te[cols]); yhat = mod.predict(te[cols])
    probas[m], preds[m] = p, yhat
    cm = confusion_matrix(yte, yhat)
    cvm = tuned[m]["cv_macro_f1"] if m in tuned else float(np.mean([x["f1_macro"] for x in stackcv["stack_tuned"]]))
    results.append({"model": m, "cv_macro_f1": cvm, **metrics(yte, yhat, p),
                    "balanced_acc": balanced_accuracy_score(yte, yhat), "pr_auc": average_precision_score(yte, p),
                    "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])})
    tick(f"TEST {m:32s} acc {results[-1]['acc']:.4f} f1 {results[-1]['f1']:.4f} auc {results[-1]['auc']:.4f}")
res = pd.DataFrame(results)
res.to_csv(f"{OUT}/test_results.csv", index=False)
np.savez(f"{OUT}/test_predictions.npz", y_test=yte, **{f"proba_{k}": v for k, v in probas.items()},
         **{f"pred_{k}": v for k, v in preds.items()})
pd.DataFrame({"model": list(tuned), "cv_macro_f1": [v["cv_macro_f1"] for v in tuned.values()],
              "params": [json.dumps(v["params"], default=str) for v in tuned.values()]}
             ).to_csv(f"{OUT}/tuned_params.csv", index=False)

# ------------------------------------------------------------------------------------ E. progression + folds
def stage_prog():
    xg = lambda g: make_model("XGBoost", class_weight=False)
    rows = []

    def add(name, per, kept):
        s = summarise(per)
        rows.append({"technique": name, "kept": kept, **s})
        tick(f"PROG {name:50s} macro-F1 {s['f1_macro_mean']:.4f}")
    add("Raw XGBoost, 13 base features, no preprocessing", run_cv(xg, "raw"), True)
    add("+ Median imputation, signed-log, scaling", run_cv(xg, "base"), True)
    add("+ 20 uncertainty (error) features (33 total)", run_cv(xg, "full"), BEST_MODE in ("full", "rfecv"))
    add("+ RFECV feature selection", run_cv(xg, "rfecv"), BEST_MODE == "rfecv")
    add("+ SMOTE oversampling (training folds only)", run_cv(xg, BEST_MODE, "smote"), BEST_IMB == "smote")
    add("+ Stacking ensemble (RF + XGB + SVM, default settings)", stackcv["stack_default"], True)
    add("+ Hyper-parameter tuning of base learners (proposed)", stackcv["stack_tuned"], True)
    return rows


prog = pd.DataFrame(cached("prog", stage_prog))
prog.to_csv(f"{OUT}/progression.csv", index=False)
folds = pd.DataFrame(stackcv["stack_tuned"])
folds.index = [f"Fold {i+1}" for i in range(len(folds))]
folds.to_csv(f"{OUT}/proposed_5fold.csv")


def boot_ci(m, n=1000):
    out = {"acc": [], "f1": [], "macro_f1": [], "auc": []}
    for _ in range(n):
        b = rng.randint(0, len(yte), len(yte))
        if len(np.unique(yte[b])) < 2:
            continue
        out["acc"].append(accuracy_score(yte[b], preds[m][b]))
        out["f1"].append(f1_score(yte[b], preds[m][b]))
        out["macro_f1"].append(f1_score(yte[b], preds[m][b], average="macro"))
        out["auc"].append(roc_auc_score(yte[b], probas[m][b]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


boot = {m: boot_ci(m) for m in [PROPOSED, "XGBoost"]}


def mcnemar(a, b):
    ca, cb = preds[a] == yte, preds[b] == yte
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return {"a_only_correct": n01, "b_only_correct": n10,
            "p_value": float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0}


mc = {f"{PROPOSED} vs {m}": mcnemar(PROPOSED, m) for m in MODEL_NAMES}

# ------------------------------------------------------------------------------------ F. explainability
import shap
names = kept_names if kept_names is not None else [f"PC{i+1}" for i in range(fitted["XGBoost"][:-1].transform(te[cols][:2]).shape[1])]


def Xt(pipe, X):
    Z = X
    for name, step in pipe.steps[:-1]:
        if name == "resample":
            continue
        Z = step.transform(Z)
    return Z


sub = rng.choice(len(te), size=min(700, len(te)), replace=False)
xg_pipe, rf_pipe, lr_pipe = fitted["XGBoost"], fitted["Random Forest"], fitted["Logistic Regression"]
Xte_x = Xt(xg_pipe, te[cols])
sv_x = shap.TreeExplainer(xg_pipe.named_steps["clf"]).shap_values(Xte_x[sub])
np.savez(f"{OUT}/shap_xgb.npz", shap_values=sv_x, X=np.asarray(Xte_x[sub]), names=np.array(names),
         raw=te[cols].iloc[sub].values)
shap_abs = pd.Series(np.abs(sv_x).mean(axis=0), index=names)
mdi = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=names)
lr_coef = pd.Series(lr_pipe.named_steps["clf"].coef_[0], index=names)


def perm_series(model, repeats):
    r = permutation_importance(model, te[cols], yte, scoring="f1_macro", n_repeats=repeats,
                               random_state=SEED, n_jobs=1)
    return pd.Series(r.importances_mean, index=cols), pd.Series(r.importances_std, index=cols)


perm_x, perm_x_sd = perm_series(xg_pipe, 15)
perm_p, perm_p_sd = cached("perm_proposed", lambda: perm_series(proposed, 8))
tick("permutation importances done")
dt_pipe = final_pipeline(DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED)).fit(tr[cols], ytr)
dt3_f1 = f1_score(yte, dt_pipe.predict(te[cols]), average="macro")
open(f"{OUT}/decision_tree_depth3_rules.txt", "w").write(export_text(dt_pipe.named_steps["clf"], feature_names=names, decimals=2))
rank = pd.DataFrame({"xgb_shap": shap_abs, "stack_perm": perm_p.reindex(names), "xgb_perm": perm_x.reindex(names),
                     "rf_mdi": mdi, "lr_abs": lr_coef.abs()}).sort_values("xgb_shap", ascending=False)
rank.to_csv(f"{OUT}/feature_rankings.csv")
rho = {f"{a}-xgb_shap": float(spearmanr(rank[a], rank["xgb_shap"]).statistic)
       for a in ["stack_perm", "xgb_perm", "rf_mdi", "lr_abs"]}
rho["stack_perm-xgb_perm"] = float(spearmanr(rank["stack_perm"], rank["xgb_perm"]).statistic)
rho["rf_mdi-stack_perm"] = float(spearmanr(rank["rf_mdi"], rank["stack_perm"]).statistic)
top5 = {c: list(rank[c].sort_values(ascending=False).index[:5]) for c in rank.columns}
jacc = {f"{a}-xgb_shap": len(set(top5[a]) & set(top5["xgb_shap"])) / len(set(top5[a]) | set(top5["xgb_shap"]))
        for a in ["stack_perm", "xgb_perm", "rf_mdi", "lr_abs"]}
pd.DataFrame({"stack_perm_std": perm_p_sd.reindex(names), "xgb_perm_std": perm_x_sd.reindex(names)}
             ).to_csv(f"{OUT}/permutation_std.csv")
lr_coef.to_csv(f"{OUT}/lr_coefficients.csv")

# ------------------------------------------------------------------------------------ G. extras
leak_cols = FULL_FEATURES + ["koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"]
lk = Pipeline([("impute", SimpleImputer(strategy="median")), ("slog", SignedLog()), ("scale", StandardScaler()),
               ("clf", make_model("Random Forest", class_weight=False))]).fit(tr[leak_cols], ytr)
leak = {"rf_with_fpflags_acc": float(accuracy_score(yte, lk.predict(te[leak_cols]))),
        "rf_with_fpflags_macro_f1": float(f1_score(yte, lk.predict(te[leak_cols]), average="macro"))}
pc = proposed.predict_proba(cand[cols])[:, 1]
np.save(f"{OUT}/candidate_probabilities.npy", pc)
screen = {"n_candidates": int(len(pc)), "p>=0.5": int((pc >= .5).sum()), "p>=0.9": int((pc >= .9).sum()),
          "p<=0.1": int((pc <= .1).sum()), "median_p": float(np.median(pc))}
# test-set effect of each imbalance strategy on tuned XGBoost (same hyper-parameters)
alts = {}
for strat in ["none", "class_weight", "smote", "ros"]:
    steps = [("impute", SimpleImputer(strategy="median")), ("slog", SignedLog()), ("scale", StandardScaler())]
    if strat in ("smote", "ros"):
        steps.append(("resample", SMOTE(random_state=SEED) if strat == "smote" else RandomOverSampler(random_state=SEED)))
    if BEST_MODE == "rfecv":
        steps.append(("select", FixedSelector(mask)))
    steps.append(("clf", make_model("XGBoost", class_weight=(strat == "class_weight"), **tuned["XGBoost"]["params"])))
    pp = (ImbPipeline(steps) if strat in ("smote", "ros") else Pipeline(steps)).fit(tr[cols], ytr)
    ph, pr_ = pp.predict(te[cols]), pp.predict_proba(te[cols])[:, 1]
    alts[strat] = metrics(yte, ph, pr_)

summary = {"data_log": log, "selected_feature_set": MODE_LABEL[BEST_MODE], "selected_mode": BEST_MODE,
           "selected_imbalance": BEST_IMB, "n_features_input": len(cols), "n_features_kept": int(mask.sum()),
           "kept_feature_names": kept_names, "tuned": {k: {"params": v["params"], "cv_macro_f1": v["cv_macro_f1"]} for k, v in tuned.items()},
           "proposed_name": PROPOSED, "bootstrap_95ci": boot, "mcnemar_proposed_vs": mc,
           "spearman_vs_shap": rho, "jaccard_top5_vs_shap": jacc, "top5": top5, "decision_tree_depth3_macro_f1": float(dt3_f1),
           "leakage_check": leak, "candidate_screening": screen, "xgb_imbalance_on_test": alts,
           "cv_fold_summary_proposed": summarise(stackcv["stack_tuned"]),
           "runtime_seconds": time.time() - T0}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2, default=str)
tick("DONE")
print(json.dumps(summary, indent=2, default=str)[:3000])
