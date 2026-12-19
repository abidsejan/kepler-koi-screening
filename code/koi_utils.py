"""Shared helpers: data loading, feature groups, preprocessing transformers, model factory."""
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, RandomOverSampler
from xgboost import XGBClassifier

SEED = 42
TARGET = "koi_disposition"

# Physical measurements used as inputs (transit + planetary + stellar)
BASE_FEATURES = [
    "koi_period", "koi_time0bk", "koi_impact", "koi_duration", "koi_depth",
    "koi_prad", "koi_teq", "koi_insol", "koi_model_snr",
    "koi_steff", "koi_slogg", "koi_srad", "koi_kepmag",
]
# 1-sigma uncertainty columns (koi_teq_err* are 100% missing and are dropped)
ERR_FEATURES = [f"{c}_err{k}" for c in
                ["koi_period", "koi_time0bk", "koi_impact", "koi_duration", "koi_depth",
                 "koi_prad", "koi_insol", "koi_steff", "koi_slogg", "koi_srad"]
                for k in (1, 2)]
FULL_FEATURES = BASE_FEATURES + ERR_FEATURES
# Columns that directly encode the vetting outcome or are assigned after labelling
LEAKY_COLUMNS = ["koi_pdisposition", "koi_score", "koi_fpflag_nt", "koi_fpflag_ss",
                 "koi_fpflag_co", "koi_fpflag_ec", "kepler_name", "koi_tce_delivname",
                 "koi_tce_plnt_num"]
ID_COLUMNS = ["rowid", "kepid", "kepoi_name", "ra", "dec"]

PRETTY = {
    "koi_period": "Orbital period", "koi_time0bk": "Transit epoch", "koi_impact": "Impact parameter",
    "koi_duration": "Transit duration", "koi_depth": "Transit depth", "koi_prad": "Planet radius",
    "koi_teq": "Equilibrium temp.", "koi_insol": "Insolation flux", "koi_model_snr": "Model SNR",
    "koi_steff": "Stellar Teff", "koi_slogg": "Stellar log g", "koi_srad": "Stellar radius",
    "koi_kepmag": "Kepler magnitude",
}

def pretty(name):
    if name in PRETTY:
        return PRETTY[name]
    for sfx, tag in (("_err1", " err(+)"), ("_err2", " err(-)")):
        if name.endswith(sfx):
            return PRETTY.get(name[: -len(sfx)], name) + tag
    return name


def load_binary(path):
    """Return the cleaned CONFIRMED-vs-FALSE POSITIVE table and a log of row counts."""
    raw = pd.read_csv(path)
    log = {"rows_raw": int(len(raw)), "duplicates": int(raw.duplicated().sum()),
           "missing_label": int(raw[TARGET].isna().sum())}
    log["class_counts_raw"] = raw[TARGET].value_counts().to_dict()
    cand = raw[raw[TARGET] == "CANDIDATE"].copy()
    df = raw[raw[TARGET].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
    df["y"] = (df[TARGET] == "CONFIRMED").astype(int)
    log["rows_binary"] = int(len(df))
    log["n_confirmed"] = int(df["y"].sum())
    log["n_false_positive"] = int((1 - df["y"]).sum())
    return raw, df, cand, log


class SignedLog(BaseEstimator, TransformerMixin):
    """Signed log1p on columns whose training-set |skewness| exceeds a threshold."""
    def __init__(self, threshold=1.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        sk = np.nan_to_num(skew(X, axis=0, nan_policy="omit"))
        self.mask_ = np.abs(sk) > self.threshold
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        m = self.mask_
        X[:, m] = np.sign(X[:, m]) * np.log1p(np.abs(X[:, m]))
        return X


def make_model(name, class_weight=True, **kw):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight="balanced" if class_weight else None,
                                  random_state=SEED, **kw)
    if name == "KNN":
        return KNeighborsClassifier(**({"n_neighbors": 15} | kw))
    if name == "SVM (RBF)":
        return SVC(kernel="rbf", class_weight="balanced" if class_weight else None,
                   random_state=SEED, **kw)
    if name == "AdaBoost":
        return AdaBoostClassifier(random_state=SEED, **({"n_estimators": 200, "learning_rate": 0.5} | kw))
    if name == "Decision Tree":
        return DecisionTreeClassifier(class_weight="balanced" if class_weight else None,
                                      random_state=SEED, **({"max_depth": 8} | kw))
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=SEED,
                                      class_weight="balanced_subsample" if class_weight else None, **kw)
    if name == "XGBoost":
        spw = kw.pop("scale_pos_weight", 5023 / 2293 if class_weight else 1.0)
        params = dict(n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.9,
                      colsample_bytree=0.9, eval_metric="logloss", n_jobs=2,
                      random_state=SEED, scale_pos_weight=spw) | kw
        return XGBClassifier(**params)
    raise ValueError(name)

MODEL_NAMES = ["Logistic Regression", "KNN", "SVM (RBF)", "Decision Tree", "Random Forest", "AdaBoost", "XGBoost"]


def build_pipeline(model, feature_mode="full", imbalance="class_weight", n_top=12):
    """feature_mode in {base, full, reduced, pca}; imbalance in {none, class_weight, smote, ros}.
    The imputer, scaler, selector and resampler are fitted inside each training fold only."""
    steps = [("impute", SimpleImputer(strategy="median")), ("slog", SignedLog()),
             ("scale", StandardScaler())]
    if imbalance == "smote":
        steps.append(("resample", SMOTE(random_state=SEED, k_neighbors=5)))
    elif imbalance == "ros":
        steps.append(("resample", RandomOverSampler(random_state=SEED)))
    if feature_mode == "reduced":
        steps.append(("select", SelectFromModel(
            RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=SEED,
                                   class_weight="balanced_subsample"),
            threshold=-np.inf, max_features=n_top)))
    elif feature_mode == "pca":
        steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
    steps.append(("clf", model))
    return ImbPipeline(steps) if imbalance in ("smote", "ros") else Pipeline(steps)


def feature_columns(mode):
    return BASE_FEATURES if mode == "base" else FULL_FEATURES


# ---------------------------------------------------------------------------------------------
# Host-star-aware splitting, fixed-mask selector, stacking model (used by 01_run_experiments.py)
# ---------------------------------------------------------------------------------------------
class FixedSelector(BaseEstimator, TransformerMixin):
    """Keeps a pre-computed boolean mask of columns (mask chosen on training data only)."""
    def __init__(self, mask=None):
        self.mask = mask

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)[:, np.asarray(self.mask, dtype=bool)]


def group_split(y, groups, n_splits=5, seed=SEED):
    """First fold of a stratified, group-aware split = held-out test set (no host star in both parts)."""
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, te = next(sgk.split(np.zeros(len(y)), y, groups))
    return tr, te


def make_rfecv(n_jobs=2):
    return RFECV(RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=SEED,
                                        class_weight="balanced_subsample"),
                 step=2, cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                 scoring="f1_macro", min_features_to_select=8, n_jobs=1)


def make_stack(params, inner_splits, class_weight=False):
    """Stacking ensemble: RF + XGBoost + RBF-SVM base learners, logistic-regression meta-learner.
    Meta-features are out-of-fold (inner_splits are host-star-aware), so no base learner sees its own labels."""
    rf = make_model("Random Forest", class_weight, **params.get("Random Forest", {}))
    xg = make_model("XGBoost", class_weight, **params.get("XGBoost", {}))
    sv = make_model("SVM (RBF)", class_weight, **params.get("SVM (RBF)", {}))
    return StackingClassifier(
        estimators=[("rf", rf), ("xgb", xg), ("svm", sv)],
        final_estimator=LogisticRegression(max_iter=2000, random_state=SEED),
        cv=inner_splits, stack_method="auto", n_jobs=1)
