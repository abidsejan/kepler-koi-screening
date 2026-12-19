# Preprocessing checklist (against the supplied tabular-ML workflow)

| Step | Status | Where |
|---|---|---|
| 1 EDA / audit: schema, missingness, target distribution, leakage | Done. 30/33 columns have gaps (max 5.6%); missingness is informative (rows missing stellar errors are 0.3% confirmed vs 33% overall); 31.3% confirmed; vetting flags, score, IDs, sky position removed | `code/01c_preprocessing_audit.py`, `results/missingness_audit.csv`, `code/koi_utils.py` |
| 2 Split before any transform; stratified; grouped | Done. 80/20 StratifiedGroupKFold by host star `kepid`; 5-fold group CV for development | `koi_utils.group_split` |
| 3 Duplicates, imputation fitted on train only, outliers | Done. 0 exact duplicates; training-fold median; signed-log instead of deleting outliers | `koi_utils.build_pipeline`, `SignedLog` |
| 3 Missing-indicator flags | Tested, not kept (macro-F1 0.9371 vs 0.9366, within noise) | `results/preprocessing_audit.json` |
| 4 Categorical encoding | Not needed (all 33 inputs numeric, label binary) | paper, Sec. III-C |
| 5 Skew correction and scaling | Done, fitted per training fold (signed log if abs skew > 1, then z-score). Trees are invariant; the progression table shows no gain for XGBoost | `build_pipeline` |
| 6 Feature engineering / selection | RFECV and PCA tested inside folds. Zero-variance: none. 18 pairs with abs Spearman > 0.9 (mostly mirrored err1/err2), kept because tree/regularised models tolerate them. No new derived features were created | `make_rfecv`, audit json |
| 7 Imbalance on training folds only | Done. Class weights as baseline, then SMOTE and random oversampling inside training folds; compared on CV and test | `ablation_imbalance*.csv` |
| 8 Pipeline encapsulation and artifact logging | Done. sklearn/imblearn Pipelines; seed 42; package versions and dataset SHA-256 in `results/preprocessing_audit.json` | `koi_utils.py` |

Not done (and why): no derived/ratio features and no winsorising (signed-log used instead).
