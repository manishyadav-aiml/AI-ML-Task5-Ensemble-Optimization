import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# AI & ML – Task 5: Ensemble Learning, Model Optimization & Real-World ML Pipeline
**Problem:** binary classification – malignant vs benign breast tumour. **Dataset:** Breast Cancer Wisconsin (scikit-learn built-in, 569 samples, 30 features – the dataset *recommended* by the task sheet).

| # | Mandatory deliverable | Where |
|---|---|---|
| 1 | Jupyter notebook | this file |
| 2 | Model comparison results | Part I (`model_comparison_table.csv`) |
| 3 | GridSearchCV output | Part H (`gridsearch_results.csv`) |
| 4 | Final evaluation metrics | Part J |
| 5 | 2–3 page report: model comparison, optimization explanation, final decision | `AI_ML_Task5_Report.pdf` |

Optional (advanced) items also done: **XGBoost** (Part H-4), **Pipeline API** (Part K), **feature-importance visualisation** (Part L), **cross-validation comparison** (Part I-2).

**Convention (same as Task 4):** `0 = malignant`, `1 = benign`. Precision / recall / F1 are reported for **malignant (class 0)**, because a missed cancer is the costliest error. ROC-AUC does not depend on this choice.
""")

md("## Part A – Import libraries")
code("""
import json, time, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, GridSearchCV, StratifiedKFold, RepeatedStratifiedKFold, cross_validate)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, make_scorer, ConfusionMatrixDisplay)
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False        # optional model is skipped automatically if xgboost is not installed

warnings.filterwarnings("ignore")
RS = 42
FIG = Path("figures"); FIG.mkdir(exist_ok=True); Path("models").mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})
print("XGBoost available:", HAS_XGB)
""")

md("""
## Part B – Load dataset  |  Part C – Train-test split (stratified 80/20, `random_state=42`)
""")
code("""
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")                     # 0 = malignant, 1 = benign
print("Samples:", X.shape[0], "| Features:", X.shape[1], "| Missing:", int(X.isna().sum().sum()))
print("Malignant (0):", int((y == 0).sum()), f"({(y == 0).mean():.1%})", "| Benign (1):", int((y == 1).sum()), f"({(y == 1).mean():.1%})")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RS, stratify=y)
print("Train:", X_train.shape, "| Test:", X_test.shape, "| malignant share train/test: %.3f / %.3f" % ((y_train == 0).mean(), (y_test == 0).mean()))
""")

md("""
## Part D – Feature scaling
`StandardScaler` is fitted on the training data only. It is needed by **Logistic Regression** (distance/gradient based) but **not** by tree ensembles (Random Forest, Gradient Boosting, XGBoost split on thresholds, so monotonic scaling changes nothing) – exactly why the sheet gives scaled data to LR and raw data to RF/GB.
Inside cross-validation, the scaler is wrapped with the model in a `Pipeline` so it is re-fitted on each training fold (no leakage).
""")
code("""
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

def lr_pipe(**kw): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RS, **kw))

def evaluate(model, Xte, yte, Xtr=None, ytr=None):
    \"\"\"Test metrics with malignant (0) as the positive class.\"\"\"
    pred, prob1 = model.predict(Xte), model.predict_proba(Xte)[:, 1]
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[1, 0]).ravel()
    d = {"Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred, pos_label=0), "Recall": recall_score(yte, pred, pos_label=0),
         "F1": f1_score(yte, pred, pos_label=0), "ROC-AUC": roc_auc_score(yte, prob1), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}
    if Xtr is not None: d["Train Accuracy"] = accuracy_score(ytr, model.predict(Xtr))
    return d
""")

md("## Part E – Baseline model: Logistic Regression")
code("""
model_lr = LogisticRegression(max_iter=1000)
model_lr.fit(X_train_scaled, y_train)                      # exactly as in the task sheet
y_pred_lr = model_lr.predict(X_test_scaled)
print(classification_report(y_test, y_pred_lr, target_names=["Malignant (0)", "Benign (1)"], digits=4))
lr_base = lr_pipe().fit(X_train, y_train)                  # same model as a Pipeline (used from here on)
print("Pipeline version gives identical predictions:", bool((lr_base.predict(X_test) == y_pred_lr).all()))
""")

md("""
## Part F – Random Forest (bagging)
**Idea:** train many decision trees on different *bootstrap samples* and random feature subsets, then **average/vote**. Individual trees overfit (high variance) but their errors are partly independent, so averaging cancels noise -> lower variance, much less overfitting than one tree.
""")
code("""
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print(classification_report(y_test, y_pred_rf, target_names=["Malignant (0)", "Benign (1)"], digits=4))
""")

md("""
## Part G – Gradient Boosting (boosting)
**Idea:** build *shallow* trees **one after another**; each new tree is trained on the errors (gradients) of the ensemble so far, and its output is added with a small `learning_rate`. Weak learners are combined into a strong one (reduces bias; can overfit if too many/too deep).
""")
code("""
gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)
print(classification_report(y_test, y_pred_gb, target_names=["Malignant (0)", "Benign (1)"], digits=4))
""")

md("""
## Part H – Hyper-parameter tuning with GridSearchCV
### H-1  The grid given in the task sheet (Random Forest, `n_estimators` × `max_depth`, `cv=3`)
""")
code("""
param_grid = {"n_estimators": [50, 100], "max_depth": [3, 5, 7]}
grid = GridSearchCV(RandomForestClassifier(random_state=RS), param_grid, cv=3, return_train_score=True)
grid.fit(X_train, y_train)
print("Best Parameters:", grid.best_params_)
print("Best CV accuracy: %.4f" % grid.best_score_)
sheet_res = pd.DataFrame(grid.cv_results_)[["param_n_estimators", "param_max_depth", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]]
sheet_res.columns = ["n_estimators", "max_depth", "train_acc", "cv_acc", "cv_std", "rank"]
display(sheet_res.sort_values("rank").round(4).reset_index(drop=True))
rf_sheet = grid.best_estimator_
""")
code("""
piv = sheet_res.pivot(index="max_depth", columns="n_estimators", values="cv_acc")
fig, ax = plt.subplots(figsize=(4.6, 3.4)); im = ax.imshow(piv.values, cmap="viridis", aspect="auto"); ax.grid(False)
ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(piv.shape[0]), piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i,j]:.4f}", ha="center", va="center", color="w", fontsize=8)
ax.set(xlabel="n_estimators", ylabel="max_depth", title="GridSearchCV (sheet grid): CV accuracy"); fig.colorbar(im); fig.tight_layout()
fig.savefig(FIG/"01_gridsearch_rf_sheet_grid.png"); plt.show()
""")
md("""
### H-2  Extended search (5-fold stratified CV, scoring = **F1 of the malignant class**)
The sheet's grid optimises plain *accuracy*. Because a missed cancer is the costly error, the extended searches below optimise the **malignant-class F1** instead, with a larger grid.
""")
code("""
skf = StratifiedKFold(5, shuffle=True, random_state=RS)
f1_mal = make_scorer(f1_score, pos_label=0); rec_mal = make_scorer(recall_score, pos_label=0)
t0 = time.perf_counter()
g_rf = GridSearchCV(RandomForestClassifier(random_state=RS),
                    {"n_estimators": [100, 300], "max_depth": [3, 5, 7, None], "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", "log2"]},
                    scoring=f1_mal, cv=skf, n_jobs=-1).fit(X_train, y_train)
print(f"Random Forest  best: {g_rf.best_params_} | CV F1 = {g_rf.best_score_:.4f} | {len(g_rf.cv_results_['params'])} combos x 5 folds | {time.perf_counter()-t0:.0f}s")
""")
md("### H-3  Gradient Boosting search")
code("""
t0 = time.perf_counter()
g_gb = GridSearchCV(GradientBoostingClassifier(random_state=RS),
                    {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3, 4], "subsample": [0.8, 1.0]},
                    scoring=f1_mal, cv=skf, n_jobs=-1).fit(X_train, y_train)
print(f"Gradient Boosting best: {g_gb.best_params_} | CV F1 = {g_gb.best_score_:.4f} | {len(g_gb.cv_results_['params'])} combos x 5 folds | {time.perf_counter()-t0:.0f}s")
""")
md("### H-4  Optional (advanced): XGBoost  |  and a tuned Logistic Regression for a fair baseline")
code("""
if HAS_XGB:
    # XGBoost treats label 1 as 'positive'; labels stay 0/1 so predictions are directly comparable
    g_xgb = GridSearchCV(XGBClassifier(random_state=RS, eval_metric="logloss", n_jobs=1, verbosity=0),
                         {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3, 4], "subsample": [0.8, 1.0]},
                         scoring=f1_mal, cv=skf, n_jobs=-1).fit(X_train, y_train)
    print(f"XGBoost best: {g_xgb.best_params_} | CV F1 = {g_xgb.best_score_:.4f}")
g_lr = GridSearchCV(lr_pipe(), {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}, scoring=f1_mal, cv=skf, n_jobs=-1).fit(X_train, y_train)
print(f"Logistic Regression best: {g_lr.best_params_} | CV F1 = {g_lr.best_score_:.4f}")
""")
code("""
def top_results(g, name, k=5):
    r = pd.DataFrame(g.cv_results_); cols = [c for c in r.columns if c.startswith("param_")]
    t = r.assign(cv_F1=r.mean_test_score, cv_std=r.std_test_score).sort_values("cv_F1", ascending=False)[cols + ["cv_F1", "cv_std"]].head(k).round(4)
    t.columns = [c.replace("param_", "") for c in t.columns]; t.insert(0, "search", name); return t
parts = [top_results(g_rf, "Random Forest"), top_results(g_gb, "Gradient Boosting")] + ([top_results(g_xgb, "XGBoost")] if HAS_XGB else [])
gs_out = pd.concat(parts, ignore_index=True)
gs_out.to_csv("gridsearch_results.csv", index=False)
print("GridSearchCV output (top 5 combinations of each search) -> saved to gridsearch_results.csv")
display(gs_out)
""")

md("""
## Part I – Model comparison
### I-1  Test-set metrics + cross-validated F1 (all models, same split)
Metrics: **Accuracy, Precision, Recall, F1** (required) plus ROC-AUC and the confusion-matrix counts (FN = missed cancers, FP = false alarms).
""")
code("""
models = {"Logistic Regression (baseline)": lr_base,
          "Random Forest (default)": rf,
          "Gradient Boosting (default)": gb,
          "Random Forest (sheet grid)": rf_sheet,
          "Random Forest (tuned)": g_rf.best_estimator_,
          "Gradient Boosting (tuned)": g_gb.best_estimator_}
if HAS_XGB: models["XGBoost (tuned)"] = g_xgb.best_estimator_
models["Logistic Regression (tuned)"] = g_lr.best_estimator_
rows = []
for n, m in models.items():
    ev = evaluate(m, X_test, y_test, X_train, y_train)
    rows.append({"Model": n, "Accuracy": ev["Accuracy"], "Precision": ev["Precision"], "Recall": ev["Recall"], "F1": ev["F1"], "ROC-AUC": ev["ROC-AUC"],
                 "FN (missed cancers)": ev["FN"], "FP (false alarms)": ev["FP"], "Train Acc": ev["Train Accuracy"]})
comparison = pd.DataFrame(rows)
display(comparison.round(4).style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], color="#c8f7c5")
        .highlight_min(subset=["FN (missed cancers)", "FP (false alarms)"], color="#c8f7c5"))
""")
md("""
### I-2  Optional: cross-validation comparison (5-fold × 3 repeats = 15 scores per model, training set only)
One test split of 114 samples is noisy (one patient ≈ 2 points of recall). Repeated cross-validation gives a more trustworthy ranking **and** shows *stability* (std).
""")
code("""
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RS)
scoring = {"F1": f1_mal, "Recall": rec_mal, "Accuracy": "accuracy", "ROC-AUC": "roc_auc"}
cv_scores, cv_rows = {}, []
for n, m in models.items():
    s = cross_validate(clone(m), X_train, y_train, cv=rcv, scoring=scoring, n_jobs=-1)
    cv_scores[n] = s["test_F1"]
    cv_rows.append({"Model": n, "CV F1 mean": s["test_F1"].mean(), "CV F1 std": s["test_F1"].std(), "CV Recall": s["test_Recall"].mean(),
                    "CV Accuracy": s["test_Accuracy"].mean(), "CV ROC-AUC": s["test_ROC-AUC"].mean(), "Fit time (s)": s["fit_time"].mean()})
cvtab = pd.DataFrame(cv_rows)
full = comparison.merge(cvtab, on="Model"); full.round(4).to_csv("model_comparison_table.csv", index=False)
display(cvtab.round(4).style.highlight_max(subset=["CV F1 mean", "CV Recall", "CV Accuracy", "CV ROC-AUC"], color="#c8f7c5").highlight_min(subset=["CV F1 std"], color="#c8f7c5"))
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.boxplot(list(cv_scores.values()), showmeans=True, vert=False); ax.set_yticklabels([n.replace(" (", "\\n(") for n in cv_scores], fontsize=7); ax.invert_yaxis()
ax.set(xlabel="Malignant-class F1 per fold (15 folds)", title="Cross-validation comparison: higher = better, narrower = more stable")
fig.tight_layout(); fig.savefig(FIG/"02_cv_comparison.png"); plt.show()
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for n, m in models.items():
    p = m.predict_proba(X_test)[:, 1]; f_, t_, _ = roc_curve(y_test, p)
    for ax in axes: ax.plot(f_, t_, lw=1.5, label=f"{n} ({roc_auc_score(y_test, p):.3f})")
axes[0].plot([0, 1], [0, 1], "--", c="gray"); axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC curves (test set, AUC in brackets)"); axes[0].legend(fontsize=6.5, loc="lower right")
axes[1].set(xlim=(0, .15), ylim=(.85, 1.005), xlabel="False Positive Rate", ylabel="True Positive Rate", title="Zoom: top-left corner")
fig.tight_layout(); fig.savefig(FIG/"03_roc_all_models.png"); plt.show()
""")

md("""
## Part J – Final model selection (performance, stability, interpretability) and final evaluation metrics
**Rule fixed before looking at the test set** (one-standard-error rule, a standard professional practice):
1. **Performance** – find the model with the highest cross-validated malignant-class F1.
2. **Stability** – keep every model whose CV F1 is within one standard deviation of that best score (statistically indistinguishable from the best).
3. **Interpretability** – among those, choose the *simplest / most interpretable* one (Logistic Regression < Random Forest < Gradient Boosting / XGBoost).
The test set is then used only to confirm the choice.
""")
code("""
interp_rank = lambda n: 1 if n.startswith("Logistic") else 2 if n.startswith("Random") else 3
best_row = cvtab.sort_values("CV F1 mean", ascending=False).iloc[0]
threshold = best_row["CV F1 mean"] - best_row["CV F1 std"]
cands = cvtab[cvtab["CV F1 mean"] >= threshold].copy(); cands["interp"] = cands.Model.map(interp_rank)
final_name = cands.sort_values(["interp", "CV F1 mean"], ascending=[True, False]).iloc[0]["Model"]
print(f"Best CV F1: {best_row['Model']} = {best_row['CV F1 mean']:.4f} (std {best_row['CV F1 std']:.4f}) -> within-one-std threshold = {threshold:.4f}")
print("Candidates within threshold:", list(cands.Model))
print("FINAL MODEL:", final_name)
final_est = models[final_name]
fe = evaluate(final_est, X_test, y_test, X_train, y_train)
print("\\nFinal evaluation on the untouched test set:")
print(classification_report(y_test, final_est.predict(X_test), target_names=["Malignant (0)", "Benign (1)"], digits=4))
print("Confusion matrix [rows = actual Malignant, Benign; columns = predicted Malignant, Benign]:\\n", confusion_matrix(y_test, final_est.predict(X_test)))
print(f"Accuracy {fe['Accuracy']:.4f} | Precision {fe['Precision']:.4f} | Recall {fe['Recall']:.4f} | F1 {fe['F1']:.4f} | ROC-AUC {fe['ROC-AUC']:.4f} | missed cancers (FN) = {fe['FN']} | false alarms (FP) = {fe['FP']}")
""")
code("""
cv_f = cvtab.set_index("Model"); cmp_ = comparison.set_index("Model")
ens = [n for n in models if n.startswith(("Random", "Gradient", "XGB"))]
best_ens = max(ens, key=lambda n: cv_f.loc[n, "CV F1 mean"])
print(f"1. Performance: {final_name} has CV F1 {cv_f.loc[final_name,'CV F1 mean']:.4f} +/- {cv_f.loc[final_name,'CV F1 std']:.4f}; the best model overall ({best_row['Model']}) has {best_row['CV F1 mean']:.4f}.")
print(f"2. Ensembles vs baseline: best ensemble = {best_ens} (CV F1 {cv_f.loc[best_ens,'CV F1 mean']:.4f}, test accuracy {cmp_.loc[best_ens,'Accuracy']:.4f}); baseline LR has CV F1 {cv_f.loc['Logistic Regression (baseline)','CV F1 mean']:.4f}, test accuracy {cmp_.loc['Logistic Regression (baseline)','Accuracy']:.4f}.")
dt = cv_f.loc['Logistic Regression (baseline)','CV F1 mean'] - cv_f.loc[best_ens,'CV F1 mean']
print("   -> " + ("ensembles do NOT clearly beat the scaled linear baseline on this small, almost linearly separable dataset; more complex does not automatically mean better." if dt >= -0.005 else "the ensembles improve on the baseline."))
print(f"3. Stability: CV F1 std = {cv_f.loc[final_name,'CV F1 std']:.4f} for the final model; ensemble stds range {cv_f.loc[ens,'CV F1 std'].min():.4f}-{cv_f.loc[ens,'CV F1 std'].max():.4f}.")
print("4. Interpretability: Logistic Regression exposes one weight per feature; forests/boosting need feature importances; boosting has the most hyper-parameters and is the hardest to explain.")
print(f"5. Overfitting: default Random Forest train acc {cmp_.loc['Random Forest (default)','Train Acc']:.4f} vs test acc {cmp_.loc['Random Forest (default)','Accuracy']:.4f}; tuning constrains depth / leaf size.")
print(f"Caveat: {len(y_test)} test samples -> one patient = about {100/(y_test==0).sum():.1f} points of recall; rankings rely on repeated cross-validation, not on a single split.")
""")

md("""
## Part K – Optional: real-world ML pipeline (Pipeline API)
A deployable model must contain **all preprocessing** with the classifier, so raw data goes in and a prediction comes out. We wrap the final classifier with the scaler in a single `Pipeline`,
fit it on the training data, save it with `joblib`, reload it and predict on a raw sample.
""")
code("""
final_clf = clone(final_est.steps[-1][1]) if isinstance(final_est, Pipeline) else clone(final_est)
pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", final_clf)]).fit(X_train, y_train)
pe = evaluate(pipeline, X_test, y_test)
print("Pipeline steps:", [s[0] for s in pipeline.steps], "| test accuracy = %.4f | recall(malignant) = %.4f" % (pe["Accuracy"], pe["Recall"]))
joblib.dump(pipeline, "models/final_pipeline.joblib")
loaded = joblib.load("models/final_pipeline.joblib")
assert (loaded.predict(X_test) == pipeline.predict(X_test)).all()
sample = X_test.iloc[[0]]                                   # one raw, unscaled patient record
prob = loaded.predict_proba(sample)[0]
print(f"Sample prediction -> {'Malignant' if loaded.predict(sample)[0] == 0 else 'Benign'} (P(malignant) = {prob[0]:.3f}) | true label: {'Malignant' if y_test.iloc[0] == 0 else 'Benign'}")
""")

md("""
## Part L – Optional: feature-importance visualisation (model interpretation)
Two views: **impurity-based importance** of the tuned Random Forest and Gradient Boosting, and **permutation importance** on the test set (how much the score drops when one feature is shuffled – model-agnostic and less biased).
""")
code("""
rf_t, gb_t = models["Random Forest (tuned)"], models["Gradient Boosting (tuned)"]
imp_rf = pd.Series(rf_t.feature_importances_, index=X.columns).sort_values(ascending=False)
imp_gb = pd.Series(gb_t.feature_importances_, index=X.columns).sort_values(ascending=False)
perm = permutation_importance(pipeline, X_test, y_test, scoring=f1_mal, n_repeats=20, random_state=RS, n_jobs=1)
imp_pm = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
for ax, s, t in zip(axes, [imp_rf, imp_gb, imp_pm], ["Random Forest (tuned)\\nimpurity importance", "Gradient Boosting (tuned)\\nimpurity importance", f"{final_name}\\npermutation importance (test F1 drop)"]):
    top = s.head(10)[::-1]; ax.barh(top.index, top.values, color="#4c78a8"); ax.set_title(t, fontsize=9); ax.tick_params(axis="y", labelsize=7)
fig.tight_layout(); fig.savefig(FIG/"04_feature_importance.png"); plt.show()
print("Top-5 features (Random Forest):", list(imp_rf.head(5).index))
print("Top-5 features (Gradient Boosting):", list(imp_gb.head(5).index))
print("Top-5 features (permutation, final pipeline):", list(imp_pm.head(5).index))
""")
code("""
sel = ["Logistic Regression (baseline)", "Random Forest (tuned)", "Gradient Boosting (tuned)", final_name]
sel = list(dict.fromkeys(sel))
fig, axes = plt.subplots(1, len(sel), figsize=(3.1 * len(sel), 3.3))
for ax, n in zip(np.atleast_1d(axes), sel):
    ConfusionMatrixDisplay(confusion_matrix(y_test, models[n].predict(X_test)), display_labels=["Malig.", "Benign"]).plot(ax=ax, cmap="Blues", colorbar=False); ax.grid(False); ax.set_title(n.replace(" (", "\\n("), fontsize=8)
fig.tight_layout(); fig.savefig(FIG/"05_confusion_matrices.png"); plt.show()
""")

md("### Save results")
code("""
def clean(d): return {k: (None if v is None else (v if isinstance(v, str) else float(v) if isinstance(v, (float, np.floating)) else int(v))) for k, v in d.items()}
results = {"n_train": int(len(X_train)), "n_test": int(len(X_test)), "n_malignant": int((y == 0).sum()), "n_benign": int((y == 1).sum()), "has_xgboost": bool(HAS_XGB),
           "sheet_grid_best": clean(grid.best_params_), "sheet_grid_best_cv_acc": float(grid.best_score_), "sheet_grid_table": sheet_res.sort_values("rank").to_dict("records"),
           "rf_best": clean(g_rf.best_params_), "gb_best": clean(g_gb.best_params_), "xgb_best": clean(g_xgb.best_params_) if HAS_XGB else None,
           "lr_best": {k.split("__")[-1]: float(v) for k, v in g_lr.best_params_.items()},
           "gridsearch_top": gs_out.to_dict("records"), "comparison": full.to_dict("records"),
           "final_model": final_name, "best_cv_model": best_row["Model"], "best_cv_f1": float(best_row["CV F1 mean"]), "best_cv_std": float(best_row["CV F1 std"]),
           "within_std_candidates": list(cands.Model), "final_test": {k: float(v) for k, v in fe.items()},
           "top_features": {"rf": list(imp_rf.head(5).index), "gb": list(imp_gb.head(5).index), "perm": list(imp_pm.head(5).index)},
           "pipeline_steps": [s[0] for s in pipeline.steps]}
json.dump(results, open("results.json", "w"), indent=2, default=float)
print("Saved: model_comparison_table.csv, gridsearch_results.csv, results.json, models/final_pipeline.joblib, figures/*.png")
print("Next: python generate_report_task5.py -> AI_ML_Task5_Report.pdf")
""")
md("""
## Summary checklist
- [x] Baseline Logistic Regression, Random Forest, Gradient Boosting (+ optional XGBoost) trained and evaluated
- [x] GridSearchCV: the sheet's grid and larger extended searches; best hyper-parameters reported
- [x] Accuracy, precision, recall, F1 (+ ROC-AUC, confusion counts) for every model
- [x] Repeated cross-validation comparison (stability)
- [x] Final model chosen by a rule fixed in advance (performance, stability, interpretability)
- [x] Pipeline API with saved model; feature-importance visualisation
""")
nb.cells = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "AI_ML_Task5_Ensemble_Optimization.ipynb"); print("cells", len(C))
