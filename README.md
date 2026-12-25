# AI & ML Task 5 – Ensemble Learning, Model Optimization & Real-World ML Pipeline

Binary classification on the **Breast Cancer Wisconsin** dataset (built into scikit-learn, no download). Malignant is the positive class.

## Deliverables (task sheet -> file)
| Task sheet | File / location |
|---|---|
| Jupyter notebook | `AI_ML_Task5_Ensemble_Optimization.ipynb` (already executed, outputs saved) |
| Model comparison results | notebook Part I, `model_comparison_table.csv`, `figures/02_cv_comparison.png`, `figures/03_roc_all_models.png` |
| GridSearchCV output | notebook Part H, `gridsearch_results.csv`, `figures/01_gridsearch_rf_sheet_grid.png` |
| Final evaluation metrics | notebook Part J, `results.json` |
| 2–3 page report (model comparison, optimization explanation, final decision) | `AI_ML_Task5_Report.pdf` (2 pages) |
| Optional: XGBoost | notebook Part H-4 |
| Optional: Pipeline API | notebook Part K, `models/final_pipeline.joblib` |
| Optional: feature-importance visualisation | notebook Part L, `figures/04_feature_importance.png` |
| Optional: cross-validation comparison | notebook Part I-2 (5-fold x 3 repeats) |

## Other files
`generate_report_task5.py` (rebuilds the PDF), `_build_notebook.py` (script that generated the notebook), `requirements.txt`, `figures/` (5 plots).

## Re-run everything
```bash
pip install -r requirements.txt
jupyter notebook AI_ML_Task5_Ensemble_Optimization.ipynb   # Kernel -> Restart & Run All (about 2-3 minutes)
python generate_report_task5.py                             # rebuilds AI_ML_Task5_Report.pdf
```
If `xgboost` cannot be installed, the notebook skips the XGBoost part automatically.

## Method notes
* Stratified 80/20 split, `random_state=42`; the scaler is fitted on training data only (Pipeline, no leakage).
* The task sheet's grid (Random Forest, `n_estimators` x `max_depth`, `cv=3`) is run exactly as given, then extended searches for Random Forest, Gradient Boosting and XGBoost score the F1 of the malignant class.
* Final model: one-standard-error rule on repeated cross-validation (performance, then stability, then interpretability), fixed before looking at the test set.
* Honest result: on this small, almost linearly separable dataset the ensembles do **not** beat tuned Logistic Regression; the report explains why.

Author: Manish Kumar Yadav
