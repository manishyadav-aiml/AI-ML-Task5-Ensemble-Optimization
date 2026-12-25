"""Builds AI_ML_Task5_Report.pdf (2-3 pages) from results.json + figures/ created by the notebook."""
import json
from pathlib import Path
from PIL import Image as PI
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, KeepTogether, Table, TableStyle, Image

R = json.load(open("results.json")); FIG = Path("figures")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceAfter=2, textColor=colors.HexColor("#1f3a5f"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#1f3a5f"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.8, leading=11.6)
S = ParagraphStyle("S", parent=B, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#555555"))
f = lambda v: f"{v + 0.0:.4f}"; p3 = lambda v: f"{v + 0.0:.3f}"

comp = {r["Model"]: r for r in R["comparison"]}
win = R["final_model"]; w = comp[win]; ft = R["final_test"]
lr0 = comp["Logistic Regression (baseline)"]
ens = [n for n in comp if n.startswith(("Random", "Gradient", "XGB"))]
best_ens = max(ens, key=lambda n: comp[n]["CV F1 mean"]); be = comp[best_ens]
rfd, rft = comp["Random Forest (default)"], comp["Random Forest (tuned)"]
gbd, gbt = comp["Gradient Boosting (default)"], comp["Gradient Boosting (tuned)"]
n_all = R["n_malignant"] + R["n_benign"]

def table(data, widths, hl=()):
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
          ("FONTSIZE", (0, 0), (-1, -1), 7.2), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#bbbbbb")),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fa")]),
          ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.1), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1)]
    for r in hl: st += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#d9f2d9")), ("FONTNAME", (0, r), (-1, r), "Helvetica-Bold")]
    t.setStyle(TableStyle(st)); return t

def img(name, width):
    iw, ih = PI.open(FIG / name).size; return Image(str(FIG / name), width=width, height=width * ih / iw)

def row(*items):
    t = Table([[img(n, wd) for n, wd in items]], colWidths=[wd + .15 * cm for _, wd in items])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)])); return t

E = [Paragraph("Ensemble Learning, Model Optimization &amp; Real-World ML Pipeline", H1),
     Paragraph("AI &amp; ML Task 5 &nbsp;|&nbsp; Breast Cancer Wisconsin: malignant vs benign &nbsp;|&nbsp; Manish Kumar Yadav", S)]

E += [Paragraph("1. Setup and models", H2),
      Paragraph(f"Task 4 used single models; Task 5 asks whether <b>ensembles</b> and <b>hyper-parameter tuning</b> build a better classifier. "
                f"Data: {n_all} samples ({R['n_malignant']} malignant, {R['n_benign']} benign), stratified 80/20 split (random_state=42): {R['n_train']} training and {R['n_test']} test samples. "
                f"Precision, recall and F1 are reported for the <b>malignant</b> class because a missed cancer is the costliest error. "
                f"<b>Logistic Regression</b> (scaled features) is the baseline. <b>Random Forest</b> is <i>bagging</i>: many trees on bootstrap samples and random feature subsets, "
                f"whose votes are averaged, which cuts variance and overfitting. <b>Gradient Boosting</b> (and XGBoost) is <i>boosting</i>: shallow trees built one after another, "
                f"each correcting the errors of the previous ones, which cuts bias. Tree ensembles need no scaling; scaling is done inside a Pipeline so cross-validation has no leakage.", B)]

sg = [["n_estimators", "max_depth", "Train acc", "CV acc (cv=3)", "CV std", "Rank"]]
for r in R["sheet_grid_table"]: sg.append([int(r["n_estimators"]), int(r["max_depth"]), f(r["train_acc"]), f(r["cv_acc"]), f(r["cv_std"]), int(r["rank"])])
sb, rb, gbp, xb = R["sheet_grid_best"], R["rf_best"], R["gb_best"], R["xgb_best"]
E += [Paragraph("2. Optimization explanation (GridSearchCV)", H2),
      Paragraph(f"<b>GridSearchCV</b> tries every parameter combination, scores each with cross-validation on the training set only, and refits the best one, so the test set never influences tuning. "
                f"<b>(a) Task-sheet grid</b> (Random Forest, n_estimators [50, 100] x max_depth [3, 5, 7], cv=3, scored by accuracy): best = <b>max_depth {sb['max_depth']}, n_estimators {sb['n_estimators']}</b> "
                f"(CV accuracy {f(R['sheet_grid_best_cv_acc'])}). Deeper trees fit the training data better (train accuracy column) but the cross-validated score shows where extra depth stops paying off.", B), Spacer(1, 3),
      table(sg, [2.6 * cm, 2.4 * cm, 2.6 * cm, 3.0 * cm, 2.2 * cm, 1.6 * cm]), Spacer(1, 3),
      Paragraph(f"<b>(b) Extended searches</b> (5-fold stratified CV, scoring = <b>F1 of the malignant class</b> instead of plain accuracy, because recall of the rare, dangerous class matters): "
                f"Random Forest best = n_estimators {rb['n_estimators']}, max_depth {rb['max_depth']}, min_samples_leaf {rb['min_samples_leaf']}, max_features {rb['max_features']}; "
                f"Gradient Boosting best = n_estimators {gbp['n_estimators']}, learning_rate {gbp['learning_rate']:g}, max_depth {gbp['max_depth']}, subsample {gbp['subsample']:g}"
                + (f"; XGBoost best = n_estimators {xb['n_estimators']}, learning_rate {xb['learning_rate']:g}, max_depth {xb['max_depth']}, subsample {xb['subsample']:g}" if xb else "")
                + f"; Logistic Regression best C = {R['lr_best']['C']:g}. "
                f"<b>What tuning did:</b> Random Forest repeated-CV F1 moved {f(rfd['CV F1 mean'])} -> {f(rft['CV F1 mean'])} and Gradient Boosting {f(gbd['CV F1 mean'])} -> {f(gbt['CV F1 mean'])}. "
                f"Gains of this size are within the fold-to-fold noise (std about 0.02), so tuning mainly <i>controls</i> overfitting (depth, leaf size, learning rate, subsampling) rather than adding accuracy on this small dataset.", B)]

cr = [["Model", "Acc.", "Prec.", "Recall", "F1", "AUC", "FN", "FP", "Train Acc", "CV F1 (mean±std)"]]
for n, r in comp.items(): cr.append([n, f(r["Accuracy"]), f(r["Precision"]), f(r["Recall"]), f(r["F1"]), f(r["ROC-AUC"]), int(r["FN (missed cancers)"]), int(r["FP (false alarms)"]), f(r["Train Acc"]), f"{r['CV F1 mean']:.3f} ± {r['CV F1 std']:.3f}"])
E += [KeepTogether([Paragraph("3. Model comparison", H2), table(cr, [4.3 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, .8 * cm, .8 * cm, 1.6 * cm, 2.7 * cm], [list(comp).index(win) + 1]),
      Paragraph("Test-set metrics (malignant = positive class); FN = missed cancers, FP = false alarms; CV = 5-fold x 3 repeats on the training set. Green = selected model.", S)]), Spacer(1, 3),
      row(("02_cv_comparison.png", 8.6 * cm), ("03_roc_all_models.png", 9.0 * cm)),
      Paragraph(f"<b>Findings:</b> the best ensemble by cross-validation is {best_ens} (CV F1 {f(be['CV F1 mean'])}, test accuracy {f(be['Accuracy'])}), while the scaled Logistic Regression baseline reaches CV F1 {f(lr0['CV F1 mean'])} and test accuracy {f(lr0['Accuracy'])}. "
                f"The default forest and boosting models fit the training data almost perfectly (train accuracy {f(rfd['Train Acc'])} / {f(gbd['Train Acc'])}) but score lower on the test set ({f(rfd['Accuracy'])} / {f(gbd['Accuracy'])}), "
                f"a sign of overfitting. " + ("<b>Ensembles did not beat the linear model here</b>: this dataset is small and almost linearly separable, so extra model flexibility has little to gain. "
                if be["CV F1 mean"] < lr0["CV F1 mean"] + 0.005 else "Ensembles improved on the baseline. ")
                + f"Ensemble ROC-AUC values ({f(be['ROC-AUC'])} for {best_ens}) are nevertheless high, so all models rank patients well; the differences lie in the decision threshold, i.e. 1 to 2 patients on the test set.", B)]

tf = R["top_features"]
E += [Paragraph("4. Feature importance (model interpretation)", H2), img("04_feature_importance.png", 16.5 * cm),
      Paragraph(f"The forests rank <b>{', '.join(tf['rf'][:3])}</b> highest; Gradient Boosting highlights <b>{', '.join(tf['gb'][:3])}</b>. Permutation importance on the final pipeline (shuffle one feature and measure the F1 drop) points to "
                f"<b>{', '.join(tf['perm'][:3])}</b>. The three methods do not agree on the exact order, which is expected because many of the 30 features are strongly correlated (e.g. radius, perimeter, area); what repeats is the importance of the 'worst' (largest-value) nucleus measurements and of the concave-points features.", B)]

E += [Paragraph("5. Final decision", H2),
      Paragraph(f"<b>Selection rule (fixed before touching the test set):</b> (1) <b>performance</b>: find the best cross-validated malignant F1 ({R['best_cv_model']}, {f(R['best_cv_f1'])} ± {f(R['best_cv_std'])}); "
                f"(2) <b>stability</b>: keep all models within one standard deviation of it ({', '.join(R['within_std_candidates'])}); (3) <b>interpretability</b>: among those, choose the simplest. "
                f"<b>Selected model: {win}.</b> Final test metrics: accuracy {f(ft['Accuracy'])}, precision {f(ft['Precision'])}, recall {f(ft['Recall'])}, F1 {f(ft['F1'])}, ROC-AUC {f(ft['ROC-AUC'])}, "
                f"with {int(ft['FN'])} missed cancers and {int(ft['FP'])} false alarm out of {R['n_test']} test patients.", B),
      Paragraph(f"<b>Why:</b> it has the highest CV F1 and a small spread, it is the most interpretable (one weight per feature) and the cheapest to train and serve, and the ensembles brought no reliable gain on this data. "
                f"<b>Pipeline:</b> the final classifier is saved together with its scaler as one scikit-learn Pipeline ({' -> '.join(R['pipeline_steps'])}); raw patient measurements go in, a prediction comes out. "
                f"<b>Caveats:</b> with {R['n_test']} test samples one patient is about 2.4 points of recall, so rankings rely on repeated cross-validation. On larger, noisier or strongly non-linear data (fraud, churn) Random Forest or Gradient Boosting/XGBoost would likely win, "
                f"and the same notebook can be re-run on such a dataset. <b>Conclusion:</b> ensembles are powerful, but the right choice is the model that is best <i>and</i> simplest after proper cross-validation, not the most complex one.", B)]

doc = SimpleDocTemplate("AI_ML_Task5_Report.pdf", pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.2 * cm, bottomMargin=1.1 * cm,
                        title="Ensemble Learning, Model Optimization & Real-World ML Pipeline", author="Manish Kumar Yadav")
doc.build(E)
try:
    from pypdf import PdfReader
    print("PDF pages:", len(PdfReader("AI_ML_Task5_Report.pdf").pages), "(task asks for 2-3)")
except ImportError:
    print("Saved AI_ML_Task5_Report.pdf")
