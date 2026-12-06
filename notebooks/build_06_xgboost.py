"""Builds notebooks/06_xgboost.ipynb (run it, then execute with: jupyter nbconvert --to notebook --execute --inplace 06_xgboost.ipynb).
The conclusions cell is a placeholder here; the committed notebook has it filled in from the executed results."""
import nbformat as nbf, sys
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# Spotify Hit Prediction: XGBoost

Training, validating and evaluating an **XGBoost** model for predicting whether a song reaches the top chart
(`target = 1`). The notebook follows the same structure as `03_random_forest.ipynb` and `05_gradient_boosting.ipynb`
(same features, same split, same metrics and plots), so the three models can be compared directly. It adds a section on
**precision and the decision threshold**, and ends with predictions for `data/test.xlsx`.

| Step | Data | Purpose |
|---|---|---|
| Train | 80% of `train.xlsx` (8,000 songs) | Fit the model; tune hyperparameters with 5-fold CV inside it |
| Validate | 20% of `train.xlsx` (2,000 songs, stratified) | Track training progress and evaluate the tuned model |
| Cross-validate | all 10,000 songs, 5 folds | Compare XGBoost with the Random Forest and sklearn Gradient Boosting |
| Test | `test.xlsx` (5,000 songs, no labels) | Refit on all 10,000 songs and predict |

**Metrics:** ROC AUC (main), accuracy, RMSE (square root of the Brier score), log loss, F1, precision and recall.

Needs the `xgboost` package (`pip install xgboost`, listed in `requirements.txt`).
""")
md("## 0. Setup")
code("""
import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from itertools import product
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score, accuracy_score, log_loss, f1_score, precision_score, recall_score,
                             roc_curve, precision_recall_curve, average_precision_score, confusion_matrix)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
SEED = 42
np.random.seed(SEED)
print("xgboost", xgb.__version__)

C_TRAIN, C_VAL = "#4C72B0", "#DD8452"
MODEL_COLORS = {"Logistic Regression": "#8172B3", "Random Forest": "#55A868",
                "Gradient Boosting": "#1DB954", "XGBoost": "#E1812C", "MLP": "#C44E52"}

train_raw = pd.read_excel("../data/train.xlsx")
test_raw = pd.read_excel("../data/test.xlsx")
print("train:", train_raw.shape, " test:", test_raw.shape)
""")
md("""
## 1. Feature engineering

Identical to `03_random_forest.ipynb` and `05_gradient_boosting.ipynb`:

* **Audio and structure features** as they are, except `duration_ms` (log-transformed) and `time_signature` (4/4 flag).
* **`decade`** is kept; **`id`** is dropped (a decade proxy).
* **Engineered text features** that also work on the masked test titles: `collab`, `title_len`, `bracket`.
* **Artist history**: `artist_rate` (smoothed hit rate of the artist in the training data, always computed
  **out-of-fold** for training rows) and `artist_seen`.
""")
code('AUDIO = ["decade", "danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",\n         "instrumentalness", "liveness", "valence", "tempo", "chorus_hit", "sections"]\nCOLLAB_RE = r"feat\\.?|featuring|&| x |,| with "\n\n\ndef base_features(d):\n    X = d[AUDIO].astype(float).copy()\n    X["log_duration"] = np.log(d["duration_ms"])\n    X["ts_4"] = (d["time_signature"] == 4).astype(float)\n    X["collab"] = d["artist"].str.contains(COLLAB_RE, case=False, regex=True).astype(float)\n    X["title_len"] = d["track"].astype(str).str.len().astype(float)\n    X["bracket"] = d["track"].astype(str).str.contains(r"[\\(\\[]| - ", regex=True).astype(float)\n    return X\n\n\ndef artist_encode(fit_df, apply_df, smoothing=10):\n    """Smoothed artist hit rate learned on fit_df and applied to apply_df."""\n    g = fit_df.groupby("artist")["target"].agg(["sum", "count"])\n    prior = fit_df["target"].mean()\n    s = apply_df["artist"].map(g["sum"]).fillna(0)\n    c = apply_df["artist"].map(g["count"]).fillna(0)\n    return ((s + smoothing * prior) / (c + smoothing)).values, (c > 0).astype(float).values\n\n\ndef artist_encode_oof(df, n_splits=5, seed=SEED):\n    """Out-of-fold artist encoding for rows that are also used for training."""\n    rate, seen = np.zeros(len(df)), np.zeros(len(df))\n    for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(df, df["target"]):\n        rate[b], seen[b] = artist_encode(df.iloc[a], df.iloc[b])\n    return rate, seen\n\n\ndef build_sets(fit_df, other_dfs):\n    """Features for the training rows (OOF artist encoding) and for any number of evaluation sets."""\n    X_fit = base_features(fit_df)\n    X_fit["artist_rate"], X_fit["artist_seen"] = artist_encode_oof(fit_df)\n    outs = []\n    for d in other_dfs:\n        X = base_features(d)\n        X["artist_rate"], X["artist_seen"] = artist_encode(fit_df, d)\n        outs.append(X)\n    return X_fit, outs')
md("""
### 1.1 Train / validation split

The same stratified 80/20 split (seed 42) as the other notebooks, so the 2,000 validation songs are exactly the same.
""")
code('tr_df, va_df = train_test_split(train_raw, test_size=0.2, stratify=train_raw["target"], random_state=SEED)\ntr_df, va_df = tr_df.reset_index(drop=True), va_df.reset_index(drop=True)\nX_tr, (X_va, X_te) = build_sets(tr_df, [va_df, test_raw])\ny_tr, y_va = tr_df["target"].values, va_df["target"].values\nFEATURES = list(X_tr.columns)\n\nprint(f"train: {X_tr.shape}, hit rate {y_tr.mean():.3f}")\nprint(f"valid: {X_va.shape}, hit rate {y_va.mean():.3f}")\nprint(f"test : {X_te.shape}")\nprint(f"validation songs whose artist is in the training split: {X_va.artist_seen.mean():.1%}")\nprint(f"test songs whose artist is in the training split:       {X_te.artist_seen.mean():.1%}")\nX_tr.head()')
md("""
### 1.2 Evaluation helpers

The same `metrics()`, `report()`, `evaluation_dashboard()`, `plot_progress()` and `plot_importance()` helpers as in the
other notebooks.
""")
code('RESULTS = {}      # name -> dict of validation metrics\nVAL_PROBS = {}    # name -> validation probabilities\n\n\ndef metrics(y, p, thr=0.5):\n    p = np.clip(p, 1e-6, 1 - 1e-6)\n    yhat = (p >= thr).astype(int)\n    return {"AUC": roc_auc_score(y, p), "Accuracy": accuracy_score(y, yhat),\n            "RMSE": np.sqrt(np.mean((p - y) ** 2)), "LogLoss": log_loss(y, p),\n            "F1": f1_score(y, yhat), "Precision": precision_score(y, yhat), "Recall": recall_score(y, yhat)}\n\n\ndef report(name, model, p_tr, p_va, fit_seconds=None):\n    m_tr, m_va = metrics(y_tr, p_tr), metrics(y_va, p_va)\n    RESULTS[name] = {**m_va, "Train AUC": m_tr["AUC"], "Fit time (s)": fit_seconds}\n    VAL_PROBS[name] = p_va\n    df = pd.DataFrame({"train": m_tr, "validation": m_va}).T\n    display(df.round(4))\n    gap = m_tr["AUC"] - m_va["AUC"]\n    print(f"Train-validation AUC gap: {gap:+.3f} -> " + ("possible overfitting" if gap > 0.05 else "healthy"))\n\n\ndef evaluation_dashboard(name, p, y=None):\n    y = y_va if y is None else y\n    c = MODEL_COLORS.get(name, "C0")\n    fig, ax = plt.subplots(1, 5, figsize=(22, 4.2))\n    fig.suptitle(f"{name}: validation diagnostics", fontsize=14, fontweight="bold", y=1.03)\n\n    fpr, tpr, _ = roc_curve(y, p)\n    ax[0].plot(fpr, tpr, color=c, lw=2, label=f"AUC = {roc_auc_score(y, p):.3f}")\n    ax[0].plot([0, 1], [0, 1], ls="--", color="grey"); ax[0].legend(loc="lower right")\n    ax[0].set(title="ROC curve", xlabel="false positive rate", ylabel="true positive rate")\n\n    pr, rc, _ = precision_recall_curve(y, p)\n    ax[1].plot(rc, pr, color=c, lw=2, label=f"AP = {average_precision_score(y, p):.3f}")\n    ax[1].axhline(y.mean(), ls="--", color="grey", label="baseline"); ax[1].legend(loc="lower left")\n    ax[1].set(title="Precision-recall curve", xlabel="recall", ylabel="precision")\n\n    cm = confusion_matrix(y, (p >= 0.5).astype(int))\n    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax[2],\n                xticklabels=["pred 0", "pred 1"], yticklabels=["true 0", "true 1"])\n    ax[2].set_title(f"Confusion matrix (acc {np.trace(cm) / cm.sum():.3f})")\n\n    frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")\n    ax[3].plot(mean_p, frac, marker="o", color=c); ax[3].plot([0, 1], [0, 1], ls="--", color="grey")\n    ax[3].set(title="Calibration", xlabel="predicted probability", ylabel="observed hit rate")\n\n    ax[4].hist(p[y == 0], bins=30, alpha=0.6, color="#9AA5B1", label="true non-hit", density=True)\n    ax[4].hist(p[y == 1], bins=30, alpha=0.6, color=c, label="true hit", density=True)\n    ax[4].axvline(0.5, ls="--", color="black", lw=1); ax[4].legend()\n    ax[4].set(title="Predicted probabilities", xlabel="P(hit)")\n    plt.tight_layout(); plt.show()\n\n\ndef plot_progress(hist, x_label, title, best_x=None):\n    """hist: DataFrame with column x plus train_/val_ columns for auc, rmse, logloss, acc."""\n    fig, ax = plt.subplots(1, 4, figsize=(22, 4))\n    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.04)\n    for a, (k, lab) in zip(ax, [("auc", "ROC AUC (higher is better)"), ("rmse", "RMSE (lower is better)"),\n                                 ("logloss", "Log loss (lower is better)"), ("acc", "Accuracy (higher is better)")]):\n        a.plot(hist["x"], hist[f"train_{k}"], color=C_TRAIN, lw=2, label="train")\n        a.plot(hist["x"], hist[f"val_{k}"], color=C_VAL, lw=2, label="validation")\n        if best_x is not None:\n            a.axvline(best_x, ls="--", color="black", lw=1, label=f"best = {best_x}")\n        a.set(title=lab, xlabel=x_label); a.legend()\n    plt.tight_layout(); plt.show()\n\n\ndef progress_row(x, p_tr, p_va):\n    m1, m2 = metrics(y_tr, p_tr), metrics(y_va, p_va)\n    return {"x": x, "train_auc": m1["AUC"], "val_auc": m2["AUC"], "train_rmse": m1["RMSE"], "val_rmse": m2["RMSE"],\n            "train_logloss": m1["LogLoss"], "val_logloss": m2["LogLoss"], "train_acc": m1["Accuracy"], "val_acc": m2["Accuracy"]}\n\n\ndef plot_importance(name, model, X, y, top=15):\n    r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)\n    imp = pd.Series(r.importances_mean, index=X.columns).sort_values()\n    err = pd.Series(r.importances_std, index=X.columns)[imp.index]\n    imp, err = imp.tail(top), err.tail(top)\n    fig, ax = plt.subplots(figsize=(8, 0.35 * len(imp) + 1))\n    ax.barh(imp.index, imp.values, xerr=err.values, color=MODEL_COLORS.get(name, "C0"))\n    ax.set(title=f"{name}: permutation importance (drop in validation AUC)", xlabel="AUC drop when shuffled")\n    plt.tight_layout(); plt.show()\n    return imp')

md("""
## 2. XGBoost

**How it works:** like sklearn's gradient boosting, XGBoost adds shallow trees one after another, each fitted to the
errors of the trees before it. It differs in ways that give more control over overfitting:

* **regularised objective**: an L2 (`reg_lambda`) and L1 (`reg_alpha`) penalty on leaf values, and a minimum loss
  reduction per split (`gamma`);
* **row and column subsampling** for every tree (`subsample`, `colsample_bytree`), which de-correlates the trees like a
  Random Forest does;
* **second-order (Newton) updates** and `min_child_weight` (minimum sum of hessians per leaf, roughly a minimum leaf size
  weighted by how uncertain the songs are);
* **built-in early stopping** on a monitoring set.

| Parameter | Meaning |
|---|---|
| `n_estimators` | number of boosting rounds (trees) |
| `learning_rate` | weight of each new tree |
| `max_depth` | depth of each tree |
| `min_child_weight` | minimum hessian sum per leaf; larger is smoother |
| `subsample` / `colsample_bytree` | share of songs / features each tree sees |
| `reg_lambda` / `reg_alpha` / `gamma` | L2 / L1 penalty on leaves, minimum gain to split |

### 2.1 Training progress (one tree at a time)

XGBoost records the metrics on every monitoring set after every round (`evals_result()`). Here it trains 1,500 trees at
learning rate 0.05 with default settings and no early stopping, to see what happens when it runs too long.
`error` (share of wrong labels at 0.5) gives accuracy, and `rmse` is computed on the predicted probabilities.
""")
code("""
EVAL_METRICS = ["auc", "rmse", "error", "logloss"]   # early stopping uses the last one (log loss)


def xgb_history(model):
    ev = model.evals_result()
    tr, va = ev["validation_0"], ev["validation_1"]
    return pd.DataFrame({"x": np.arange(1, len(tr["auc"]) + 1),
                         "train_auc": tr["auc"], "val_auc": va["auc"], "train_rmse": tr["rmse"], "val_rmse": va["rmse"],
                         "train_logloss": tr["logloss"], "val_logloss": va["logloss"],
                         "train_acc": 1 - np.array(tr["error"]), "val_acc": 1 - np.array(va["error"])})


xgb_long = xgb.XGBClassifier(n_estimators=1500, learning_rate=0.05, max_depth=6, tree_method="hist",
                             eval_metric=EVAL_METRICS, random_state=SEED, n_jobs=-1)
xgb_long.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
hist_xgb = xgb_history(xgb_long)
best_it_long = int(hist_xgb.loc[hist_xgb.val_logloss.idxmin(), "x"])
plot_progress(hist_xgb, "boosting rounds (trees)", "XGBoost (defaults, depth 6): training progress at learning rate 0.05",
              best_x=best_it_long)
print(f"validation log loss is lowest after {best_it_long} trees "
      f"(AUC {hist_xgb.set_index('x').loc[best_it_long, 'val_auc']:.4f}, log loss {hist_xgb.val_logloss.min():.4f}); "
      f"after 1500 trees AUC is {hist_xgb.val_auc.iloc[-1]:.4f}, log loss {hist_xgb.val_logloss.iloc[-1]:.4f}")
""")
md("""
**Reading the curves:** as with sklearn's booster, the training curves keep improving while validation log loss and RMSE
reach a minimum and then climb as later trees fit noise. With the default depth of 6 the turn comes early and the
train-validation gap grows quickly, so the tree size, subsampling, regularisation and the number of trees all need tuning.

### 2.2 Hyperparameter tuning with 5-fold CV on the training split

Every setting is scored by **5-fold cross-validation inside the 8,000-song training split** (`xgb.cv`), with the
validation songs kept untouched. Each CV run uses **early stopping on the CV log loss** (stop when it has not improved for
50 rounds), so the number of trees is tuned at the same time. Settings are compared by mean CV log loss, as in notebook 05.

Searching every combination at once would take long, so the search goes in three stages (each keeps the winner of the
one before), all at learning rate 0.05:

1. tree shape: `max_depth` x `min_child_weight`, together with row/column subsampling;
2. regularisation: `reg_lambda` x `reg_alpha` x `gamma`;
3. a **lower learning rate** with early stopping, which needs more trees but usually finds a slightly better optimum.
""")
code("""
inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr))
dtrain = xgb.DMatrix(X_tr, label=y_tr)
BASE = dict(objective="binary:logistic", tree_method="hist", eval_metric=["auc", "logloss"], seed=SEED, nthread=os.cpu_count())


def cv_score(params, lr=0.05, max_rounds=3000, stop=50):
    r = xgb.cv({**BASE, **params, "eta": lr}, dtrain, num_boost_round=max_rounds, folds=inner,
               early_stopping_rounds=stop, verbose_eval=False)
    i = int(r["test-logloss-mean"].idxmin())
    return {"best trees": i + 1, "CV log loss": r["test-logloss-mean"][i], "CV AUC": r["test-auc-mean"][i],
            "CV AUC std": r["test-auc-std"][i], "train AUC": r["train-auc-mean"][i]}, r


# Stage 1: tree shape and subsampling
t0 = time.time()
S1 = {"max_depth": [3, 4, 5, 6], "min_child_weight": [1, 5, 10], "subsample": [0.7, 0.85, 1.0],
      "colsample_bytree": [0.6, 0.8, 1.0]}
rows = []
for vals in product(*S1.values()):
    p = dict(zip(S1, vals))
    rows.append({**p, **cv_score(p)[0]})
stage1 = pd.DataFrame(rows).sort_values("CV log loss").reset_index(drop=True)
print(f"stage 1: {len(stage1)} settings x 5 folds in {time.time() - t0:.0f}s")
display(stage1.head(10).round(4))
best1 = {k: stage1.loc[0, k] for k in S1}
best1 = {k: (int(v) if k in ("max_depth", "min_child_weight") else float(v)) for k, v in best1.items()}
print("best tree shape:", best1)
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(20, 4.2))
piv = stage1.groupby(["max_depth", "min_child_weight"])["CV log loss"].min().unstack()
sns.heatmap(piv, annot=True, fmt=".4f", cmap="Oranges_r", cbar=False, ax=ax[0])
ax[0].set_title("CV log loss: depth x min_child_weight\\n(best over subsampling)")
piv = stage1.groupby(["subsample", "colsample_bytree"])["CV log loss"].min().unstack()
sns.heatmap(piv, annot=True, fmt=".4f", cmap="Oranges_r", cbar=False, ax=ax[1])
ax[1].set_title("CV log loss: subsample x colsample_bytree\\n(best over tree shape)")
d = stage1.groupby("max_depth").agg({"CV AUC": "max", "best trees": "median"})
ax[2].bar(d.index.astype(str), d["CV AUC"], color=MODEL_COLORS["XGBoost"])
for i, (a, t) in enumerate(zip(d["CV AUC"], d["best trees"])):
    ax[2].text(i, a, f"{a:.4f}\\n~{t:.0f} trees", ha="center", va="bottom")
ax[2].set(title="Best CV AUC by max_depth", xlabel="max_depth", ylim=(d["CV AUC"].min() - 0.01, d["CV AUC"].max() + 0.006))
plt.tight_layout(); plt.show()
""")
code("""
# Stage 2: regularisation
t0 = time.time()
S2 = {"reg_lambda": [0.0, 1.0, 5.0, 10.0], "reg_alpha": [0.0, 0.5, 2.0], "gamma": [0.0, 0.5, 1.0]}
rows = []
for vals in product(*S2.values()):
    p = {**best1, **dict(zip(S2, vals))}
    rows.append({**dict(zip(S2, vals)), **cv_score(p)[0]})
stage2 = pd.DataFrame(rows).sort_values("CV log loss").reset_index(drop=True)
print(f"stage 2: {len(stage2)} settings x 5 folds in {time.time() - t0:.0f}s")
display(stage2.head(8).round(4))
best2 = {**best1, **{k: float(stage2.loc[0, k]) for k in S2}}
print("best so far:", best2)
""")
md("""
### 2.3 Lower learning rate + early stopping

With the tree shape and regularisation fixed, the learning rate is lowered. Early stopping on the CV log loss picks the
number of trees for each rate. The curves below are the mean CV log loss and AUC (on held-out folds of the training split)
per round.
""")
code("""
LRS = [0.1, 0.05, 0.02, 0.01]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
lr_rows, lr_curves = [], {}
for lr, col in zip(LRS, ["#E76F51", "#E9C46A", "#2A9D8F", "#264653"]):
    s, r = cv_score(best2, lr=lr, max_rounds=6000, stop=100)
    lr_rows.append({"learning_rate": lr, **s})
    ax[0].plot(r.index + 1, r["test-auc-mean"], color=col, lw=2, label=f"lr = {lr}")
    ax[1].plot(r.index + 1, r["test-logloss-mean"], color=col, lw=2, label=f"lr = {lr}")
lr_tab = pd.DataFrame(lr_rows)
display(lr_tab.round(4))
ax[0].set(title="Mean CV AUC (training split)", xlabel="trees"); ax[0].legend()
ax[1].set(title="Mean CV log loss (training split)", xlabel="trees", ylim=(None, 0.40)); ax[1].legend()
plt.tight_layout(); plt.show()

best_lr = lr_tab.sort_values("CV log loss").iloc[0]
BEST_PARAMS = dict(n_estimators=int(best_lr["best trees"]), learning_rate=float(best_lr["learning_rate"]), **best2)
print("chosen:", BEST_PARAMS)
""")
md("""
### 2.4 Final model and validation results

The tuned model is trained on the 8,000 training songs (number of trees from CV early stopping, no peeking at the
validation set) and scored once on the 2,000 validation songs.
""")
code("""
def make_xgb(params=None, **kw):
    return xgb.XGBClassifier(**(params or BEST_PARAMS), tree_method="hist", eval_metric=EVAL_METRICS,
                             random_state=SEED, n_jobs=-1, **kw)


t0 = time.time()
xgb_final = make_xgb().fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
fit_xgb = time.time() - t0
p_tr_xgb, p_va_xgb = xgb_final.predict_proba(X_tr)[:, 1], xgb_final.predict_proba(X_va)[:, 1]
report("XGBoost", xgb_final, p_tr_xgb, p_va_xgb, fit_xgb)
evaluation_dashboard("XGBoost", p_va_xgb)

hist_final = xgb_history(xgb_final)
plot_progress(hist_final, "boosting rounds (trees)", "Tuned XGBoost: training progress",
              best_x=BEST_PARAMS["n_estimators"])
print(f"lowest validation log loss would have been after {int(hist_final.loc[hist_final.val_logloss.idxmin(), 'x'])} trees; "
      f"the CV-chosen {BEST_PARAMS['n_estimators']} trees were used")
""")
md("""
### 2.5 Feature importance

Permutation importance on the validation set (as for the other models), next to XGBoost's own **gain** importance
(average loss reduction from splits on each feature).
""")
code("""
imp_xgb = plot_importance("XGBoost", xgb_final, X_va, y_va)
gain = pd.Series(xgb_final.get_booster().get_score(importance_type="gain")).reindex(FEATURES).fillna(0)
(gain / gain.sum()).sort_values().plot.barh(figsize=(8, 6), color=MODEL_COLORS["XGBoost"])
plt.title("XGBoost: gain importance (share of total gain)"); plt.tight_layout(); plt.show()
""")

md("""
## 3. Comparison with the Random Forest and sklearn Gradient Boosting

### 3.1 Same validation split

The Random Forest is rebuilt as in `03_random_forest.ipynb` (400 trees, `max_features="sqrt"`, minimum leaf size tuned on
validation) and sklearn's gradient boosting with the hyperparameters tuned in `05_gradient_boosting.ipynb`. All three are
trained on the same 8,000 songs.
""")
code("""
GB_PARAMS = dict(learning_rate=0.05, max_iter=174, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=0.0)  # notebook 05

rows = []
for leaf in [1, 2, 3, 5, 8, 12, 20, 30, 50]:
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1,
                               random_state=SEED).fit(X_tr, y_tr)
    rows.append((leaf, roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])))
best_leaf_rf = max(rows, key=lambda r: r[1])[0]
print("Random Forest min_samples_leaf (as in notebook 03):", best_leaf_rf)


def make_rf():
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=best_leaf_rf, max_features="sqrt", n_jobs=-1,
                                  random_state=SEED)


def make_gb(params=GB_PARAMS):
    return HistGradientBoostingClassifier(**params, early_stopping=False, random_state=SEED)


for name, m in [("Random Forest", make_rf()), ("Gradient Boosting", make_gb())]:
    t0 = time.time(); m.fit(X_tr, y_tr); ft = time.time() - t0
    print(f"--- {name}"); report(name, m, m.predict_proba(X_tr)[:, 1], m.predict_proba(X_va)[:, 1], ft)

ORDER = ["Random Forest", "Gradient Boosting", "XGBoost"]
cmp = pd.DataFrame(RESULTS).T.loc[ORDER].astype(float)
display(cmp[["AUC", "Accuracy", "RMSE", "LogLoss", "F1", "Precision", "Recall", "Train AUC", "Fit time (s)"]].round(4))

fig, ax = plt.subplots(1, 3, figsize=(19, 4.6))
for name in ORDER:
    p = VAL_PROBS[name]
    fpr, tpr, _ = roc_curve(y_va, p)
    ax[0].plot(fpr, tpr, lw=2, color=MODEL_COLORS[name], label=f"{name}: AUC {roc_auc_score(y_va, p):.3f}")
    frac, mp = calibration_curve(y_va, p, n_bins=10, strategy="quantile")
    ax[1].plot(mp, frac, marker="o", color=MODEL_COLORS[name], label=name)
ax[0].plot([0, 1], [0, 1], ls="--", color="grey"); ax[0].legend(loc="lower right")
ax[0].set(title="ROC curves (validation)", xlabel="false positive rate", ylabel="true positive rate")
ax[1].plot([0, 1], [0, 1], ls="--", color="grey"); ax[1].legend()
ax[1].set(title="Calibration (validation)", xlabel="predicted probability", ylabel="observed hit rate")
agree = ((VAL_PROBS["Gradient Boosting"] >= 0.5) == (p_va_xgb >= 0.5)).mean()
ax[2].scatter(VAL_PROBS["Gradient Boosting"], p_va_xgb, s=5, alpha=0.4, color=MODEL_COLORS["XGBoost"])
ax[2].plot([0, 1], [0, 1], ls="--", color="grey")
ax[2].set(title=f"Predicted P(hit) per song (same label {agree:.1%})", xlabel="Gradient Boosting (sklearn)", ylabel="XGBoost")
plt.tight_layout(); plt.show()
""")
md("""
### 3.2 Five-fold cross-validation on all 10,000 songs

All three models are refit on 5 different splits of all 10,000 songs with their tuned hyperparameters; inside every fold
the artist encoding is re-learned on that fold's training rows only. The folds are the same as in notebook 05.
""")
code("""
cv_rows = []
OOF = {n: np.zeros(len(train_raw)) for n in ORDER}
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train_raw, train_raw["target"]))
FOLD_DATA = []
for fold, (a, b) in enumerate(FOLDS, 1):
    f_tr, f_va = train_raw.iloc[a].reset_index(drop=True), train_raw.iloc[b].reset_index(drop=True)
    Xf_tr, (Xf_va,) = build_sets(f_tr, [f_va])
    FOLD_DATA.append((Xf_tr, f_tr["target"].values, Xf_va, f_va["target"].values))
    for name, m in [("Random Forest", make_rf()), ("Gradient Boosting", make_gb()), ("XGBoost", make_xgb())]:
        t0 = time.time()
        p = m.fit(Xf_tr, f_tr["target"]).predict_proba(Xf_va)[:, 1]
        cv_rows.append({"model": name, "fold": fold, **metrics(f_va["target"].values, p), "Fit time (s)": time.time() - t0})
        OOF[name][b] = p
cv = pd.DataFrame(cv_rows)
summary = (cv.groupby("model")[["AUC", "Accuracy", "RMSE", "LogLoss", "F1", "Precision", "Recall", "Fit time (s)"]]
           .agg(["mean", "std"]).loc[ORDER].round(4))
display(summary)

wide = cv.pivot(index="fold", columns="model", values="AUC")
for other in ["Random Forest", "Gradient Boosting"]:
    diff = wide["XGBoost"] - wide[other]
    print(f"AUC difference (XGBoost - {other}) per fold: {np.round(diff.values, 4)}; "
          f"mean {diff.mean():+.4f}, XGBoost better in {(diff > 0).sum()} of 5 folds")

fig, ax = plt.subplots(1, 4, figsize=(22, 4.3))
for a, k in zip(ax, ["AUC", "Accuracy", "RMSE", "LogLoss"]):
    w = cv.pivot(index="fold", columns="model", values=k)
    for f in w.index:
        a.plot(ORDER, w.loc[f, ORDER], marker="o", color="grey", alpha=0.5)
    a.plot(ORDER, w[ORDER].mean(), marker="D", color="black", lw=2.5, label="mean")
    a.set_title(f"5-fold CV {k} (lines = same fold)"); a.tick_params(axis="x", labelsize=9); a.legend()
plt.tight_layout(); plt.show()
""")

md("""
## 4. Precision, accuracy and the decision threshold

All the scores above label a song a hit when P(hit) ≥ 0.5. The threshold is a business choice, not part of the model:

* a **higher threshold** labels fewer songs as hits, but the ones it labels are more often right (**higher precision**,
  lower recall);
* the threshold that maximises **accuracy** is not necessarily 0.5, because the classes are not 50/50 (46% hits) and the
  probabilities are not perfectly calibrated.

Choosing the threshold on the validation songs and then scoring them would be optimistic, so the threshold is chosen on
**out-of-fold predictions inside the 8,000 training songs** and only then applied to the validation songs.

### 4.1 Precision and recall vs threshold (validation)
""")
code("""
def threshold_table(y, p, thrs=np.round(np.arange(0.30, 0.86, 0.05), 2)):
    rows = []
    for t in thrs:
        yhat = (p >= t).astype(int)
        rows.append({"threshold": t, "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
                     "recall": recall_score(y, yhat), "F1": f1_score(y, yhat), "share predicted hit": yhat.mean()})
    return pd.DataFrame(rows)


tt = threshold_table(y_va, p_va_xgb)
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
grid = np.linspace(0.05, 0.95, 91)
tg = threshold_table(y_va, p_va_xgb, grid)
for k, c in [("precision", "#E1812C"), ("recall", "#4C72B0"), ("accuracy", "black"), ("F1", "#8172B3")]:
    ax[0].plot(tg.threshold, tg[k], lw=2, color=c, label=k)
ax[0].axvline(0.5, ls="--", color="grey", lw=1)
ax[0].set(title="XGBoost on validation: metrics vs threshold", xlabel="threshold on P(hit)", ylim=(0.4, 1.0)); ax[0].legend()
for name in ORDER:
    pr, rc, _ = precision_recall_curve(y_va, VAL_PROBS[name])
    ax[1].plot(rc, pr, lw=2, color=MODEL_COLORS[name], label=f"{name}: AP {average_precision_score(y_va, VAL_PROBS[name]):.3f}")
ax[1].set(title="Precision-recall curves (validation)", xlabel="recall", ylabel="precision", ylim=(0.4, 1.01)); ax[1].legend()
plt.tight_layout(); plt.show()
display(tt.round(3))
""")
md("""
### 4.2 Thresholds chosen inside the training split

Out-of-fold XGBoost predictions on the 8,000 training songs (same 5 inner folds as the tuning) are used to pick three
thresholds: the one that maximises **accuracy**, the one that maximises **F1**, and the lowest threshold that reaches
**85% precision** (90% is out of reach for all three models: precision tops out around 87-88% even at very high thresholds). They are then applied unchanged to the validation songs.
""")
code("""
def oof_probs(make_model, X, y, folds):
    p = np.zeros(len(y))
    for a, b in folds:
        p[b] = make_model().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    return p


def pick_thresholds(y, p, target_precision=0.85):
    grid = np.round(np.arange(0.20, 0.951, 0.01), 2)
    acc = [accuracy_score(y, p >= t) for t in grid]
    f1 = [f1_score(y, p >= t) for t in grid]
    prec = np.array([precision_score(y, p >= t, zero_division=0) for t in grid])
    ok = np.where(prec >= target_precision)[0]
    return {"default 0.5": 0.5, "max accuracy": grid[int(np.argmax(acc))], "max F1": grid[int(np.argmax(f1))],
            f"precision ≥ {target_precision:.0%}": grid[ok[0]] if len(ok) else np.nan}


oof_tr_xgb = oof_probs(make_xgb, X_tr, y_tr, inner)
THR = pick_thresholds(y_tr, oof_tr_xgb)
print("thresholds chosen on training-split OOF predictions:", THR)

rows = []
for rule, t in THR.items():
    yhat = (p_va_xgb >= t).astype(int)
    rows.append({"rule": rule, "threshold": t, "accuracy": accuracy_score(y_va, yhat), "precision": precision_score(y_va, yhat),
                 "recall": recall_score(y_va, yhat), "F1": f1_score(y_va, yhat), "songs flagged as hits": int(yhat.sum())})
thr_va = pd.DataFrame(rows)
print("XGBoost on the 2,000 validation songs:")
display(thr_va.round(4))
""")
md("""
### 4.3 Threshold tuning for all three models in 5-fold CV

The same procedure inside every outer CV fold: thresholds are chosen on out-of-fold predictions within that fold's 8,000
training rows, then applied to its 2,000 held-out songs. This shows how much precision and accuracy each model gains
from a tuned threshold, without split luck.
""")
code("""
t0 = time.time()
rows = []
for fold, (Xf_tr, yf_tr, Xf_va, yf_va) in enumerate(FOLD_DATA, 1):
    ifolds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xf_tr, yf_tr))
    for name, mk in [("Random Forest", make_rf), ("Gradient Boosting", make_gb), ("XGBoost", make_xgb)]:
        thr = pick_thresholds(yf_tr, oof_probs(mk, Xf_tr, yf_tr, ifolds))
        p = OOF[name][FOLDS[fold - 1][1]]
        for rule, t in thr.items():
            yhat = (p >= t).astype(int)
            rows.append({"model": name, "fold": fold, "rule": rule, "threshold": t, "accuracy": accuracy_score(yf_va, yhat),
                         "precision": precision_score(yf_va, yhat, zero_division=0), "recall": recall_score(yf_va, yhat),
                         "F1": f1_score(yf_va, yhat), "share flagged": yhat.mean()})
thr_cv = pd.DataFrame(rows)
print(f"done in {time.time() - t0:.0f}s")
thr_sum = thr_cv.groupby(["rule", "model"])[["threshold", "accuracy", "precision", "recall", "F1", "share flagged"]].mean()
rule_order = list(THR.keys())
thr_sum = thr_sum.reindex(pd.MultiIndex.from_product([rule_order, ORDER])).round(4)
display(thr_sum)

fig, ax = plt.subplots(1, 3, figsize=(20, 4.3))
for a, k in zip(ax, ["accuracy", "precision", "recall"]):
    piv = thr_sum[k].unstack().loc[rule_order, ORDER]
    piv.plot.bar(ax=a, color=[MODEL_COLORS[m] for m in ORDER], rot=0, width=0.8)
    a.set(title=f"5-fold CV {k} by threshold rule", ylim=(0.5, 1.0) if k != "recall" else (0, 1.0), xlabel="")
    a.tick_params(axis="x", labelsize=9); a.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md("""
## 5. Testing XGBoost on `data/test.xlsx`

`test.xlsx` holds 5,000 songs with no `target` column, so test scores cannot be computed here. This section:

1. checks the test file,
2. refits the tuned XGBoost model on **all 10,000 training songs**, with the artist features rebuilt on the full training
   set and the number of trees scaled up by 25% (the model sees 25% more data than in tuning; same rule as notebook 05),
3. predicts a hit probability and a 0/1 label for every test song (at 0.5, plus a second label at the accuracy-maximising
   threshold from section 4.2) and saves them to `predictions_test_xgb.csv` in the main Hackathon folder,
4. sanity-checks the predictions and compares them with the Random Forest and sklearn Gradient Boosting.

### 5.1 Check the test data
""")
code('expected = [c for c in train_raw.columns if c != "target"]\nprint("test shape:", test_raw.shape)\nprint("missing columns:", set(expected) - set(test_raw.columns) or "none")\nprint("has target column:", "target" in test_raw.columns)\nprint("missing values:", int(test_raw[expected].isna().sum().sum()))\nprint("ids overlapping with train:", int(test_raw["id"].isin(train_raw["id"]).sum()))\ntest_raw.head()')
md("### 5.2 Refit on the full training set")
code("""
X_full, (X_test_full,) = build_sets(train_raw, [test_raw])
y_full = train_raw["target"].values
FULL_PARAMS = {**BEST_PARAMS, "n_estimators": int(round(BEST_PARAMS["n_estimators"] * len(X_full) / len(X_tr)))}

t0 = time.time()
xgb_test = make_xgb(FULL_PARAMS).fit(X_full, y_full)
print(f"fitted in {time.time() - t0:.1f}s on {X_full.shape[0]:,} songs x {X_full.shape[1]} features, params {FULL_PARAMS}")
print(f"out-of-fold AUC on the full training set (section 3.2): {roc_auc_score(y_full, OOF['XGBoost']):.4f}")
print(f"test songs whose artist appears in train: {X_test_full['artist_seen'].mean():.1%}")
""")
md("### 5.3 Predict and save")
code("""
T_ACC = float(THR["max accuracy"])
p_test_xgb = xgb_test.predict_proba(X_test_full)[:, 1]
pred_xgb = pd.DataFrame({"id": test_raw["id"], "hit_probability": p_test_xgb.round(5),
                         "predicted_target": (p_test_xgb >= 0.5).astype(int),
                         "predicted_target_tuned": (p_test_xgb >= T_ACC).astype(int)})
pred_xgb.to_csv("../predictions_test_xgb.csv", index=False)
print(f"saved ../predictions_test_xgb.csv  ({len(pred_xgb):,} rows)")
print(f"predicted hits at 0.5: {pred_xgb.predicted_target.sum():,} ({pred_xgb.predicted_target.mean():.1%}); "
      f"at tuned threshold {T_ACC}: {pred_xgb.predicted_target_tuned.sum():,} ({pred_xgb.predicted_target_tuned.mean():.1%}); "
      f"training hit rate {y_full.mean():.1%}")
pred_xgb.head(10)
""")
md("""
### 5.4 Sanity checks and comparison with the other models' test predictions
""")
code("""
p_test_rf = make_rf().fit(X_full, y_full).predict_proba(X_test_full)[:, 1]
GB_FULL = {**GB_PARAMS, "max_iter": int(round(GB_PARAMS["max_iter"] * len(X_full) / len(X_tr)))}
p_test_gb = make_gb(GB_FULL).fit(X_full, y_full).predict_proba(X_test_full)[:, 1]

fig, ax = plt.subplots(1, 4, figsize=(22, 4.2))
fig.suptitle("XGBoost: test-set prediction checks", fontsize=14, fontweight="bold", y=1.03)
b = np.linspace(0, 1, 41)
ax[0].hist(OOF["XGBoost"], bins=b, density=True, alpha=0.55, color=C_TRAIN, label="train (out-of-fold)")
ax[0].hist(p_test_xgb, bins=b, density=True, alpha=0.55, color=C_VAL, label="test")
ax[0].axvline(0.5, ls="--", color="black", lw=1); ax[0].legend()
ax[0].set(title="Predicted probability: train vs test", xlabel="P(hit)")

dec = pd.DataFrame({"train actual": train_raw.groupby("decade")["target"].mean(),
                    "test predicted": pred_xgb.assign(decade=test_raw["decade"]).groupby("decade")["predicted_target"].mean()})
dec.plot.bar(ax=ax[1], color=[C_TRAIN, C_VAL], rot=0)
ax[1].set(title="Hit rate by decade", ylabel="share of hits", ylim=(0, 1))

seen = X_test_full["artist_seen"].values == 1
vals = [p_test_xgb[seen].mean(), p_test_xgb[~seen].mean()]
ax[2].bar(["artist seen in train", "new artist"], vals, color=[MODEL_COLORS["XGBoost"], "#9AA5B1"])
for i, v in enumerate(vals):
    ax[2].text(i, v, f"{v:.2f}\\n(n={[seen.sum(), (~seen).sum()][i]:,})", ha="center", va="bottom")
ax[2].set(title="Mean predicted P(hit)", ylim=(0, 1))

agree_gb = ((p_test_gb >= 0.5) == (p_test_xgb >= 0.5)).mean()
agree_rf = ((p_test_rf >= 0.5) == (p_test_xgb >= 0.5)).mean()
ax[3].scatter(p_test_gb, p_test_xgb, s=4, alpha=0.3, color=MODEL_COLORS["XGBoost"])
ax[3].plot([0, 1], [0, 1], ls="--", color="grey")
ax[3].set(title=f"Test: XGBoost vs GB (same label {agree_gb:.1%})", xlabel="P(hit), Gradient Boosting", ylabel="P(hit), XGBoost")
plt.tight_layout(); plt.show()

print(f"same test label as Gradient Boosting for {agree_gb:.1%} of songs (corr {np.corrcoef(p_test_gb, p_test_xgb)[0, 1]:.3f}), "
      f"as Random Forest for {agree_rf:.1%} (corr {np.corrcoef(p_test_rf, p_test_xgb)[0, 1]:.3f})")
print(f"predicted hit share at 0.5: XGBoost {np.mean(p_test_xgb >= 0.5):.1%}, GB {np.mean(p_test_gb >= 0.5):.1%}, "
      f"RF {np.mean(p_test_rf >= 0.5):.1%}")
print(f"mean P(hit): known artists {vals[0]:.3f}, new artists {vals[1]:.3f}")
""")
md("## 6. Conclusions")
code("""
s = summary
print("Tuned XGBoost:", BEST_PARAMS)
print("\\nValidation split (2,000 songs, threshold 0.5):")
for m in ORDER:
    r = RESULTS[m]
    print(f"  {m:18s} AUC {r['AUC']:.4f} | accuracy {r['Accuracy']:.3f} | precision {r['Precision']:.3f} | "
          f"RMSE {r['RMSE']:.4f} | log loss {r['LogLoss']:.4f} | F1 {r['F1']:.3f}")
print("\\n5-fold CV (10,000 songs, threshold 0.5):")
for m in ORDER:
    print(f"  {m:18s} AUC {s.loc[m, ('AUC', 'mean')]:.4f} ± {s.loc[m, ('AUC', 'std')]:.4f} | "
          f"accuracy {s.loc[m, ('Accuracy', 'mean')]:.3f} | precision {s.loc[m, ('Precision', 'mean')]:.3f} | "
          f"RMSE {s.loc[m, ('RMSE', 'mean')]:.4f} | log loss {s.loc[m, ('LogLoss', 'mean')]:.4f}")
print("\\n5-fold CV with tuned thresholds (accuracy / precision / recall):")
for rule in rule_order:
    print(f"  {rule}:")
    for m in ORDER:
        r = thr_sum.loc[(rule, m)]
        print(f"    {m:18s} thr {r['threshold']:.2f} | acc {r['accuracy']:.3f} | precision {r['precision']:.3f} | recall {r['recall']:.3f}")
""")
md("CONCLUSIONS_PLACEHOLDER")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else "06_xgboost.ipynb")
print(len(cells), "cells")
