"""Builds notebooks/07_catboost.ipynb (run it, then execute with: jupyter nbconvert --to notebook --execute --inplace 07_catboost.ipynb).
The conclusions cell is a placeholder here; the committed notebook has it filled in from the executed results."""
import nbformat as nbf, sys
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# Spotify Hit Prediction: CatBoost

Training, validating and evaluating a **CatBoost** model for predicting whether a song reaches the top chart
(`target = 1`). The notebook follows `06_xgboost.ipynb` step by step (same features, same split, same CV folds, same
tuning approach with early stopping, same metrics and plots), so the models can be compared directly. CatBoost can
also use the **artist name as a native categorical feature**, which is tried as a second variant. The notebook ends
with predictions for `data/test.xlsx`.

| Step | Data | Purpose |
|---|---|---|
| Train | 80% of `train.xlsx` (8,000 songs) | Fit the model; tune hyperparameters with 5-fold CV inside it |
| Validate | 20% of `train.xlsx` (2,000 songs, stratified) | Track training progress and evaluate the tuned model |
| Cross-validate | all 10,000 songs, 5 folds | Compare CatBoost with the Random Forest, sklearn Gradient Boosting and XGBoost |
| Test | `test.xlsx` (5,000 songs, no labels) | Refit on all 10,000 songs and predict |

**Metrics:** ROC AUC (main), accuracy, RMSE (square root of the Brier score), log loss, F1, precision and recall.

Needs the `catboost` and `xgboost` packages (`pip install catboost xgboost`, both listed in `requirements.txt`).
""")
md("## 0. Setup")
code("""
import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import catboost as cb

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from itertools import product
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score, accuracy_score, log_loss, f1_score, precision_score, recall_score,
                             roc_curve, precision_recall_curve, average_precision_score, confusion_matrix)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
SEED = 42
np.random.seed(SEED)
print("catboost", cb.__version__, "| xgboost", xgb.__version__)

C_TRAIN, C_VAL = "#4C72B0", "#DD8452"
MODEL_COLORS = {"Logistic Regression": "#8172B3", "Random Forest": "#55A868",
                "Gradient Boosting": "#1DB954", "XGBoost": "#E1812C", "CatBoost": "#C9A227",
                "CatBoost + artist": "#8C564B", "MLP": "#C44E52"}

train_raw = pd.read_excel("../data/train.xlsx")
test_raw = pd.read_excel("../data/test.xlsx")
print("train:", train_raw.shape, " test:", test_raw.shape)
""")
md("""
## 1. Feature engineering

Identical to `03_random_forest.ipynb`, `05_gradient_boosting.ipynb` and `06_xgboost.ipynb`:

* **Audio and structure features** as they are, except `duration_ms` (log-transformed) and `time_signature` (4/4 flag).
* **`decade`** is kept; **`id`** is dropped (a decade proxy).
* **Engineered text features** that also work on the masked test titles: `collab`, `title_len`, `bracket`.
* **Artist history**: `artist_rate` (smoothed hit rate of the artist in the training data, always computed
  **out-of-fold** for training rows) and `artist_seen`.
* **`artist` (raw name)** is carried along as an extra text column. Only the CatBoost variant in section 2.6 uses it,
  as a native categorical feature; all other models use the 21 numeric features in `FEATURES`.
""")
code('AUDIO = ["decade", "danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",\n         "instrumentalness", "liveness", "valence", "tempo", "chorus_hit", "sections"]\nCOLLAB_RE = r"feat\\.?|featuring|&| x |,| with "\n\n\ndef base_features(d):\n    X = d[AUDIO].astype(float).copy()\n    X["log_duration"] = np.log(d["duration_ms"])\n    X["ts_4"] = (d["time_signature"] == 4).astype(float)\n    X["collab"] = d["artist"].str.contains(COLLAB_RE, case=False, regex=True).astype(float)\n    X["title_len"] = d["track"].astype(str).str.len().astype(float)\n    X["bracket"] = d["track"].astype(str).str.contains(r"[\\(\\[]| - ", regex=True).astype(float)\n    return X\n\n\ndef artist_encode(fit_df, apply_df, smoothing=10):\n    """Smoothed artist hit rate learned on fit_df and applied to apply_df."""\n    g = fit_df.groupby("artist")["target"].agg(["sum", "count"])\n    prior = fit_df["target"].mean()\n    s = apply_df["artist"].map(g["sum"]).fillna(0)\n    c = apply_df["artist"].map(g["count"]).fillna(0)\n    return ((s + smoothing * prior) / (c + smoothing)).values, (c > 0).astype(float).values\n\n\ndef artist_encode_oof(df, n_splits=5, seed=SEED):\n    """Out-of-fold artist encoding for rows that are also used for training."""\n    rate, seen = np.zeros(len(df)), np.zeros(len(df))\n    for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(df, df["target"]):\n        rate[b], seen[b] = artist_encode(df.iloc[a], df.iloc[b])\n    return rate, seen\n\n\ndef build_sets(fit_df, other_dfs):\n    """Features for the training rows (OOF artist encoding) and for any number of evaluation sets."""\n    X_fit = base_features(fit_df)\n    X_fit["artist_rate"], X_fit["artist_seen"] = artist_encode_oof(fit_df)\n    outs = []\n    for d in other_dfs:\n        X = base_features(d)\n        X["artist_rate"], X["artist_seen"] = artist_encode(fit_df, d)\n        outs.append(X)\n    X_fit["artist"] = fit_df["artist"].astype(str).values\n    for X, d in zip(outs, other_dfs):\n        X["artist"] = d["artist"].astype(str).values\n    return X_fit, outs')
md("""
### 1.1 Train / validation split

The same stratified 80/20 split (seed 42) as the other notebooks, so the 2,000 validation songs are exactly the same.
""")
code('tr_df, va_df = train_test_split(train_raw, test_size=0.2, stratify=train_raw["target"], random_state=SEED)\ntr_df, va_df = tr_df.reset_index(drop=True), va_df.reset_index(drop=True)\nX_tr, (X_va, X_te) = build_sets(tr_df, [va_df, test_raw])\ny_tr, y_va = tr_df["target"].values, va_df["target"].values\nFEATURES = [c for c in X_tr.columns if c != "artist"]   # 21 numeric features\n\nprint(f"train: {X_tr.shape}, hit rate {y_tr.mean():.3f}")\nprint(f"valid: {X_va.shape}, hit rate {y_va.mean():.3f}")\nprint(f"test : {X_te.shape}")\nprint(f"validation songs whose artist is in the training split: {X_va.artist_seen.mean():.1%}")\nprint(f"test songs whose artist is in the training split:       {X_te.artist_seen.mean():.1%}")\nX_tr.head()')
md("""
### 1.2 Evaluation helpers

The same `metrics()`, `report()`, `evaluation_dashboard()`, `plot_progress()` and `plot_importance()` helpers as in the
other notebooks. Permutation importance is computed by hand here (shuffle one column, measure the drop in AUC), so it
also works with the text `artist` column.
""")
code('RESULTS = {}      # name -> dict of validation metrics\nVAL_PROBS = {}    # name -> validation probabilities\n\n\ndef metrics(y, p, thr=0.5):\n    p = np.clip(p, 1e-6, 1 - 1e-6)\n    yhat = (p >= thr).astype(int)\n    return {"AUC": roc_auc_score(y, p), "Accuracy": accuracy_score(y, yhat),\n            "RMSE": np.sqrt(np.mean((p - y) ** 2)), "LogLoss": log_loss(y, p),\n            "F1": f1_score(y, yhat), "Precision": precision_score(y, yhat), "Recall": recall_score(y, yhat)}\n\n\ndef report(name, model, p_tr, p_va, fit_seconds=None):\n    m_tr, m_va = metrics(y_tr, p_tr), metrics(y_va, p_va)\n    RESULTS[name] = {**m_va, "Train AUC": m_tr["AUC"], "Fit time (s)": fit_seconds}\n    VAL_PROBS[name] = p_va\n    df = pd.DataFrame({"train": m_tr, "validation": m_va}).T\n    display(df.round(4))\n    gap = m_tr["AUC"] - m_va["AUC"]\n    print(f"Train-validation AUC gap: {gap:+.3f} -> " + ("possible overfitting" if gap > 0.05 else "healthy"))\n\n\ndef evaluation_dashboard(name, p, y=None):\n    y = y_va if y is None else y\n    c = MODEL_COLORS.get(name, "C0")\n    fig, ax = plt.subplots(1, 5, figsize=(22, 4.2))\n    fig.suptitle(f"{name}: validation diagnostics", fontsize=14, fontweight="bold", y=1.03)\n\n    fpr, tpr, _ = roc_curve(y, p)\n    ax[0].plot(fpr, tpr, color=c, lw=2, label=f"AUC = {roc_auc_score(y, p):.3f}")\n    ax[0].plot([0, 1], [0, 1], ls="--", color="grey"); ax[0].legend(loc="lower right")\n    ax[0].set(title="ROC curve", xlabel="false positive rate", ylabel="true positive rate")\n\n    pr, rc, _ = precision_recall_curve(y, p)\n    ax[1].plot(rc, pr, color=c, lw=2, label=f"AP = {average_precision_score(y, p):.3f}")\n    ax[1].axhline(y.mean(), ls="--", color="grey", label="baseline"); ax[1].legend(loc="lower left")\n    ax[1].set(title="Precision-recall curve", xlabel="recall", ylabel="precision")\n\n    cm = confusion_matrix(y, (p >= 0.5).astype(int))\n    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax[2],\n                xticklabels=["pred 0", "pred 1"], yticklabels=["true 0", "true 1"])\n    ax[2].set_title(f"Confusion matrix (acc {np.trace(cm) / cm.sum():.3f})")\n\n    frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")\n    ax[3].plot(mean_p, frac, marker="o", color=c); ax[3].plot([0, 1], [0, 1], ls="--", color="grey")\n    ax[3].set(title="Calibration", xlabel="predicted probability", ylabel="observed hit rate")\n\n    ax[4].hist(p[y == 0], bins=30, alpha=0.6, color="#9AA5B1", label="true non-hit", density=True)\n    ax[4].hist(p[y == 1], bins=30, alpha=0.6, color=c, label="true hit", density=True)\n    ax[4].axvline(0.5, ls="--", color="black", lw=1); ax[4].legend()\n    ax[4].set(title="Predicted probabilities", xlabel="P(hit)")\n    plt.tight_layout(); plt.show()\n\n\ndef plot_progress(hist, x_label, title, best_x=None):\n    """hist: DataFrame with column x plus train_/val_ columns for auc, rmse, logloss, acc."""\n    fig, ax = plt.subplots(1, 4, figsize=(22, 4))\n    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.04)\n    for a, (k, lab) in zip(ax, [("auc", "ROC AUC (higher is better)"), ("rmse", "RMSE (lower is better)"),\n                                 ("logloss", "Log loss (lower is better)"), ("acc", "Accuracy (higher is better)")]):\n        a.plot(hist["x"], hist[f"train_{k}"], color=C_TRAIN, lw=2, label="train")\n        a.plot(hist["x"], hist[f"val_{k}"], color=C_VAL, lw=2, label="validation")\n        if best_x is not None:\n            a.axvline(best_x, ls="--", color="black", lw=1, label=f"best = {best_x}")\n        a.set(title=lab, xlabel=x_label); a.legend()\n    plt.tight_layout(); plt.show()\n\n\ndef progress_row(x, p_tr, p_va):\n    m1, m2 = metrics(y_tr, p_tr), metrics(y_va, p_va)\n    return {"x": x, "train_auc": m1["AUC"], "val_auc": m2["AUC"], "train_rmse": m1["RMSE"], "val_rmse": m2["RMSE"],\n            "train_logloss": m1["LogLoss"], "val_logloss": m2["LogLoss"], "train_acc": m1["Accuracy"], "val_acc": m2["Accuracy"]}\n\n\ndef plot_importance(name, model, X, y, top=15, n_repeats=5):\n    rng = np.random.RandomState(SEED)\n    base = roc_auc_score(y, model.predict_proba(X)[:, 1])\n    drops = {}\n    for col in X.columns:\n        d = []\n        for _ in range(n_repeats):\n            Xp = X.copy(); Xp[col] = rng.permutation(Xp[col].values)\n            d.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))\n        drops[col] = (np.mean(d), np.std(d))\n    imp = pd.Series({k: v[0] for k, v in drops.items()}).sort_values()\n    err = pd.Series({k: v[1] for k, v in drops.items()})[imp.index]\n    imp, err = imp.tail(top), err.tail(top)\n    fig, ax = plt.subplots(figsize=(8, 0.35 * len(imp) + 1))\n    ax.barh(imp.index, imp.values, xerr=err.values, color=MODEL_COLORS.get(name, "C0"))\n    ax.set(title=f"{name}: permutation importance (drop in validation AUC)", xlabel="AUC drop when shuffled")\n    plt.tight_layout(); plt.show()\n    return imp')


md("""
## 2. CatBoost

**How it works:** CatBoost is another gradient-boosting library: it adds trees one after another, each fitted to the
errors of the trees before it, like sklearn's gradient boosting and XGBoost. Three design choices set it apart:

* **symmetric (oblivious) trees**: every node at the same depth uses the same split, so a depth-6 tree is a lookup table
  of 64 leaves. The trees are weaker one by one but hard to overfit, and prediction is very fast;
* **ordered boosting**: each song's gradient is computed by a model that has not seen that song (a random ordering of
  the rows), which reduces the bias that makes boosted models overfit on small data;
* **native categorical features**: a text column such as `artist` can be given as is. CatBoost turns it into target
  statistics (smoothed hit rates) using the same ordering trick, so a song's own label never leaks into its encoding, and
  it can also combine categories into new features.

| Parameter | Meaning |
|---|---|
| `iterations` | number of boosting rounds (trees) |
| `learning_rate` | weight of each new tree |
| `depth` | depth of each symmetric tree (2^depth leaves) |
| `l2_leaf_reg` | L2 penalty on leaf values; larger is smoother |
| `random_strength` | noise added to split scores, against overfitting |
| `bootstrap_type` + `subsample` / `bagging_temperature` | how rows are sampled or weighted for each tree |
| `rsm` | share of features considered at each split (like `colsample`) |

### 2.1 Training progress (one tree at a time)

CatBoost can return the predictions after every k trees (`staged_predict_proba`), so the train and validation metrics
are computed every 10 trees with the same `metrics()` helper as the other notebooks. Here it trains 1,500 trees at
learning rate 0.05 with default settings (depth 6, `l2_leaf_reg` 3) and no early stopping, to see what happens when it
runs too long.
""")
code("""
CB_FIXED = dict(loss_function="Logloss", random_seed=SEED, thread_count=os.cpu_count(), logging_level="Silent",
                allow_writing_files=False)


def cb_history(model, Xa, Xb, step=10):
    rows = []
    for k, (pa, pb) in enumerate(zip(model.staged_predict_proba(Xa, eval_period=step),
                                     model.staged_predict_proba(Xb, eval_period=step)), 1):
        rows.append(progress_row(k * step, pa[:, 1], pb[:, 1]))
    return pd.DataFrame(rows)


t0 = time.time()
cb_long = cb.CatBoostClassifier(iterations=1500, learning_rate=0.05, **CB_FIXED).fit(X_tr[FEATURES], y_tr)
hist_cb = cb_history(cb_long, X_tr[FEATURES], X_va[FEATURES])
best_it_long = int(hist_cb.loc[hist_cb.val_logloss.idxmin(), "x"])
plot_progress(hist_cb, "boosting rounds (trees)", "CatBoost (defaults, depth 6): training progress at learning rate 0.05",
              best_x=best_it_long)
print(f"{time.time() - t0:.0f}s; validation log loss is lowest after ~{best_it_long} trees "
      f"(AUC {hist_cb.set_index('x').loc[best_it_long, 'val_auc']:.4f}, log loss {hist_cb.val_logloss.min():.4f}); "
      f"after 1500 trees AUC is {hist_cb.val_auc.iloc[-1]:.4f}, log loss {hist_cb.val_logloss.iloc[-1]:.4f}")
""")
md("""
**Reading the curves:** the pattern is the same as for the other boosters: the training curves keep improving, while
validation log loss and RMSE reach a minimum and then slowly climb as later trees fit noise. So the number of trees has to be
tuned, together with the tree depth and regularisation.

### 2.2 Hyperparameter tuning with 5-fold CV on the training split

Every setting is scored by **5-fold cross-validation inside the 8,000-song training split** (`catboost.cv`, same inner
folds as notebook 06), with the validation songs kept untouched. Each CV run uses **early stopping on the mean CV log
loss** (stop when it has not improved for 50 rounds), so the number of trees is tuned at the same time. Settings are
compared by mean CV log loss, as in notebooks 05 and 06.

The search goes in three stages, each keeping the winner of the one before, all at learning rate 0.05:

1. tree shape: `depth` x `l2_leaf_reg`;
2. randomisation: row sampling (`bootstrap_type` with `subsample` or `bagging_temperature`) x `rsm` x `random_strength`;
3. a **lower or higher learning rate** with early stopping.
""")
code("""
inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr))
pool_tr = cb.Pool(X_tr[FEATURES], y_tr)


def cv_score(params, pool=pool_tr, lr=0.05, max_rounds=3000, stop=50):
    r = cb.cv(pool, {**CB_FIXED, "custom_metric": ["AUC"], **params, "learning_rate": lr}, num_boost_round=max_rounds,
              folds=inner, early_stopping_rounds=stop, as_pandas=True, verbose=False)
    i = int(r["test-Logloss-mean"].idxmin())
    return {"best trees": i + 1, "CV log loss": r["test-Logloss-mean"][i], "CV AUC": r["test-AUC-mean"][i],
            "CV AUC std": r["test-AUC-std"][i], "train log loss": r["train-Logloss-mean"][i]}, r


# Stage 1: tree shape
t0 = time.time()
S1 = {"depth": [3, 4, 5, 6, 7, 8], "l2_leaf_reg": [1, 3, 10, 30]}
rows = []
for vals in product(*S1.values()):
    p = dict(zip(S1, vals))
    rows.append({**p, **cv_score(p)[0]})
stage1 = pd.DataFrame(rows).sort_values("CV log loss").reset_index(drop=True)
print(f"stage 1: {len(stage1)} settings x 5 folds in {time.time() - t0:.0f}s")
display(stage1.head(10).round(4))
best1 = {"depth": int(stage1.loc[0, "depth"]), "l2_leaf_reg": float(stage1.loc[0, "l2_leaf_reg"])}
print("best tree shape:", best1)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
piv = stage1.pivot(index="depth", columns="l2_leaf_reg", values="CV log loss")
sns.heatmap(piv, annot=True, fmt=".4f", cmap="YlOrBr_r", cbar=False, ax=ax[0])
ax[0].set_title("CV log loss: depth x l2_leaf_reg")
d = stage1.groupby("depth").agg({"CV AUC": "max", "best trees": "median"})
ax[1].bar(d.index.astype(str), d["CV AUC"], color=MODEL_COLORS["CatBoost"])
for i, (a, t) in enumerate(zip(d["CV AUC"], d["best trees"])):
    ax[1].text(i, a, f"{a:.4f}\\n~{t:.0f} trees", ha="center", va="bottom")
ax[1].set(title="Best CV AUC by depth", xlabel="depth", ylim=(d["CV AUC"].min() - 0.01, d["CV AUC"].max() + 0.006))
plt.tight_layout(); plt.show()
""")
code("""
# Stage 2: randomisation (row sampling, feature sampling, split noise)
t0 = time.time()
SAMPLING = [{"bootstrap_type": "Bayesian", "bagging_temperature": 0.0},
            {"bootstrap_type": "Bayesian", "bagging_temperature": 1.0},
            {"bootstrap_type": "Bernoulli", "subsample": 0.7},
            {"bootstrap_type": "Bernoulli", "subsample": 0.85}]
rows = []
for samp, rsm, rs in product(SAMPLING, [0.6, 0.8, 1.0], [0.5, 1.0, 3.0]):
    p = {**best1, **samp, "rsm": rsm, "random_strength": rs}
    label = samp["bootstrap_type"] + (f" t={samp['bagging_temperature']}" if "bagging_temperature" in samp
                                       else f" subsample={samp['subsample']}")
    rows.append({"sampling": label, "rsm": rsm, "random_strength": rs, **cv_score(p)[0], "_params": p})
stage2 = pd.DataFrame(rows).sort_values("CV log loss").reset_index(drop=True)
print(f"stage 2: {len(stage2)} settings x 5 folds in {time.time() - t0:.0f}s")
display(stage2.drop(columns="_params").head(8).round(4))
best2 = stage2.loc[0, "_params"]
print("best so far:", best2)
print(f"spread of CV log loss over stages 1+2: {min(stage1['CV log loss'].min(), stage2['CV log loss'].min()):.4f} "
      f"to {max(stage1['CV log loss'].max(), stage2['CV log loss'].max()):.4f}")
""")
md("""
### 2.3 Learning rate + early stopping

With the tree shape and randomisation fixed, the learning rate is varied. Early stopping on the CV log loss picks the
number of trees for each rate. The curves are the mean CV log loss and AUC (on held-out folds of the training split)
per round.
""")
code("""
LRS = [0.1, 0.05, 0.03, 0.02]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
lr_rows = []
for lr, col in zip(LRS, ["#E76F51", "#E9C46A", "#2A9D8F", "#264653"]):
    s, r = cv_score(best2, lr=lr, max_rounds=8000, stop=100)
    lr_rows.append({"learning_rate": lr, **s})
    ax[0].plot(r.index + 1, r["test-AUC-mean"], color=col, lw=2, label=f"lr = {lr}")
    ax[1].plot(r.index + 1, r["test-Logloss-mean"], color=col, lw=2, label=f"lr = {lr}")
lr_tab = pd.DataFrame(lr_rows)
display(lr_tab.round(4))
ax[0].set(title="Mean CV AUC (training split)", xlabel="trees", ylim=(0.88, None)); ax[0].legend()
ax[1].set(title="Mean CV log loss (training split)", xlabel="trees", ylim=(None, 0.40)); ax[1].legend()
plt.tight_layout(); plt.show()

best_lr = lr_tab.sort_values("CV log loss").iloc[0]
BEST_PARAMS = dict(iterations=int(best_lr["best trees"]), learning_rate=float(best_lr["learning_rate"]), **best2)
print("chosen:", BEST_PARAMS)
""")
md("""
### 2.4 Final model and validation results

The tuned model is trained on the 8,000 training songs (number of trees from CV early stopping, no peeking at the
validation set) and scored once on the 2,000 validation songs.
""")
code("""
def make_cb(params=None, cat=False):
    return cb.CatBoostClassifier(**(params or BEST_PARAMS), **CB_FIXED, cat_features=["artist"] if cat else None)


t0 = time.time()
cb_final = make_cb().fit(X_tr[FEATURES], y_tr)
fit_cb = time.time() - t0
p_tr_cb, p_va_cb = cb_final.predict_proba(X_tr[FEATURES])[:, 1], cb_final.predict_proba(X_va[FEATURES])[:, 1]
report("CatBoost", cb_final, p_tr_cb, p_va_cb, fit_cb)
evaluation_dashboard("CatBoost", p_va_cb)

hist_final = cb_history(cb_final, X_tr[FEATURES], X_va[FEATURES], step=5)
plot_progress(hist_final, "boosting rounds (trees)", "Tuned CatBoost: training progress", best_x=BEST_PARAMS["iterations"])
print(f"lowest validation log loss would have been after ~{int(hist_final.loc[hist_final.val_logloss.idxmin(), 'x'])} trees; "
      f"the CV-chosen {BEST_PARAMS['iterations']} trees were used")
""")
md("""
### 2.5 Feature importance

Permutation importance on the validation set (as for the other models), next to CatBoost's own importance
(`PredictionValuesChange`: how much the prediction moves on average when the feature's value changes).
""")
code("""
imp_cb = plot_importance("CatBoost", cb_final, X_va[FEATURES], y_va)
own = pd.Series(cb_final.get_feature_importance(), index=FEATURES)
(own / own.sum()).sort_values().plot.barh(figsize=(8, 6), color=MODEL_COLORS["CatBoost"])
plt.title("CatBoost: built-in importance (share of PredictionValuesChange)"); plt.tight_layout(); plt.show()
""")
md("""
### 2.6 Variant: the artist as a native categorical feature

So far the artist enters only through `artist_rate` and `artist_seen`, built by hand out-of-fold. CatBoost can take the
raw `artist` name instead and build its own ordered target statistics (a hit rate per artist computed only from songs
that come earlier in a random ordering) plus artist frequency counters. Three feature sets are compared with the same
5-fold CV on the training split, using the tuned parameters from 2.3 and early stopping for the number of trees:

* **A. hand-made only**: the 21 features above (the model of 2.4);
* **B. hand-made + `artist`**: the 21 features plus the raw artist as a categorical feature;
* **C. `artist` instead**: drop `artist_rate` / `artist_seen` and let CatBoost encode the artist on its own.

The better of B and C (by CV log loss) becomes the **"CatBoost + artist"** model compared in section 3.

**A trap to avoid:** `artist_rate` in `X_tr` was built out-of-fold with the *same* 5 folds that the tuning CV uses. A
training row in fold 1 therefore carries a hit rate computed partly from the labels of fold 2. With only the rate, that
is a mild, hard-to-exploit leak (the same as in notebook 06). But once the model also sees the raw artist name, it can
learn per artist how the rate moved and decode the held-out labels: run naively through `catboost.cv`, variant B looked
like a big win (CV AUC ~0.92) and then collapsed on the validation songs (AUC ~0.86, training AUC 1.00). So here every
inner fold rebuilds the hand-made artist features from its own training rows only, exactly as the outer CV in section
3.2 does, and the number of trees is read from the mean held-out curve of the 5 folds.
""")
code("""
NO_ARTIST = [c for c in FEATURES if c not in ("artist_rate", "artist_seen")]
VARIANTS = {"A. hand-made only": (FEATURES, False), "B. hand-made + artist": (FEATURES + ["artist"], True),
            "C. artist instead": (NO_ARTIST + ["artist"], True)}
TUNED = {k: v for k, v in BEST_PARAMS.items() if k not in ("iterations", "learning_rate")}
MAX_ROUNDS = 3000

# Honest inner CV: the hand-made artist features are rebuilt inside every inner fold (as in section 3.2)
INNER_SETS = []
for a, b in inner:
    f_tr, f_va = tr_df.iloc[a].reset_index(drop=True), tr_df.iloc[b].reset_index(drop=True)
    Xa, (Xb,) = build_sets(f_tr, [f_va])
    INNER_SETS.append((Xa, f_tr["target"].values, Xb, f_va["target"].values))


def honest_cv(cols, cat, params=TUNED, lr=BEST_PARAMS["learning_rate"], max_rounds=MAX_ROUNDS):
    ll, auc = [], []
    for Xa, ya, Xb, yb in INNER_SETS:
        m = cb.CatBoostClassifier(**params, iterations=max_rounds, learning_rate=lr, **CB_FIXED, custom_metric=["AUC"],
                                  cat_features=["artist"] if cat else None, use_best_model=False)
        m.fit(Xa[cols], ya, eval_set=(Xb[cols], yb))
        ev = m.get_evals_result()["validation"]
        ll.append(ev["Logloss"]); auc.append(ev["AUC"])
    r = pd.DataFrame({"test-Logloss-mean": np.mean(ll, axis=0), "test-AUC-mean": np.mean(auc, axis=0),
                      "test-AUC-std": np.std(auc, axis=0)})
    i = int(r["test-Logloss-mean"].idxmin())
    return {"best trees": i + 1, "CV log loss": r["test-Logloss-mean"][i], "CV AUC": r["test-AUC-mean"][i],
            "CV AUC std": r["test-AUC-std"][i]}, r


rows, var_curves = [], {}
t0 = time.time()
for name, (cols, cat) in VARIANTS.items():
    s, r = honest_cv(cols, cat)
    rows.append({"feature set": name, "n features": len(cols), **s})
    var_curves[name] = r
var_tab = pd.DataFrame(rows).set_index("feature set")
print(f"{time.time() - t0:.0f}s")
display(var_tab.round(4))

fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for (name, r), col in zip(var_curves.items(), [MODEL_COLORS["CatBoost"], MODEL_COLORS["CatBoost + artist"], "#4C72B0"]):
    ax[0].plot(r.index + 1, r["test-AUC-mean"], lw=2, color=col, label=name)
    ax[1].plot(r.index + 1, r["test-Logloss-mean"], lw=2, color=col, label=name)
ax[0].set(title="Mean inner-CV AUC (training split)", xlabel="trees", ylim=(0.86, None)); ax[0].legend()
ax[1].set(title="Mean inner-CV log loss (training split)", xlabel="trees", ylim=(None, 0.42)); ax[1].legend()
plt.tight_layout(); plt.show()

CAT_VARIANT = var_tab.loc[["B. hand-made + artist", "C. artist instead"], "CV log loss"].idxmin()
CAT_COLS = VARIANTS[CAT_VARIANT][0]
CAT_PARAMS = {**BEST_PARAMS, "iterations": int(var_tab.loc[CAT_VARIANT, "best trees"])}
print(f"'CatBoost + artist' uses {CAT_VARIANT} with {CAT_PARAMS['iterations']} trees")

t0 = time.time()
cb_cat = make_cb(CAT_PARAMS, cat=True).fit(X_tr[CAT_COLS], y_tr)
fit_cat = time.time() - t0
p_va_cat = cb_cat.predict_proba(X_va[CAT_COLS])[:, 1]
report("CatBoost + artist", cb_cat, cb_cat.predict_proba(X_tr[CAT_COLS])[:, 1], p_va_cat, fit_cat)
evaluation_dashboard("CatBoost + artist", p_va_cat)
imp_cat = plot_importance("CatBoost + artist", cb_cat, X_va[CAT_COLS], y_va)
""")

md("""
## 3. Comparison with the Random Forest, sklearn Gradient Boosting and XGBoost

### 3.1 Same validation split

The Random Forest is rebuilt as in `03_random_forest.ipynb` (400 trees, `max_features="sqrt"`, minimum leaf size tuned on
validation), sklearn's gradient boosting with the hyperparameters tuned in `05_gradient_boosting.ipynb`, and XGBoost
with the hyperparameters tuned in `06_xgboost.ipynb`. All five models are trained on the same 8,000 songs.
""")
code("""
GB_PARAMS = dict(learning_rate=0.05, max_iter=174, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=0.0)  # notebook 05
XGB_PARAMS = dict(n_estimators=243, learning_rate=0.05, max_depth=4, min_child_weight=1, subsample=0.7,           # notebook 06
                  colsample_bytree=1.0, reg_lambda=0.0, reg_alpha=0.5, gamma=1.0)

rows = []
for leaf in [1, 2, 3, 5, 8, 12, 20, 30, 50]:
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1,
                               random_state=SEED).fit(X_tr[FEATURES], y_tr)
    rows.append((leaf, roc_auc_score(y_va, m.predict_proba(X_va[FEATURES])[:, 1])))
best_leaf_rf = max(rows, key=lambda r: r[1])[0]
print("Random Forest min_samples_leaf (as in notebook 03):", best_leaf_rf)


def make_rf():
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=best_leaf_rf, max_features="sqrt", n_jobs=-1,
                                  random_state=SEED)


def make_gb(params=GB_PARAMS):
    return HistGradientBoostingClassifier(**params, early_stopping=False, random_state=SEED)


def make_xgb(params=XGB_PARAMS):
    return xgb.XGBClassifier(**params, tree_method="hist", random_state=SEED, n_jobs=-1)


# name -> (model factory, columns it uses)
MODELS = {"Random Forest": (make_rf, FEATURES), "Gradient Boosting": (make_gb, FEATURES), "XGBoost": (make_xgb, FEATURES),
          "CatBoost": (make_cb, FEATURES), "CatBoost + artist": (lambda: make_cb(CAT_PARAMS, cat=True), CAT_COLS)}
ORDER = list(MODELS)

for name in ["Random Forest", "Gradient Boosting", "XGBoost"]:
    mk, cols = MODELS[name]
    t0 = time.time(); m = mk().fit(X_tr[cols], y_tr); ft = time.time() - t0
    print(f"--- {name}"); report(name, m, m.predict_proba(X_tr[cols])[:, 1], m.predict_proba(X_va[cols])[:, 1], ft)

cmp = pd.DataFrame(RESULTS).T.loc[ORDER].astype(float)
display(cmp[["AUC", "Accuracy", "RMSE", "LogLoss", "F1", "Precision", "Recall", "Train AUC", "Fit time (s)"]].round(4))

fig, ax = plt.subplots(1, 3, figsize=(19, 4.6))
for name in ORDER:
    p = VAL_PROBS[name]
    fpr, tpr, _ = roc_curve(y_va, p)
    ax[0].plot(fpr, tpr, lw=2, color=MODEL_COLORS[name], label=f"{name}: AUC {roc_auc_score(y_va, p):.3f}")
    frac, mp = calibration_curve(y_va, p, n_bins=10, strategy="quantile")
    ax[1].plot(mp, frac, marker="o", color=MODEL_COLORS[name], label=name)
ax[0].plot([0, 1], [0, 1], ls="--", color="grey"); ax[0].legend(loc="lower right", fontsize=8)
ax[0].set(title="ROC curves (validation)", xlabel="false positive rate", ylabel="true positive rate")
ax[1].plot([0, 1], [0, 1], ls="--", color="grey"); ax[1].legend(fontsize=8)
ax[1].set(title="Calibration (validation)", xlabel="predicted probability", ylabel="observed hit rate")
agree = ((VAL_PROBS["XGBoost"] >= 0.5) == (p_va_cb >= 0.5)).mean()
ax[2].scatter(VAL_PROBS["XGBoost"], p_va_cb, s=5, alpha=0.4, color=MODEL_COLORS["CatBoost"])
ax[2].plot([0, 1], [0, 1], ls="--", color="grey")
ax[2].set(title=f"Predicted P(hit) per song (same label {agree:.1%})", xlabel="XGBoost", ylabel="CatBoost")
plt.tight_layout(); plt.show()
""")
md("""
### 3.2 Five-fold cross-validation on all 10,000 songs

All five models are refit on 5 different splits of all 10,000 songs with their tuned hyperparameters; inside every fold
the artist encoding is re-learned on that fold's training rows only (and CatBoost's own artist statistics only ever see
the fold's training rows). The folds are the same as in notebooks 05 and 06.
""")
code("""
t0 = time.time()
cv_rows = []
OOF = {n: np.zeros(len(train_raw)) for n in ORDER}
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train_raw, train_raw["target"]))
FOLD_DATA = []
for fold, (a, b) in enumerate(FOLDS, 1):
    f_tr, f_va = train_raw.iloc[a].reset_index(drop=True), train_raw.iloc[b].reset_index(drop=True)
    Xf_tr, (Xf_va,) = build_sets(f_tr, [f_va])
    FOLD_DATA.append((Xf_tr, f_tr["target"].values, Xf_va, f_va["target"].values))
    for name, (mk, cols) in MODELS.items():
        t1 = time.time()
        p = mk().fit(Xf_tr[cols], f_tr["target"]).predict_proba(Xf_va[cols])[:, 1]
        cv_rows.append({"model": name, "fold": fold, **metrics(f_va["target"].values, p), "Fit time (s)": time.time() - t1})
        OOF[name][b] = p
cv = pd.DataFrame(cv_rows)
print(f"{time.time() - t0:.0f}s")
summary = (cv.groupby("model")[["AUC", "Accuracy", "RMSE", "LogLoss", "F1", "Precision", "Recall", "Fit time (s)"]]
           .agg(["mean", "std"]).loc[ORDER].round(4))
display(summary)

wide = cv.pivot(index="fold", columns="model", values="AUC")
for mine in ["CatBoost", "CatBoost + artist"]:
    for other in ["Random Forest", "Gradient Boosting", "XGBoost"]:
        diff = wide[mine] - wide[other]
        print(f"AUC difference ({mine} - {other}) per fold: {np.round(diff.values, 4)}; "
              f"mean {diff.mean():+.4f}, {mine} better in {(diff > 0).sum()} of 5 folds")

fig, ax = plt.subplots(1, 4, figsize=(24, 4.3))
short = {"Random Forest": "RF", "Gradient Boosting": "GB", "XGBoost": "XGB", "CatBoost": "CB", "CatBoost + artist": "CB+artist"}
for a, k in zip(ax, ["AUC", "Accuracy", "RMSE", "LogLoss"]):
    w = cv.pivot(index="fold", columns="model", values=k)[ORDER].rename(columns=short)
    for f in w.index:
        a.plot(w.columns, w.loc[f], marker="o", color="grey", alpha=0.5)
    a.plot(w.columns, w.mean(), marker="D", color="black", lw=2.5, label="mean")
    a.set_title(f"5-fold CV {k} (lines = same fold)"); a.legend()
plt.tight_layout(); plt.show()

BEST_CB = max(["CatBoost", "CatBoost + artist"], key=lambda n: summary.loc[n, ("AUC", "mean")])
print(f"CatBoost variant with the higher CV AUC (used for thresholds and test predictions): {BEST_CB}")
""")

md("""
## 4. Precision, accuracy and the decision threshold

All the scores above label a song a hit when P(hit) ≥ 0.5. The threshold is a business choice, not part of the model:

* a **higher threshold** labels fewer songs as hits, but the ones it labels are more often right (**higher precision**,
  lower recall);
* the threshold that maximises **accuracy** is not necessarily 0.5, because the classes are not 50/50 (46% hits) and the
  probabilities are not perfectly calibrated.

Choosing the threshold on the validation songs and then scoring them would be optimistic, so the threshold is chosen on
**out-of-fold predictions inside the 8,000 training songs** and only then applied to the validation songs. Sections 4.1
and 4.2 use the CatBoost variant with the higher CV AUC (`BEST_CB`); section 4.3 covers all five models.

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


p_va_best = VAL_PROBS[BEST_CB]
tt = threshold_table(y_va, p_va_best)
fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
tg = threshold_table(y_va, p_va_best, np.linspace(0.05, 0.95, 91))
for k, c in [("precision", "#E1812C"), ("recall", "#4C72B0"), ("accuracy", "black"), ("F1", "#8172B3")]:
    ax[0].plot(tg.threshold, tg[k], lw=2, color=c, label=k)
ax[0].axvline(0.5, ls="--", color="grey", lw=1)
ax[0].set(title=f"{BEST_CB} on validation: metrics vs threshold", xlabel="threshold on P(hit)", ylim=(0.4, 1.0)); ax[0].legend()
for name in ORDER:
    pr, rc, _ = precision_recall_curve(y_va, VAL_PROBS[name])
    ax[1].plot(rc, pr, lw=2, color=MODEL_COLORS[name], label=f"{name}: AP {average_precision_score(y_va, VAL_PROBS[name]):.3f}")
ax[1].set(title="Precision-recall curves (validation)", xlabel="recall", ylabel="precision", ylim=(0.4, 1.01)); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
display(tt.round(3))
""")
md("""
### 4.2 Thresholds chosen inside the training split

Out-of-fold CatBoost predictions on the 8,000 training songs (same 5 inner folds as the tuning) are used to pick three
thresholds: the one that maximises **accuracy**, the one that maximises **F1**, and the lowest threshold that reaches
**85% precision**. They are then applied unchanged to the validation songs.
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


mk_best, cols_best = MODELS[BEST_CB]
oof_tr_cb = oof_probs(mk_best, X_tr[cols_best], y_tr, inner)
THR = pick_thresholds(y_tr, oof_tr_cb)
print("thresholds chosen on training-split OOF predictions:", THR)

rows = []
for rule, t in THR.items():
    yhat = (p_va_best >= t).astype(int)
    rows.append({"rule": rule, "threshold": t, "accuracy": accuracy_score(y_va, yhat), "precision": precision_score(y_va, yhat),
                 "recall": recall_score(y_va, yhat), "F1": f1_score(y_va, yhat), "songs flagged as hits": int(yhat.sum())})
thr_va = pd.DataFrame(rows)
print(f"{BEST_CB} on the 2,000 validation songs:")
display(thr_va.round(4))
""")
md("""
### 4.3 Threshold tuning for all five models in 5-fold CV

The same procedure inside every outer CV fold: thresholds are chosen on out-of-fold predictions within that fold's 8,000
training rows, then applied to its 2,000 held-out songs. This shows how much precision and accuracy each model gains
from a tuned threshold, without split luck.
""")
code("""
t0 = time.time()
rows = []
for fold, (Xf_tr, yf_tr, Xf_va, yf_va) in enumerate(FOLD_DATA, 1):
    ifolds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xf_tr, yf_tr))
    for name, (mk, cols) in MODELS.items():
        thr = pick_thresholds(yf_tr, oof_probs(mk, Xf_tr[cols], yf_tr, ifolds))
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

fig, ax = plt.subplots(1, 3, figsize=(22, 4.3))
for a, k in zip(ax, ["accuracy", "precision", "recall"]):
    piv = thr_sum[k].unstack().loc[rule_order, ORDER]
    piv.plot.bar(ax=a, color=[MODEL_COLORS[m] for m in ORDER], rot=0, width=0.85)
    a.set(title=f"5-fold CV {k} by threshold rule", ylim=(0.5, 1.0) if k != "recall" else (0, 1.0), xlabel="")
    a.tick_params(axis="x", labelsize=9); a.legend(fontsize=7)
plt.tight_layout(); plt.show()
""")

md("""
## 5. Testing CatBoost on `data/test.xlsx`

`test.xlsx` holds 5,000 songs with no `target` column, so test scores cannot be computed here. This section:

1. checks the test file,
2. refits the CatBoost variant with the higher CV AUC on **all 10,000 training songs**, with the artist features rebuilt
   on the full training set and the number of trees scaled up by 25% (the model sees 25% more data than in tuning; same
   rule as notebooks 05 and 06),
3. predicts a hit probability and a 0/1 label for every test song (at 0.5, plus a second label at the accuracy-maximising
   threshold from section 4.2) and saves them to `predictions_test_catboost.csv` in the main Hackathon folder,
4. sanity-checks the predictions and compares them with the Random Forest, sklearn Gradient Boosting and XGBoost.

### 5.1 Check the test data
""")
code('expected = [c for c in train_raw.columns if c != "target"]\nprint("test shape:", test_raw.shape)\nprint("missing columns:", set(expected) - set(test_raw.columns) or "none")\nprint("has target column:", "target" in test_raw.columns)\nprint("missing values:", int(test_raw[expected].isna().sum().sum()))\nprint("ids overlapping with train:", int(test_raw["id"].isin(train_raw["id"]).sum()))\ntest_raw.head()')
md("### 5.2 Refit on the full training set")
code("""
X_full, (X_test_full,) = build_sets(train_raw, [test_raw])
y_full = train_raw["target"].values
scale = len(X_full) / len(X_tr)
base_params, use_cat = (CAT_PARAMS, True) if BEST_CB == "CatBoost + artist" else (BEST_PARAMS, False)
FULL_PARAMS = {**base_params, "iterations": int(round(base_params["iterations"] * scale))}

t0 = time.time()
cb_test = make_cb(FULL_PARAMS, cat=use_cat).fit(X_full[cols_best], y_full)
print(f"{BEST_CB}: fitted in {time.time() - t0:.1f}s on {X_full.shape[0]:,} songs x {len(cols_best)} features, params {FULL_PARAMS}")
print(f"out-of-fold AUC on the full training set (section 3.2): {roc_auc_score(y_full, OOF[BEST_CB]):.4f}")
print(f"test songs whose artist appears in train: {X_test_full['artist_seen'].mean():.1%}")
""")
md("### 5.3 Predict and save")
code("""
T_ACC = float(THR["max accuracy"])
p_test_cb = cb_test.predict_proba(X_test_full[cols_best])[:, 1]
pred_cb = pd.DataFrame({"id": test_raw["id"], "hit_probability": p_test_cb.round(5),
                        "predicted_target": (p_test_cb >= 0.5).astype(int),
                        "predicted_target_tuned": (p_test_cb >= T_ACC).astype(int)})
pred_cb.to_csv("../predictions_test_catboost.csv", index=False)
print(f"saved ../predictions_test_catboost.csv  ({len(pred_cb):,} rows, model: {BEST_CB})")
print(f"predicted hits at 0.5: {pred_cb.predicted_target.sum():,} ({pred_cb.predicted_target.mean():.1%}); "
      f"at tuned threshold {T_ACC}: {pred_cb.predicted_target_tuned.sum():,} ({pred_cb.predicted_target_tuned.mean():.1%}); "
      f"training hit rate {y_full.mean():.1%}")
pred_cb.head(10)
""")
md("""
### 5.4 Sanity checks and comparison with the other models' test predictions
""")
code("""
p_test_rf = make_rf().fit(X_full[FEATURES], y_full).predict_proba(X_test_full[FEATURES])[:, 1]
GB_FULL = {**GB_PARAMS, "max_iter": int(round(GB_PARAMS["max_iter"] * scale))}
p_test_gb = make_gb(GB_FULL).fit(X_full[FEATURES], y_full).predict_proba(X_test_full[FEATURES])[:, 1]
XGB_FULL = {**XGB_PARAMS, "n_estimators": int(round(XGB_PARAMS["n_estimators"] * scale))}
p_test_xgb = make_xgb(XGB_FULL).fit(X_full[FEATURES], y_full).predict_proba(X_test_full[FEATURES])[:, 1]

fig, ax = plt.subplots(1, 4, figsize=(22, 4.2))
fig.suptitle(f"{BEST_CB}: test-set prediction checks", fontsize=14, fontweight="bold", y=1.03)
b = np.linspace(0, 1, 41)
ax[0].hist(OOF[BEST_CB], bins=b, density=True, alpha=0.55, color=C_TRAIN, label="train (out-of-fold)")
ax[0].hist(p_test_cb, bins=b, density=True, alpha=0.55, color=C_VAL, label="test")
ax[0].axvline(0.5, ls="--", color="black", lw=1); ax[0].legend()
ax[0].set(title="Predicted probability: train vs test", xlabel="P(hit)")

dec = pd.DataFrame({"train actual": train_raw.groupby("decade")["target"].mean(),
                    "test predicted": pred_cb.assign(decade=test_raw["decade"]).groupby("decade")["predicted_target"].mean()})
dec.plot.bar(ax=ax[1], color=[C_TRAIN, C_VAL], rot=0)
ax[1].set(title="Hit rate by decade", ylabel="share of hits", ylim=(0, 1))

seen = X_test_full["artist_seen"].values == 1
vals = [p_test_cb[seen].mean(), p_test_cb[~seen].mean()]
ax[2].bar(["artist seen in train", "new artist"], vals, color=[MODEL_COLORS[BEST_CB], "#9AA5B1"])
for i, v in enumerate(vals):
    ax[2].text(i, v, f"{v:.2f}\\n(n={[seen.sum(), (~seen).sum()][i]:,})", ha="center", va="bottom")
ax[2].set(title="Mean predicted P(hit)", ylim=(0, 1))

agree_xgb = ((p_test_xgb >= 0.5) == (p_test_cb >= 0.5)).mean()
ax[3].scatter(p_test_xgb, p_test_cb, s=4, alpha=0.3, color=MODEL_COLORS[BEST_CB])
ax[3].plot([0, 1], [0, 1], ls="--", color="grey")
ax[3].set(title=f"Test: CatBoost vs XGBoost (same label {agree_xgb:.1%})", xlabel="P(hit), XGBoost", ylabel=f"P(hit), {BEST_CB}")
plt.tight_layout(); plt.show()

for other, p in [("XGBoost", p_test_xgb), ("Gradient Boosting", p_test_gb), ("Random Forest", p_test_rf)]:
    print(f"same test label as {other:17s} for {((p >= 0.5) == (p_test_cb >= 0.5)).mean():.1%} of songs "
          f"(corr {np.corrcoef(p, p_test_cb)[0, 1]:.3f})")
print(f"predicted hit share at 0.5: CatBoost {np.mean(p_test_cb >= 0.5):.1%}, XGB {np.mean(p_test_xgb >= 0.5):.1%}, "
      f"GB {np.mean(p_test_gb >= 0.5):.1%}, RF {np.mean(p_test_rf >= 0.5):.1%}")
print(f"mean P(hit): known artists {vals[0]:.3f}, new artists {vals[1]:.3f}")
""")
md("## 6. Conclusions")
code("""
s = summary
print("Tuned CatBoost:", BEST_PARAMS)
print(f"CatBoost + artist: {CAT_VARIANT}, {CAT_PARAMS['iterations']} trees")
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
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else "07_catboost.ipynb")
print(len(cells), "cells")
