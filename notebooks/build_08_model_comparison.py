"""Builds notebooks/08_model_comparison.ipynb (then execute with: jupyter nbconvert --to notebook --execute --inplace 08_model_comparison.ipynb).
The conclusions cell is a placeholder here; the committed notebook has it filled in from the executed results."""
import nbformat as nbf, sys
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# Spotify Hit Prediction: four models on a fixed feature list

This notebook trains **Random Forest, sklearn Gradient Boosting, XGBoost and CatBoost** on exactly the 17 features
below and nothing else: no `artist_rate`, no `artist_seen`, no engineered text features, no transforms. It follows the
setup of notebooks 03, 05, 06 and 07 (same 80/20 split, same 5-fold CV folds, same seed, same metrics) and starts
from the hyperparameters tuned there, so the results can be put next to the earlier ones.

| Step | Data | Purpose |
|---|---|---|
| Train | 80% of `train2.xlsx` (8,000 songs) | Re-tune the number of trees (and the RF leaf size) for this feature set |
| Validate | 20% of `train2.xlsx` (2,000 songs, stratified) | Score each tuned model once |
| Cross-validate | all 10,000 songs, 5 folds | The main comparison: mean and per-fold scores |
| Test | `test2.xlsx` (5,000 songs, no labels) | Refit every model on all 10,000 songs and predict |

**Metrics:** ROC AUC (main), accuracy, precision, recall, RMSE (square root of the Brier score), plus log loss and F1.

**Data:** `data/train2.xlsx` and `data/test2.xlsx`, built by `scripts/add_artist_rate.py`. They add `decade_encoded`
(1960 -> 0 ... 2010 -> 5) and `artist_encoded` (ids 1..8045, given to each exact artist name in order of first
appearance, train first). **`artist_encoded` is an arbitrary id:** its numeric order means nothing, so a tree can only
use it by cutting id ranges, and a test artist that never appears in train gets a new id above every training id.
Expect a clearly lower AUC than the earlier models that used the out-of-fold artist hit rate (`artist_rate`).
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
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score, accuracy_score, log_loss, f1_score, precision_score, recall_score,
                             roc_curve, precision_recall_curve)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
SEED = 42
np.random.seed(SEED)
print("catboost", cb.__version__, "| xgboost", xgb.__version__)

MODEL_COLORS = {"Random Forest": "#55A868", "Gradient Boosting": "#1DB954", "XGBoost": "#E1812C",
                "CatBoost": "#C9A227", "CatBoost (artist as category)": "#8C564B"}

train_raw = pd.read_excel("../data/train2.xlsx")
test_raw = pd.read_excel("../data/test2.xlsx")
print("train:", train_raw.shape, " test:", test_raw.shape)
""")
md("""
## 1. Features

Exactly the requested list, used as they are in the file.
""")
code("""
AUDIO = [
    "decade_encoded",
    "artist_encoded",  # new
    "danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections",
]
FEATURES = AUDIO
print(len(FEATURES), "features")
print("missing values in train:", int(train_raw[FEATURES].isna().sum().sum()), "| in test:", int(test_raw[FEATURES].isna().sum().sum()))

max_train_id = train_raw["artist_encoded"].max()
print(f"distinct artists in train: {train_raw.artist_encoded.nunique():,} (ids 1..{max_train_id})")
seen = test_raw["artist_encoded"] <= max_train_id
print(f"test songs whose artist appears in train: {seen.mean():.1%}; the other {1 - seen.mean():.1%} have new ids "
      f"{test_raw.artist_encoded[~seen].min()}..{test_raw.artist_encoded.max()}, above every training id")
train_raw[FEATURES].describe().T.round(3)
""")
md("""
### 1.1 Train / validation split

The same stratified 80/20 split (seed 42) as the other notebooks.
""")
code("""
tr_df, va_df = train_test_split(train_raw, test_size=0.2, stratify=train_raw["target"], random_state=SEED)
X_tr, X_va = tr_df[FEATURES].reset_index(drop=True), va_df[FEATURES].reset_index(drop=True)
y_tr, y_va = tr_df["target"].values, va_df["target"].values
X_te = test_raw[FEATURES]
print(f"train {X_tr.shape}, hit rate {y_tr.mean():.3f} | valid {X_va.shape}, hit rate {y_va.mean():.3f} | test {X_te.shape}")
""")
md("""
### 1.2 Helpers
""")
code("""
METRIC_COLS = ["AUC", "Accuracy", "Precision", "Recall", "RMSE", "LogLoss", "F1"]


def metrics(y, p, thr=0.5):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    yhat = (p >= thr).astype(int)
    return {"AUC": roc_auc_score(y, p), "Accuracy": accuracy_score(y, yhat),
            "Precision": precision_score(y, yhat, zero_division=0), "Recall": recall_score(y, yhat),
            "RMSE": np.sqrt(np.mean((p - y) ** 2)), "LogLoss": log_loss(y, p), "F1": f1_score(y, yhat)}


def logloss_curve(y, P):
    \"\"\"P: (n_trees, n_samples) staged probabilities -> log loss after each tree.\"\"\"
    P = np.clip(P, 1e-6, 1 - 1e-6)
    return -(y * np.log(P) + (1 - y) * np.log(1 - P)).mean(axis=1)
""")
md("""
## 2. Tuning for this feature set

The tree structure settings are taken from the earlier notebooks. Only the **number of trees** (and the Random Forest
leaf size) is re-tuned, because the best stopping point depends on the features:

| Model | Fixed settings (from notebook) | Re-tuned here |
|---|---|---|
| Random Forest | 400 trees, `max_features="sqrt"` (03) | `min_samples_leaf`, on the validation split, as in 03 |
| Gradient Boosting | lr 0.05, 15 leaves, `min_samples_leaf` 100 (05) | trees, by 5-fold CV early stopping inside the 8,000 songs |
| XGBoost | lr 0.05, depth 4, subsample 0.7, `reg_alpha` 0.5, `gamma` 1 (06) | trees, same way |
| CatBoost | lr 0.02, depth 7, `l2_leaf_reg` 3, `rsm` 0.6, Bayesian bagging 0, `random_strength` 0.5 (07) | trees, same way |

The number of trees is the one with the lowest mean inner-CV log loss; the validation songs are not used for it.
""")
code("""
GB_BASE = dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=0.0)          # notebook 05
XGB_BASE = dict(learning_rate=0.05, max_depth=4, min_child_weight=1, subsample=0.7, colsample_bytree=1.0,  # notebook 06
                reg_lambda=0.0, reg_alpha=0.5, gamma=1.0)
CB_BASE = dict(learning_rate=0.02, depth=7, l2_leaf_reg=3.0, bootstrap_type="Bayesian", bagging_temperature=0.0,  # notebook 07
               rsm=0.6, random_strength=0.5)
CB_FIXED = dict(loss_function="Logloss", random_seed=SEED, thread_count=os.cpu_count(), logging_level="Silent",
                allow_writing_files=False)
MAX_TREES = {"Gradient Boosting": 800, "XGBoost": 800, "CatBoost": 1500, "CatBoost (artist as category)": 1500}


def staged_probs(name, X1, y1, X2):
    n = MAX_TREES[name]
    if name == "Gradient Boosting":
        m = HistGradientBoostingClassifier(**GB_BASE, max_iter=n, early_stopping=False, random_state=SEED).fit(X1, y1)
        return np.array([p[:, 1] for p in m.staged_predict_proba(X2)])
    if name == "XGBoost":
        m = xgb.XGBClassifier(**XGB_BASE, n_estimators=n, tree_method="hist", random_state=SEED, n_jobs=-1).fit(X1, y1)
        return np.array([m.predict_proba(X2, iteration_range=(0, k))[:, 1] for k in range(1, n + 1)])
    cat = ["artist_encoded"] if name == "CatBoost (artist as category)" else None
    m = cb.CatBoostClassifier(**CB_BASE, **CB_FIXED, iterations=n, cat_features=cat).fit(X1, y1)
    return np.array(list(m.staged_predict_proba(X2, eval_period=1)))[:, :, 1]


def tune_trees(name, X, y, n_splits=5):
    curves = []
    for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(X, y):
        curves.append(logloss_curve(y[b], staged_probs(name, X.iloc[a], y[a], X.iloc[b])))
    mean = np.mean(curves, axis=0)
    return int(np.argmin(mean)) + 1, mean


X_tr_cat = X_tr.astype({"artist_encoded": int})
TREES, CURVES = {}, {}
t0 = time.time()
for name in ["Gradient Boosting", "XGBoost", "CatBoost", "CatBoost (artist as category)"]:
    TREES[name], CURVES[name] = tune_trees(name, X_tr_cat, y_tr)
    print(f"{name:32s} best trees {TREES[name]:5d}  inner-CV log loss {CURVES[name].min():.4f}  ({time.time() - t0:.0f}s)")

fig, ax = plt.subplots(figsize=(9, 4))
for name, c in CURVES.items():
    ax.plot(np.arange(1, len(c) + 1), c, color=MODEL_COLORS[name], lw=2, label=f"{name} (best {TREES[name]})")
    ax.axvline(TREES[name], color=MODEL_COLORS[name], ls="--", lw=1)
ax.set(title="Inner 5-fold CV log loss vs number of trees (8,000 training songs)", xlabel="trees", ylabel="log loss",
       ylim=(min(c.min() for c in CURVES.values()) - 0.01, 0.62))
ax.legend(); plt.tight_layout(); plt.show()

rows = []
for leaf in [1, 2, 3, 5, 8, 12, 20, 30, 50]:
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1,
                               random_state=SEED).fit(X_tr, y_tr)
    rows.append((leaf, roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])))
best_leaf_rf = max(rows, key=lambda r: r[1])[0]
print("Random Forest validation AUC by min_samples_leaf:", {k: round(v, 4) for k, v in rows}, "-> chosen", best_leaf_rf)
""")
md("""
CatBoost can also be told that `artist_encoded` is a **category** instead of a number. That uses exactly the same 17
columns (no extra feature), but CatBoost then learns its own ordered target statistic per artist instead of cutting
meaningless id ranges. It is reported as a fifth, extra row so the effect of the id's encoding is visible.
""")
code("""
def make_model(name, trees=None, scale=1.0):
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=400, min_samples_leaf=best_leaf_rf, max_features="sqrt", n_jobs=-1,
                                      random_state=SEED)
    n = int(round((trees or TREES[name]) * scale))
    if name == "Gradient Boosting":
        return HistGradientBoostingClassifier(**GB_BASE, max_iter=n, early_stopping=False, random_state=SEED)
    if name == "XGBoost":
        return xgb.XGBClassifier(**XGB_BASE, n_estimators=n, tree_method="hist", random_state=SEED, n_jobs=-1)
    cat = ["artist_encoded"] if name == "CatBoost (artist as category)" else None
    return cb.CatBoostClassifier(**CB_BASE, **CB_FIXED, iterations=n, cat_features=cat)


ORDER = ["Random Forest", "Gradient Boosting", "XGBoost", "CatBoost", "CatBoost (artist as category)"]
MAIN4 = ORDER[:4]
""")
md("""
## 3. Validation (2,000 held-out songs)

Each tuned model is trained on the 8,000 training songs and scored once on the 2,000 validation songs.
""")
code("""
VAL, VAL_PROBS, FITTED = {}, {}, {}
for name in ORDER:
    t0 = time.time(); m = make_model(name).fit(X_tr_cat, y_tr); ft = time.time() - t0
    p_tr, p_va = m.predict_proba(X_tr_cat)[:, 1], m.predict_proba(X_va.astype({"artist_encoded": int}))[:, 1]
    VAL[name] = {**metrics(y_va, p_va), "Train AUC": roc_auc_score(y_tr, p_tr), "Fit time (s)": ft}
    VAL_PROBS[name], FITTED[name] = p_va, m
val_tab = pd.DataFrame(VAL).T.loc[ORDER].astype(float)
display(val_tab[METRIC_COLS + ["Train AUC", "Fit time (s)"]].round(4))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for name in ORDER:
    p = VAL_PROBS[name]
    fpr, tpr, _ = roc_curve(y_va, p)
    ax[0].plot(fpr, tpr, lw=2, color=MODEL_COLORS[name], label=f"{name}: AUC {roc_auc_score(y_va, p):.3f}")
    frac, mp = calibration_curve(y_va, p, n_bins=10, strategy="quantile")
    ax[1].plot(mp, frac, marker="o", color=MODEL_COLORS[name], label=name)
for a in ax: a.plot([0, 1], [0, 1], ls="--", color="grey")
ax[0].legend(loc="lower right", fontsize=8); ax[1].legend(loc="upper left", fontsize=8)
ax[0].set(title="ROC curves (validation)", xlabel="false positive rate", ylabel="true positive rate")
ax[1].set(title="Calibration (validation)", xlabel="predicted probability", ylabel="observed hit rate")
plt.tight_layout(); plt.show()
""")
md("""
### 3.1 What drives each model

Permutation importance on the validation songs: how much the AUC drops when one column is shuffled.
""")
code("""
def perm_importance(model, X, y, n_repeats=5):
    rng = np.random.RandomState(SEED)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for col in X.columns:
        d = []
        for _ in range(n_repeats):
            Xp = X.copy(); Xp[col] = rng.permutation(Xp[col].values)
            d.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        out[col] = np.mean(d)
    return pd.Series(out)


X_va_cat = X_va.astype({"artist_encoded": int})
IMP = pd.DataFrame({name: perm_importance(FITTED[name], X_va_cat, y_va) for name in ORDER})
IMP = IMP.loc[IMP[MAIN4].mean(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(10, 6.5))
IMP.plot.barh(ax=ax, color=[MODEL_COLORS[n] for n in IMP.columns], width=0.85)
ax.set(title="Permutation importance (drop in validation AUC when shuffled)", xlabel="AUC drop")
plt.tight_layout(); plt.show()
display(IMP.loc[::-1].round(4))
""")
md("""
## 4. Five-fold cross-validation on all 10,000 songs

The main comparison. Every model is refit on 5 different splits of all 10,000 songs (the same folds as notebooks 05,
06 and 07), with the tuned settings from section 2. A second pass drops `artist_encoded` to show how much the id adds.
""")
code("""
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train_raw, train_raw["target"]))
X_all = train_raw[FEATURES].astype({"artist_encoded": int}); y_all = train_raw["target"].values


def run_cv(models, cols):
    rows, oof = [], {n: np.zeros(len(X_all)) for n in models}
    for fold, (a, b) in enumerate(FOLDS, 1):
        for name in models:
            t1 = time.time()
            p = make_model(name).fit(X_all.iloc[a][cols], y_all[a]).predict_proba(X_all.iloc[b][cols])[:, 1]
            rows.append({"model": name, "fold": fold, **metrics(y_all[b], p), "Fit time (s)": time.time() - t1})
            oof[name][b] = p
    return pd.DataFrame(rows), oof


t0 = time.time()
cv, OOF = run_cv(ORDER, FEATURES)
print(f"{time.time() - t0:.0f}s")
summary = cv.groupby("model")[METRIC_COLS + ["Fit time (s)"]].agg(["mean", "std"]).loc[ORDER]
display(summary.round(4))
""")
md("### 4.1 Per-fold results")
code("""
per_fold = cv.pivot(index="fold", columns="model", values="AUC")[ORDER]
print("AUC by fold"); display(per_fold.round(4))
for k in ["Accuracy", "Precision", "Recall", "RMSE"]:
    print(k, "by fold"); display(cv.pivot(index="fold", columns="model", values=k)[ORDER].round(4))
best4 = per_fold[MAIN4].mean().idxmax()
for other in MAIN4:
    if other != best4:
        d = per_fold[best4] - per_fold[other]
        print(f"{best4} - {other}: mean {d.mean():+.4f}, better in {(d > 0).sum()} of 5 folds")
""")
md("### 4.2 Comparison table and chart")
code("""
cmp = cv.groupby("model")[["AUC", "Accuracy", "Precision", "Recall", "RMSE"]].mean().loc[ORDER]
cmp["AUC std"] = cv.groupby("model")["AUC"].std().loc[ORDER]
display(cmp.round(4).style.highlight_max(subset=["AUC", "Accuracy", "Precision", "Recall"], color="#d4f4dd", axis=0)
        .highlight_min(subset=["RMSE"], color="#d4f4dd", axis=0).format("{:.4f}"))

fig, ax = plt.subplots(1, 5, figsize=(25, 4.6))
short = {"Random Forest": "RF", "Gradient Boosting": "GB", "XGBoost": "XGB", "CatBoost": "CB",
         "CatBoost (artist as category)": "CB cat"}
for a, k in zip(ax, ["AUC", "Accuracy", "Precision", "Recall", "RMSE"]):
    m = cv.groupby("model")[k].mean().loc[ORDER]; s = cv.groupby("model")[k].std().loc[ORDER]
    a.bar([short[n] for n in ORDER], m.values, yerr=s.values, capsize=4, color=[MODEL_COLORS[n] for n in ORDER])
    for i, v in enumerate(m.values):
        a.text(i, v + s.values[i] + 0.002, f"{v:.3f}", ha="center", fontsize=9)
    lo, hi = (m - s).min(), (m + s).max()
    a.set(title=f"5-fold CV {k}" + (" (lower is better)" if k == "RMSE" else ""), ylim=(lo - 0.03, hi + 0.02))
plt.tight_layout(); plt.show()
""")
md("""
### 4.3 How much does `artist_encoded` add?

The same CV with `artist_encoded` removed (16 features), for the four main models.
""")
code("""
NO_ARTIST = [c for c in FEATURES if c != "artist_encoded"]
cv_na, _ = run_cv(MAIN4, NO_ARTIST)
abl = pd.DataFrame({"AUC with artist_encoded": cv.groupby("model")["AUC"].mean().loc[MAIN4],
                    "AUC without": cv_na.groupby("model")["AUC"].mean().loc[MAIN4]})
abl["gain from artist_encoded"] = abl.iloc[:, 0] - abl.iloc[:, 1]
display(abl.round(4))
""")
md("""
### 4.4 Next to the earlier best results

The earlier notebooks used engineered features plus the **out-of-fold artist hit rate** (`artist_rate`, `artist_seen`),
or CatBoost's native handling of the raw artist name. Same folds, same metric (5-fold CV AUC).
""")
code("""
EARLIER = {"Random Forest": 0.911, "Gradient Boosting": 0.913, "XGBoost": 0.913, "CatBoost": 0.915,
           "CatBoost (artist as category)": 0.916}   # last one: notebook 07, raw artist name as native category
ctx = pd.DataFrame({"earlier best (artist_rate / engineered)": pd.Series(EARLIER),
                    "this notebook (17 listed features)": cmp["AUC"]}).loc[ORDER]
ctx["difference"] = ctx.iloc[:, 1] - ctx.iloc[:, 0]
display(ctx.round(4))

fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(ORDER)); w = 0.38
ax.bar(x - w / 2, ctx.iloc[:, 0], w, color="#B0B7C3", label="earlier best")
ax.bar(x + w / 2, ctx.iloc[:, 1], w, color=[MODEL_COLORS[n] for n in ORDER], label="this notebook")
for i in range(len(ORDER)):
    ax.text(i - w / 2, ctx.iloc[i, 0] + 0.003, f"{ctx.iloc[i, 0]:.3f}", ha="center", fontsize=9)
    ax.text(i + w / 2, ctx.iloc[i, 1] + 0.003, f"{ctx.iloc[i, 1]:.3f}", ha="center", fontsize=9)
ax.set_xticks(x, [short[n] for n in ORDER]); ax.set(ylim=(0.75, 0.94), ylabel="5-fold CV AUC",
                                                     title="5-fold CV AUC: earlier best vs this feature list")
ax.legend(loc="lower right"); plt.tight_layout(); plt.show()
""")
md("""
## 5. A note on the decision threshold

All scores above call a song a hit when P(hit) >= 0.5. The threshold is a business choice: a higher one flags fewer
songs but is right more often (higher precision, lower recall). The table below uses the out-of-fold CV predictions
for each model and shows the accuracy-maximising threshold and the lowest threshold that reaches 85% precision.
Thresholds read off the same predictions they are scored on are slightly optimistic; treat them as a guide.
""")
code("""
def thr_row(name, y, p):
    grid = np.round(np.arange(0.20, 0.91, 0.01), 2)
    acc = [accuracy_score(y, (p >= t).astype(int)) for t in grid]
    prec = np.array([precision_score(y, (p >= t).astype(int), zero_division=0) for t in grid])
    t_acc = grid[int(np.argmax(acc))]
    ok = grid[prec >= 0.85]; t85 = ok.min() if len(ok) else np.nan
    r = {"model": name, "acc @0.5": accuracy_score(y, (p >= 0.5).astype(int)),
         "precision @0.5": precision_score(y, (p >= 0.5).astype(int)), "recall @0.5": recall_score(y, (p >= 0.5).astype(int)),
         "max-accuracy threshold": t_acc, "accuracy there": max(acc), "threshold for 85% precision": t85}
    if not np.isnan(t85):
        yh = (p >= t85).astype(int)
        r.update({"recall there": recall_score(y, yh), "accuracy at 85% precision": accuracy_score(y, yh)})
    return r


thr_tab = pd.DataFrame([thr_row(n, y_all, OOF[n]) for n in ORDER]).set_index("model")
display(thr_tab.round(3))
""")
md("""
## 6. Test predictions

Every model is refit on **all 10,000 training songs** with the number of boosting trees scaled up by 25% (it sees 25%
more data than in tuning; same rule as notebooks 05-07) and predicts the 5,000 test songs. One file per model in the
main Hackathon folder, same columns as before: `id`, `hit_probability`, `predicted_target` (at 0.5) and
`predicted_target_tuned` (at the model's accuracy-maximising threshold from section 5).
""")
code("""
FILES = {"Random Forest": "predictions_test_08_rf.csv", "Gradient Boosting": "predictions_test_08_gb.csv",
         "XGBoost": "predictions_test_08_xgb.csv", "CatBoost": "predictions_test_08_catboost.csv",
         "CatBoost (artist as category)": "predictions_test_08_catboost_artistcat.csv"}
X_test = test_raw[FEATURES].astype({"artist_encoded": int})
TEST_P = {}
for name in ORDER:
    m = make_model(name, scale=len(X_all) / len(X_tr)).fit(X_all, y_all)
    p = m.predict_proba(X_test)[:, 1]; TEST_P[name] = p
    t = float(thr_tab.loc[name, "max-accuracy threshold"])
    out = pd.DataFrame({"id": test_raw["id"], "hit_probability": p.round(5), "predicted_target": (p >= 0.5).astype(int),
                        "predicted_target_tuned": (p >= t).astype(int)})
    out.to_csv("../" + FILES[name], index=False)
    print(f"{name:32s} -> ../{FILES[name]}  hits at 0.5: {out.predicted_target.mean():.1%}, at {t}: {out.predicted_target_tuned.mean():.1%}")
print(f"training hit rate {y_all.mean():.1%}")
print("correlation of test probabilities between models:")
display(pd.DataFrame(TEST_P).corr().round(3))
""")
md("""
## 7. Conclusions

CONCLUSIONS_PLACEHOLDER
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else "08_model_comparison.ipynb")
