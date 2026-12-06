"""Build notebooks/04_rf_averaged_features.ipynb (run from repo root).
Reuses sections 0 and 1 (setup, features, split, helpers) of 03_random_forest.ipynb, then trains a fresh Random Forest
where each group of highly correlated features is replaced by one averaged feature."""
import nbformat as nbf

src = nbf.read("notebooks/03_random_forest.ipynb", 4)
keep, cur = [], None
for c in src.cells:
    if c.cell_type == "markdown" and c.source.startswith("## "):
        cur = c.source.split()[1].rstrip(".")
    if cur in {"0", "1"}:
        keep.append(nbf.v4.new_code_cell(c.source) if c.cell_type == "code" else nbf.v4.new_markdown_cell(c.source))

nb = nbf.v4.new_notebook()
cells = nb.cells
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip()))

md("""
# Spotify Hit Prediction: Random Forest with Averaged Correlated Features

The correlation matrix of the training data shows groups of audio features that carry almost the same information
(e.g. energy and loudness, duration and sections). This notebook:

1. finds every group of features whose pairwise |correlation| is at least **0.7**,
2. replaces each group by **one averaged feature** (the mean of the group's standardised values, with signs aligned),
3. trains a **fresh Random Forest** on the uncorrelated features plus the averaged features,
4. compares it with the original Random Forest (all features) on the same validation split and with 5-fold
   cross-validation, and
5. predicts `data/test.xlsx`.

Sections 0 and 1 (setup, feature engineering, train/validation split and evaluation helpers) are the same as in
`03_random_forest.ipynb`.
""")
cells.extend(keep)

# ---------------------------------------------------------------- section 2
md("""
## 2. Correlated feature groups

### 2.1 Correlation matrix

Pearson correlation between the numeric columns of the training split (the same matrix as in the EDA notebook).
""")
code("""
CORR_COLS = ["decade", "danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",
             "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
corr = tr_df[CORR_COLS].corr()

fig, ax = plt.subplots(figsize=(12, 9.5))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            annot_kws={"size": 8}, ax=ax, cbar_kws={"shrink": .7})
ax.set_title("Correlation matrix (training split)")
plt.tight_layout(); plt.show()
""")
md("""
### 2.2 Finding the groups

Two features are linked when |r| ≥ `THRESHOLD`. A group is every set of features connected by such links (so if A–B
and B–C are linked, A, B and C form one group even if A–C is a little weaker).

**Why 0.7?** It is the usual cut-off for "strongly correlated". The next-strongest pair, danceability–valence
(r ≈ 0.53), is only moderately correlated and the two features carry different information, so it stays separate.
Change `THRESHOLD` to try other cut-offs.
""")
code("""
THRESHOLD = 0.7

pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(CORR_COLS) for b in CORR_COLS[i + 1:]
         if abs(corr.loc[a, b]) >= THRESHOLD]
display(pd.DataFrame(pairs, columns=["feature A", "feature B", "r"]).round(3))

# connected components of the "highly correlated" graph
parent = {c: c for c in CORR_COLS}
def find(c):
    while parent[c] != c:
        c = parent[c]
    return c
for a, b, _ in pairs:
    parent[find(a)] = find(b)
groups = {}
for c in CORR_COLS:
    groups.setdefault(find(c), []).append(c)
GROUPS = [g for g in groups.values() if len(g) > 1]

# the modelling features use log(duration) instead of raw duration_ms
TO_MODEL = {"duration_ms": "log_duration"}
for g in GROUPS:
    print("group:", g, "-> model features", [TO_MODEL.get(c, c) for c in g])
""")
md("""
### 2.3 Building the averaged features

Features in a group are on different scales (loudness in dB, energy 0–1, sections a count), and some are negatively
correlated (acousticness falls as energy rises). Averaging raw values would be meaningless, so for each group:

1. **Standardise** each feature to mean 0 and standard deviation 1, using the mean and std of the **training split
   only** (no information from validation or test leaks in).
2. **Align signs**: a feature negatively correlated with the group's first feature is multiplied by −1, so all members
   point in the same direction before averaging. For example, *−acousticness* points the same way as energy.
3. **Average** the aligned values: one number per song that summarises the whole group.
4. Skewed count features (`sections`) are log-transformed first so a few extreme songs do not dominate.

The original features of each group are then dropped.
""")
code("""
def group_spec(group):
    lead = group[0]
    return [(TO_MODEL.get(c, c), 1.0 if corr.loc[lead, c] >= 0 else -1.0) for c in group]

SPECS = {}
for g in GROUPS:
    name = "avg_" + "_".join(TO_MODEL.get(c, c).replace("log_", "") for c in g)
    SPECS[name] = group_spec(g)
LOG1P = {"sections"}   # skewed counts are log-transformed before standardising


def _prep(X, col):
    return np.log1p(X[col]) if col in LOG1P else X[col]


def fit_averager(X_fit):
    \"\"\"Means and stds of every grouped feature, learned on the fitting rows only.\"\"\"
    return {col: (_prep(X_fit, col).mean(), _prep(X_fit, col).std())
            for spec in SPECS.values() for col, _ in spec}


def apply_averager(X, stats):
    X = X.copy()
    for name, spec in SPECS.items():
        z = [sign * (_prep(X, col) - stats[col][0]) / stats[col][1] for col, sign in spec]
        X[name] = np.mean(z, axis=0)
    return X.drop(columns=[col for spec in SPECS.values() for col, _ in spec])


for name, spec in SPECS.items():
    print(f"{name} = mean(" + ", ".join(f"{'-' if s < 0 else '+'}z({c}{', log1p' if c in LOG1P else ''})" for c, s in spec) + ")")

stats_tr = fit_averager(X_tr)
Xa_tr, Xa_va, Xa_te = (apply_averager(X, stats_tr) for X in (X_tr, X_va, X_te))
FEATURES_AVG = list(Xa_tr.columns)
print(f"\\nfeatures: {X_tr.shape[1]} original -> {Xa_tr.shape[1]} with averaged groups")
print("dropped:", sorted(set(X_tr.columns) - set(Xa_tr.columns)))
print("added:  ", sorted(set(Xa_tr.columns) - set(X_tr.columns)))
""")
md("""
### 2.4 Checking the averaged features

Left: each averaged feature should correlate strongly with every member of its group, which shows it summarises
the group well. Right: hit rate by decile of each averaged feature, to see what signal survives the averaging.
""")
code("""
fig, ax = plt.subplots(1, 1 + len(SPECS), figsize=(6 + 6 * len(SPECS), 4.3))
rows = []
for name, spec in SPECS.items():
    for col, sign in spec:
        rows.append({"averaged feature": name, "member": col,
                     "r with member": np.corrcoef(Xa_tr[name], _prep(X_tr, col))[0, 1]})
chk = pd.DataFrame(rows)
sns.barplot(data=chk, y="member", x="r with member", hue="averaged feature", ax=ax[0], dodge=False)
ax[0].axvline(0, color="black", lw=0.8); ax[0].set_xlim(-1, 1); ax[0].set_title("Correlation with group members")
ax[0].legend(fontsize=8, loc="lower left")
for a, name in zip(ax[1:], SPECS):
    g = pd.Series(y_tr).groupby(pd.qcut(Xa_tr[name], 10, duplicates="drop"), observed=True).mean()
    a.plot(range(1, len(g) + 1), g.values, marker="o", color=MODEL_COLORS["Random Forest"], lw=2)
    a.axhline(y_tr.mean(), ls="--", color="grey"); a.set_ylim(0, 1)
    a.set(title=f"Hit rate by decile of {name}", xlabel="decile (low -> high)", ylabel="share of hits")
plt.tight_layout(); plt.show()
display(chk.round(3))
print("correlation of the new feature set (max |r| between different features):",
      round((Xa_tr.corr().abs() - np.eye(Xa_tr.shape[1])).max().max(), 3))
""")

# ---------------------------------------------------------------- section 3: fresh RF
md("""
## 3. Fresh Random Forest on the averaged feature set

A brand-new forest, trained and tuned from scratch on the new feature set with the same procedure as in
`03_random_forest.ipynb`.

### 3.1 Training progress (trees added one batch at a time)
""")
code("""
rf_avg = RandomForestClassifier(n_estimators=10, min_samples_leaf=3, max_features="sqrt", oob_score=True,
                                warm_start=True, n_jobs=-1, random_state=SEED)
rows, oob_avg = [], []
for n in [10, 25, 50, 75, 100, 150, 200, 300, 400, 500]:
    rf_avg.set_params(n_estimators=n).fit(Xa_tr, y_tr)
    rows.append(progress_row(n, rf_avg.predict_proba(Xa_tr)[:, 1], rf_avg.predict_proba(Xa_va)[:, 1]))
    oob_avg.append(roc_auc_score(y_tr, rf_avg.oob_decision_function_[:, 1]))
hist_avg = pd.DataFrame(rows)
plot_progress(hist_avg, "number of trees", "Random Forest (averaged features): training progress")

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(hist_avg.x, hist_avg.val_auc, marker="o", color=C_VAL, label="validation AUC")
ax.plot(hist_avg.x, oob_avg, marker="s", color="#55A868", label="out-of-bag AUC")
ax.set(title="Validation vs out-of-bag AUC", xlabel="number of trees"); ax.legend()
plt.tight_layout(); plt.show()
""")
md("### 3.2 Tuning the minimum leaf size")
code("""
rows = []
for leaf in [1, 2, 3, 5, 8, 12, 20, 30, 50]:
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1,
                               random_state=SEED).fit(Xa_tr, y_tr)
    rows.append(progress_row(leaf, m.predict_proba(Xa_tr)[:, 1], m.predict_proba(Xa_va)[:, 1]))
hist_leaf_avg = pd.DataFrame(rows)
best_leaf_avg = int(hist_leaf_avg.loc[hist_leaf_avg.val_auc.idxmax(), "x"])
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a, k, lab in [(ax[0], "auc", "ROC AUC"), (ax[1], "rmse", "RMSE")]:
    a.plot(hist_leaf_avg.x, hist_leaf_avg[f"train_{k}"], marker="o", color=C_TRAIN, label="train")
    a.plot(hist_leaf_avg.x, hist_leaf_avg[f"val_{k}"], marker="o", color=C_VAL, label="validation")
    a.axvline(best_leaf_avg, ls="--", color="black", lw=1, label=f"best = {best_leaf_avg}")
    a.set(title=f"{lab} vs min_samples_leaf", xlabel="min_samples_leaf"); a.legend()
plt.tight_layout(); plt.show()
print("best min_samples_leaf:", best_leaf_avg)
""")
md("### 3.3 Final model and validation results")
code("""
MODEL_COLORS["RF averaged"] = "#2A9D8F"
t0 = time.time()
rf_avg_final = RandomForestClassifier(n_estimators=400, min_samples_leaf=best_leaf_avg, max_features="sqrt",
                                      n_jobs=-1, random_state=SEED).fit(Xa_tr, y_tr)
fit_avg = time.time() - t0
p_tr_avg, p_va_avg = rf_avg_final.predict_proba(Xa_tr)[:, 1], rf_avg_final.predict_proba(Xa_va)[:, 1]
report("RF averaged", rf_avg_final, p_tr_avg, p_va_avg, fit_avg)
evaluation_dashboard("RF averaged", p_va_avg)
""")
md("### 3.4 Feature importance")
code("imp_avg = plot_importance('RF averaged', rf_avg_final, Xa_va, y_va, top=20)")

# ---------------------------------------------------------------- section 4: comparison
md("""
## 4. Comparison with the original Random Forest

### 4.1 Same validation split

The original forest uses all 21 features with its own tuned leaf size (same procedure as `03_random_forest.ipynb`).
Both forests are trained on the same 8,000 songs and scored on the same 2,000.
""")
code("""
rows = []
for leaf in [1, 2, 3, 5, 8, 12, 20, 30, 50]:
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1,
                               random_state=SEED).fit(X_tr, y_tr)
    rows.append((leaf, roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])))
best_leaf_orig = max(rows, key=lambda r: r[1])[0]

t0 = time.time()
rf_orig = RandomForestClassifier(n_estimators=400, min_samples_leaf=best_leaf_orig, max_features="sqrt",
                                 n_jobs=-1, random_state=SEED).fit(X_tr, y_tr)
fit_orig = time.time() - t0
w = RandomForestClassifier(n_estimators=10, min_samples_leaf=3, max_features="sqrt", warm_start=True, n_jobs=-1,
                           random_state=SEED)
hist_rf = pd.DataFrame([{"x": n, "val_auc": roc_auc_score(y_va, w.set_params(n_estimators=n).fit(X_tr, y_tr).predict_proba(X_va)[:, 1])}
                        for n in [10, 25, 50, 75, 100, 150, 200, 300, 400, 500]])
p_tr_orig, p_va_orig = rf_orig.predict_proba(X_tr)[:, 1], rf_orig.predict_proba(X_va)[:, 1]
report("Random Forest", rf_orig, p_tr_orig, p_va_orig, fit_orig)

cmp = pd.DataFrame(RESULTS).T.loc[["Random Forest", "RF averaged"]].astype(float)
cmp.index = [f"Original ({X_tr.shape[1]} features)", f"Averaged ({Xa_tr.shape[1]} features)"]
display(cmp[["AUC", "Accuracy", "RMSE", "LogLoss", "F1", "Train AUC", "Fit time (s)"]].round(4))

fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for name, p, lab in [("Random Forest", p_va_orig, cmp.index[0]), ("RF averaged", p_va_avg, cmp.index[1])]:
    fpr, tpr, _ = roc_curve(y_va, p)
    ax[0].plot(fpr, tpr, lw=2, color=MODEL_COLORS[name], label=f"{lab}: AUC {roc_auc_score(y_va, p):.3f}")
    ax[1].plot(hist_rf.x if name == "Random Forest" else hist_avg.x,
               (hist_rf if name == "Random Forest" else hist_avg).val_auc, marker="o", color=MODEL_COLORS[name], label=lab)
ax[0].plot([0, 1], [0, 1], ls="--", color="grey"); ax[0].legend(loc="lower right")
ax[0].set(title="ROC curves (validation)", xlabel="false positive rate", ylabel="true positive rate")
ax[1].set(title="Validation AUC vs number of trees", xlabel="trees"); ax[1].legend()
ax[2].scatter(p_va_orig, p_va_avg, s=5, alpha=0.4, color=MODEL_COLORS["RF averaged"])
ax[2].plot([0, 1], [0, 1], ls="--", color="grey")
agree = ((p_va_orig >= 0.5) == (p_va_avg >= 0.5)).mean()
ax[2].set(title=f"Predicted P(hit) per song (same label {agree:.1%})", xlabel="original RF", ylabel="averaged RF")
plt.tight_layout(); plt.show()
""")
md("""
### 4.2 Five-fold cross-validation

A 2,000-song validation set can favour either model by chance. Both forests are refit on 5 different splits of all
10,000 songs. Inside every fold the artist encoding **and** the averaging statistics (means and stds) are re-learned
on that fold's training rows only.
""")
code("""
cv_rows = []
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
for fold, (a, b) in enumerate(skf.split(train_raw, train_raw["target"]), 1):
    f_tr, f_va = train_raw.iloc[a].reset_index(drop=True), train_raw.iloc[b].reset_index(drop=True)
    Xf_tr, (Xf_va,) = build_sets(f_tr, [f_va])
    st = fit_averager(Xf_tr)
    for name, (A, B, leaf) in {"Original": (Xf_tr, Xf_va, best_leaf_orig),
                               "Averaged": (apply_averager(Xf_tr, st), apply_averager(Xf_va, st), best_leaf_avg)}.items():
        m = RandomForestClassifier(n_estimators=400, min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1,
                                   random_state=SEED).fit(A, f_tr["target"])
        cv_rows.append({"model": name, "fold": fold, **metrics(f_va["target"].values, m.predict_proba(B)[:, 1])})
cv = pd.DataFrame(cv_rows)
summary = cv.groupby("model")[["AUC", "Accuracy", "RMSE", "LogLoss", "F1"]].agg(["mean", "std"]).round(4)
display(summary)

wide = cv.pivot(index="fold", columns="model", values="AUC")
diff = wide["Averaged"] - wide["Original"]
print(f"AUC difference (averaged - original) per fold: {np.round(diff.values, 4)}")
print(f"mean difference {diff.mean():+.4f}, averaged model better in {(diff > 0).sum()} of 5 folds")

fig, ax = plt.subplots(1, 3, figsize=(18, 4.3))
for a, k in zip(ax, ["AUC", "Accuracy", "RMSE"]):
    w = cv.pivot(index="fold", columns="model", values=k)
    for f in w.index:
        a.plot(["Original", "Averaged"], w.loc[f, ["Original", "Averaged"]], marker="o", color="grey", alpha=0.5)
    a.plot(["Original", "Averaged"], w[["Original", "Averaged"]].mean(), marker="D", color="black", lw=2.5, label="mean")
    a.set_title(f"5-fold CV {k} (lines = same fold)"); a.legend()
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------- section 5: test
md("""
## 5. Testing on `data/test.xlsx`

The averaged-feature forest is refit on all 10,000 training songs (artist encoding and averaging statistics learned on
the full training set) and used to predict the 5,000 test songs. `test.xlsx` has no labels, so the predictions are saved
for submission and compared with the original forest's predictions.
""")
code("""
X_full, (X_test_full,) = build_sets(train_raw, [test_raw])
st_full = fit_averager(X_full)
Xa_full, Xa_test_full = apply_averager(X_full, st_full), apply_averager(X_test_full, st_full)
y_full = train_raw["target"].values

rf_avg_test = RandomForestClassifier(n_estimators=400, min_samples_leaf=best_leaf_avg, max_features="sqrt",
                                     oob_score=True, n_jobs=-1, random_state=SEED).fit(Xa_full, y_full)
rf_orig_test = RandomForestClassifier(n_estimators=400, min_samples_leaf=best_leaf_orig, max_features="sqrt",
                                      oob_score=True, n_jobs=-1, random_state=SEED).fit(X_full, y_full)
p_test_avg = rf_avg_test.predict_proba(Xa_test_full)[:, 1]
p_test_orig = rf_orig_test.predict_proba(X_test_full)[:, 1]
print(f"out-of-bag AUC on all training songs: averaged {roc_auc_score(y_full, rf_avg_test.oob_decision_function_[:, 1]):.4f}"
      f" | original {roc_auc_score(y_full, rf_orig_test.oob_decision_function_[:, 1]):.4f}")

pred_avg = pd.DataFrame({"id": test_raw["id"], "hit_probability": p_test_avg.round(5),
                         "predicted_target": (p_test_avg >= 0.5).astype(int)})
pred_avg.to_csv("../predictions_test_rf_averaged.csv", index=False)
print(f"saved ../predictions_test_rf_averaged.csv ({len(pred_avg):,} rows), predicted hits {pred_avg.predicted_target.mean():.1%}")
agree_t = ((p_test_avg >= 0.5) == (p_test_orig >= 0.5)).mean()
print(f"test labels identical to the original forest for {agree_t:.1%} of songs")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
b = np.linspace(0, 1, 41)
ax[0].hist(p_test_orig, bins=b, alpha=0.55, color=MODEL_COLORS["Random Forest"], label="original RF")
ax[0].hist(p_test_avg, bins=b, alpha=0.55, color=MODEL_COLORS["RF averaged"], label="averaged RF")
ax[0].axvline(0.5, ls="--", color="black", lw=1); ax[0].legend()
ax[0].set(title="Test-set predicted probabilities", xlabel="P(hit)", ylabel="songs")
ax[1].scatter(p_test_orig, p_test_avg, s=4, alpha=0.3, color=MODEL_COLORS["RF averaged"])
ax[1].plot([0, 1], [0, 1], ls="--", color="grey")
ax[1].set(title=f"Test predictions: same label for {agree_t:.1%}", xlabel="original RF", ylabel="averaged RF")
plt.tight_layout(); plt.show()
pred_avg.head()
""")
md("""
## 6. Does normalising the features help the Random Forest?

Both forests above use the features on their original scales (dB, BPM, 0–1 scores, counts). Here the original forest
is retrained on the same split after **standardisation** (mean 0, std 1) and after **min-max scaling** (0 to 1), with
the scalers fitted on the training rows only.

A tree splits on thresholds ("is loudness below −8 dB?"). Scaling changes the values but not their order, so each split
should send the same songs the same way and the results should be (almost) identical.
""")
code("""
from sklearn.preprocessing import MinMaxScaler
norm_rows = []
for label, scaler in [("No scaling (original)", None), ("Standardised", StandardScaler()), ("Min-max (0-1)", MinMaxScaler())]:
    A, B = (X_tr.values, X_va.values) if scaler is None else (scaler.fit(X_tr).transform(X_tr), scaler.transform(X_va))
    m = RandomForestClassifier(n_estimators=400, min_samples_leaf=best_leaf_orig, max_features="sqrt", n_jobs=-1,
                               random_state=SEED).fit(A, y_tr)
    p = m.predict_proba(B)[:, 1]
    norm_rows.append({"scaling": label, **metrics(y_va, p), "p": p})
p_ref = norm_rows[0]["p"]
norm = pd.DataFrame([{k: v for k, v in r.items() if k != "p"} | {
    "max |prob diff| vs original": np.abs(r["p"] - p_ref).max(),
    "same label as original": ((r["p"] >= 0.5) == (p_ref >= 0.5)).mean()} for r in norm_rows]).set_index("scaling")
display(norm[["AUC", "Accuracy", "RMSE", "LogLoss", "max |prob diff| vs original", "same label as original"]].round(4))

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(norm.index, norm["AUC"], color=["#55A868", "#4C72B0", "#DD8452"])
for i, v in enumerate(norm["AUC"]):
    ax[0].text(i, v, f"{v:.4f}", ha="center", va="bottom")
ax[0].set_ylim(norm["AUC"].min() - 0.01, norm["AUC"].max() + 0.005); ax[0].set_title("Validation AUC by scaling")
ax[1].scatter(p_ref, norm_rows[1]["p"], s=5, alpha=0.4, color="#4C72B0")
ax[1].plot([0, 1], [0, 1], ls="--", color="grey")
ax[1].set(title="Predicted P(hit): unscaled vs standardised", xlabel="unscaled", ylabel="standardised")
plt.tight_layout(); plt.show()
""")
md("""
**Result:** AUC and accuracy are unchanged to three decimals and almost every song gets the same label. The small
differences come from floating-point ties at split thresholds, not from a real effect. **Normalisation does not help
a Random Forest** (or gradient boosting). It does matter for models that compare feature magnitudes, such as logistic
regression and the MLP in `02_models.ipynb`, which already standardise their inputs, and for averaging features as in
section 2.3.

## 7. Summary of all Random Forest results
""")
code("""
summary_all = pd.DataFrame({
    "Original RF": {"features": X_tr.shape[1], "n_estimators": 400, "min_samples_leaf": best_leaf_orig,
                    "validation AUC": RESULTS["Random Forest"]["AUC"], "validation accuracy": RESULTS["Random Forest"]["Accuracy"],
                    "train AUC": RESULTS["Random Forest"]["Train AUC"],
                    "5-fold CV AUC": summary.loc["Original", ("AUC", "mean")], "5-fold CV accuracy": summary.loc["Original", ("Accuracy", "mean")],
                    "5-fold CV RMSE": summary.loc["Original", ("RMSE", "mean")],
                    "test predicted hit share": (p_test_orig >= 0.5).mean()},
    "Averaged RF": {"features": Xa_tr.shape[1], "n_estimators": 400, "min_samples_leaf": best_leaf_avg,
                    "validation AUC": RESULTS["RF averaged"]["AUC"], "validation accuracy": RESULTS["RF averaged"]["Accuracy"],
                    "train AUC": RESULTS["RF averaged"]["Train AUC"],
                    "5-fold CV AUC": summary.loc["Averaged", ("AUC", "mean")], "5-fold CV accuracy": summary.loc["Averaged", ("Accuracy", "mean")],
                    "5-fold CV RMSE": summary.loc["Averaged", ("RMSE", "mean")],
                    "test predicted hit share": (p_test_avg >= 0.5).mean()},
    "Original RF, standardised": {"features": X_tr.shape[1], "n_estimators": 400, "min_samples_leaf": best_leaf_orig,
                    "validation AUC": norm.loc["Standardised", "AUC"], "validation accuracy": norm.loc["Standardised", "Accuracy"]},
})
summary_all.round(4)
""")
md("## 8. Conclusions")
code("""
s = summary
print(f"Features: {X_tr.shape[1]} -> {Xa_tr.shape[1]}  (groups averaged: {', '.join(SPECS)})")
for m in ["Original", "Averaged"]:
    print(f"  {m:9s} 5-fold CV AUC {s.loc[m, ('AUC', 'mean')]:.4f} ± {s.loc[m, ('AUC', 'std')]:.4f} | "
          f"accuracy {s.loc[m, ('Accuracy', 'mean')]:.3f} | RMSE {s.loc[m, ('RMSE', 'mean')]:.4f}")
print(f"  mean AUC difference (averaged - original): {diff.mean():+.4f}, fold-to-fold std of AUC ~{s[('AUC', 'std')].mean():.4f}")
""")
md("""
**How to read the result:** if the mean AUC difference is smaller than the fold-to-fold spread, the two forests perform
the same: averaging the correlated groups makes the model **simpler** (fewer features, one interpretable "intensity"
score and one "length" score) **without losing accuracy**. Random forests are not hurt much by correlated features to
begin with, because each split only uses one feature at a time; the main benefits of averaging are fewer inputs, more
stable feature importances (importance is no longer split across near-duplicates) and an easier story to explain.
""")

nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/04_rf_averaged_features.ipynb")
print(len(nb.cells), "cells")
