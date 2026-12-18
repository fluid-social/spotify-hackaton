"""Build notebooks/08_rf_new_train2.ipynb (fresh RF on the new data/train2.xlsx) from sections 0, 1 and 3 of 02_models.ipynb (run from repo root)."""
import nbformat as nbf

src = nbf.read("notebooks/02_models.ipynb", 4)
keep, cur = [], None
for c in src.cells:
    if c.cell_type == "markdown" and c.source.startswith("## "):
        cur = c.source.split()[1].rstrip(".")
    if cur in {"0", "1", "3"}:
        c = nbf.v4.new_code_cell(c.source) if c.cell_type == "code" else nbf.v4.new_markdown_cell(c.source)
        if c.source.startswith("## 3."):
            c.source = c.source.replace("## 3. Random Forest", "## 2. Random Forest", 1)
        c.source = c.source.replace("../data/train.xlsx", "../data/train2.xlsx").replace("test_size=0.2", "test_size=0.4").replace("60%", "60%").replace("6,000", "6,000").replace("2,000", "4,000").replace("20%", "40%").replace("### 3.", "### 2.").replace("section 6.5", "the model comparison notebook (02_models.ipynb)")
        keep.append(c)

intro = nbf.v4.new_markdown_cell("""# Spotify Hit Prediction: fresh Random Forest on the new `train2.xlsx`

Training, validating and evaluating a **Random Forest** for predicting whether a song reaches the top chart (`target = 1`).
A fresh Random Forest trained from scratch on the **new `train2.xlsx`** (a different sample of 10,000 songs, raw columns only),
with the same pipeline as `03_random_forest.ipynb`: engineered title features and an out-of-fold artist hit rate.

| Step | Data | Purpose |
|---|---|---|
| Train | 60% of `train2.xlsx` (6,000 songs) | Fit the model |
| Validate | 40% of `train2.xlsx` (4,000 songs, stratified) | Track training progress, tune, evaluate |

**Metrics:** ROC AUC (main), accuracy, RMSE (square root of the Brier score), log loss, F1, precision and recall.""")
nb = nbf.v4.new_notebook()
nb.cells = [intro] + keep
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

md = lambda t: nb.cells.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: nb.cells.append(nbf.v4.new_code_cell(t.strip()))
md("""
## 3. Testing the Random Forest on `data/test.xlsx`

`test.xlsx` holds 5,000 songs with the same 19 input columns as the training file but **no `target` column**, so test
accuracy or AUC cannot be computed here; the hackathon scores the predictions. This section:

1. checks that the test file has the expected columns and no missing values,
2. refits the tuned Random Forest on **all 10,000 training songs** (more data than the 6,000-song training split), with
   the artist features rebuilt on the full training set,
3. predicts a hit probability and a 0/1 label for every test song and saves them to `predictions_test_rf_train2.csv`,
4. sanity-checks the predictions against the training data and the validation results.
""")
md("### 3.1 Check the test data")
code("""
expected = [c for c in train_raw.columns if c != "target"]
missing_cols = set(expected) - set(test_raw.columns)
print("test shape:", test_raw.shape)
print("missing columns:", missing_cols or "none")
print("has target column:", "target" in test_raw.columns)
print("missing values:", int(test_raw[expected].isna().sum().sum()))
print("ids overlapping with train:", int(test_raw["id"].isin(train_raw["id"]).sum()))
test_raw.head()
""")
md("""
### 3.2 Refit on the full training set

Same hyperparameters as the final model in section 2.3 (`min_samples_leaf` chosen on validation). The artist hit rate for
training rows is computed out-of-fold, and for test songs from all 10,000 training songs.
""")
code("""
X_full, (X_test_full,) = build_sets(train_raw, [test_raw])
y_full = train_raw["target"].values

t0 = time.time()
rf_test = RandomForestClassifier(n_estimators=400, min_samples_leaf=best_leaf, max_features="sqrt", oob_score=True,
                                 n_jobs=-1, random_state=SEED).fit(X_full, y_full)
print(f"fitted in {time.time() - t0:.1f}s on {X_full.shape[0]:,} songs x {X_full.shape[1]} features")
print(f"out-of-bag AUC on the full training set: {roc_auc_score(y_full, rf_test.oob_decision_function_[:, 1]):.4f}")
print(f"test songs whose artist appears in train: {X_test_full['artist_seen'].mean():.1%}")
""")
md("### 3.3 Predict and save")
code("""
p_test_rf = rf_test.predict_proba(X_test_full)[:, 1]
pred_rf = pd.DataFrame({"id": test_raw["id"], "hit_probability": p_test_rf.round(5),
                        "predicted_target": (p_test_rf >= 0.5).astype(int)})
pred_rf.to_csv("../predictions_test_rf_train2.csv", index=False)
print(f"saved ../predictions_test_rf_train2.csv  ({len(pred_rf):,} rows)")
print(f"predicted hits: {pred_rf.predicted_target.sum():,} ({pred_rf.predicted_target.mean():.1%});"
      f" training hit rate {y_full.mean():.1%}")
pred_rf.head(10)
""")
md("""
### 3.4 Sanity checks on the test predictions

1. **Probability distribution** on test vs the out-of-fold distribution on the training set: a similar shape means the
   model treats test songs like the songs it was validated on.
2. **Predicted hit rate by decade** (test) vs the actual hit rate by decade (train).
3. **Known vs new artists**: average predicted probability for test songs whose artist is or is not in the training data.
4. **Agreement with the validation model** from section 2.3 (trained on 60% of the data): how often both models give the
   same label.
""")
code("""
p_oob = rf_test.oob_decision_function_[:, 1]
fig, ax = plt.subplots(1, 4, figsize=(22, 4.2))
fig.suptitle("Random Forest: test-set prediction checks", fontsize=14, fontweight="bold", y=1.03)

b = np.linspace(0, 1, 41)
ax[0].hist(p_oob, bins=b, density=True, alpha=0.55, color=C_TRAIN, label="train (out-of-bag)")
ax[0].hist(p_test_rf, bins=b, density=True, alpha=0.55, color=C_VAL, label="test")
ax[0].axvline(0.5, ls="--", color="black", lw=1); ax[0].legend()
ax[0].set(title="Predicted probability: train vs test", xlabel="P(hit)")

dec = pd.DataFrame({"train actual": train_raw.groupby("decade")["target"].mean(),
                    "test predicted": pred_rf.assign(decade=test_raw["decade"]).groupby("decade")["predicted_target"].mean()})
dec.plot.bar(ax=ax[1], color=[C_TRAIN, C_VAL], rot=0)
ax[1].set(title="Hit rate by decade", ylabel="share of hits", ylim=(0, 1))

seen = X_test_full["artist_seen"].values == 1
vals = [p_test_rf[seen].mean(), p_test_rf[~seen].mean()]
ax[2].bar(["artist seen in train", "new artist"], vals, color=[MODEL_COLORS["Random Forest"], "#9AA5B1"])
for i, v in enumerate(vals):
    ax[2].text(i, v, f"{v:.2f}\\n(n={[seen.sum(), (~seen).sum()][i]:,})", ha="center", va="bottom")
ax[2].set(title="Mean predicted P(hit)", ylim=(0, 1))

p_val_model = rf_final.predict_proba(X_te)[:, 1]
agree = ((p_val_model >= 0.5) == (p_test_rf >= 0.5)).mean()
ax[3].scatter(p_val_model, p_test_rf, s=4, alpha=0.3, color=MODEL_COLORS["Random Forest"])
ax[3].plot([0, 1], [0, 1], ls="--", color="grey")
ax[3].set(title=f"60% model vs full model (same label {agree:.1%})", xlabel="P(hit), section 2.3 model",
          ylabel="P(hit), full-data model")
plt.tight_layout(); plt.show()

print(f"labels agree between the 60% model and the full-data model: {agree:.1%}")
print(f"mean P(hit): known artists {vals[0]:.3f}, new artists {vals[1]:.3f}")
""")
md("""
**Reading the checks:** if the test histogram has the same shape as the out-of-bag one, the hit rate by decade follows the
training pattern, and the two models mostly agree, the predictions can be trusted to perform close to the validation
scores in section 2.3 (AUC about 0.92, accuracy about 86%). The final scores are only known once the predictions are
submitted.
""")
md("""
## 4. 5-fold cross-validation and comparison with the old data

One validation split can be lucky, so the same Random Forest is scored with stratified 5-fold cross-validation, rebuilding
the artist features inside each fold. The same code is run on the old `train.xlsx` for comparison.
""")
code("""
from sklearn.model_selection import StratifiedKFold
def cv_rf(df, leaf):
    rows = []
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, df["target"])):
        fit, oth = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
        Xa, (Xb,) = build_sets(fit, [oth])
        m = RandomForestClassifier(n_estimators=400, min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1,
                                   random_state=SEED).fit(Xa, fit["target"])
        p = m.predict_proba(Xb)[:, 1]; yb = oth["target"].values
        rows.append({"fold": k + 1, "AUC": roc_auc_score(yb, p), "accuracy": ((p >= .5) == yb).mean(),
                     "RMSE": np.sqrt(((p - yb) ** 2).mean())})
    return pd.DataFrame(rows)

cv_new = cv_rf(train_raw, best_leaf)
cv_old = cv_rf(pd.read_excel("../data/train.xlsx"), best_leaf)
summary = pd.DataFrame({"new train2.xlsx": cv_new.mean().drop("fold"), "old train.xlsx": cv_old.mean().drop("fold")}).round(4)
print(cv_new.round(4).to_string(index=False)); print(); print(summary)
""")

nbf.write(nb, "notebooks/08_rf_new_train2.ipynb")
print(len(nb.cells), "cells")
for c in nb.cells:
    if c.cell_type == "markdown" and c.source.lstrip().startswith("#"): print("  ", c.source.splitlines()[0])
