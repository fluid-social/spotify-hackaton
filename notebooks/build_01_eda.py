"""Generate notebooks/01_eda.ipynb (run from repo root)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Spotify Hit Prediction: Exploratory Data Analysis

**Goal of the hackathon:** predict whether a song made the top chart (`target = 1`) or not (`target = 0`).

This notebook explores `data/train.xlsx` (10,000 labelled songs) and `data/test.xlsx` (5,000 unlabelled songs).
For every column it shows:

* **What the column is** (a short data dictionary entry),
* **Distribution** in train vs test,
* **Missing values and outliers**,
* **Relationship with the target** (train only),
* **Observations** that matter for modelling.

It ends with multivariate views (correlations, decade trends), a train vs test drift table, and a list of key takeaways.
""")

md("## 1. Setup and data loading")
code("""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp, mannwhitneyu, chi2_contingency

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

# Consistent colours across the notebook
C_TRAIN, C_TEST = "#4C72B0", "#DD8452"      # train vs test
C_MISS, C_HIT = "#9AA5B1", "#1DB954"         # target 0 vs target 1 (Spotify green for hits)
PAL_TARGET = {0: C_MISS, 1: C_HIT}

train = pd.read_excel("../data/train.xlsx")
test = pd.read_excel("../data/test.xlsx")
print("train:", train.shape, " test:", test.shape)
""")
code("train.head()")
code("test.head()")

md("""
## 2. Dataset overview

### 2.1 Data dictionary

The columns follow the Spotify Web API audio features plus a few chart-related fields.

| Column | Type | Description |
|---|---|---|
| `id` | identifier | Row identifier. |
| `track` | text | Song title. **Masked in test** (letters replaced by `*`, but length, spaces and punctuation are kept). |
| `artist` | text / high-cardinality categorical | Performing artist(s). |
| `decade` | ordinal categorical | Decade of release: 1960 to 2010. |
| `danceability` | numeric 0–1 | How suitable the track is for dancing (tempo, rhythm stability, beat strength). |
| `energy` | numeric 0–1 | Perceived intensity and activity (loud, fast, noisy = high). |
| `key` | categorical 0–11 | Estimated key in pitch-class notation (0 = C, 1 = C♯/D♭, … 11 = B). |
| `loudness` | numeric (dB) | Average loudness of the track in decibels, typically −60 to 0. |
| `mode` | binary | Modality: 1 = major, 0 = minor. |
| `speechiness` | numeric 0–1 | Presence of spoken words (>0.66 mostly speech, 0.33–0.66 rap-like, <0.33 music). |
| `acousticness` | numeric 0–1 | Confidence that the track is acoustic. |
| `instrumentalness` | numeric 0–1 | Likelihood the track has no vocals (>0.5 likely instrumental). |
| `liveness` | numeric 0–1 | Probability of a live audience in the recording (>0.8 likely live). |
| `valence` | numeric 0–1 | Musical positiveness (high = happy/cheerful, low = sad/angry). |
| `tempo` | numeric (BPM) | Estimated tempo in beats per minute. |
| `duration_ms` | numeric (ms) | Track length in milliseconds. |
| `time_signature` | categorical | Estimated beats per bar (3, 4, 5, …). |
| `chorus_hit` | numeric (s) | Estimated timestamp where the chorus starts. |
| `sections` | count | Number of sections the track is split into (verse, chorus, bridge…). |
| `target` | binary | **1 = song was a hit (top chart), 0 = not.** Only in train. |
""")

md("### 2.2 Data types, cardinality and summary statistics")
code("""
info = pd.DataFrame({
    "dtype": train.dtypes.astype(str),
    "n_unique_train": train.nunique(),
    "n_unique_test": test.nunique().reindex(train.columns),
    "missing_train": train.isna().sum(),
    "missing_test": test.isna().sum().reindex(train.columns),
})
info
""")
code("train.describe().T.round(3)")

md("""
### 2.3 Missing values and duplicates

The bar chart shows the share of missing values per column in each file. An empty chart means no missing values.
""")
code("""
miss = pd.DataFrame({"train": train.isna().mean(), "test": test.isna().mean().reindex(train.columns)}) * 100
fig, ax = plt.subplots(figsize=(12, 3.5))
miss.plot.bar(ax=ax, color=[C_TRAIN, C_TEST])
ax.set_ylabel("% missing"); ax.set_title("Missing values per column")
ax.set_ylim(0, max(1, miss.max().max() * 1.2))
plt.tight_layout(); plt.show()

feature_cols = [c for c in train.columns if c not in ("id", "track", "artist", "target")]
print("Total missing cells  train:", int(train.isna().sum().sum()), " test:", int(test.isna().sum().sum()))
print("Duplicate ids                 :", train.id.duplicated().sum())
print("Duplicate (track, artist)     :", train.duplicated(["track", "artist"]).sum())
print("Duplicate audio feature rows  :", train.duplicated(feature_cols).sum())
print("Test ids also in train        :", test.id.isin(train.id).sum())
""")
md("""
**Observation:** neither file has missing values, so no imputation is needed. There are no duplicate ids or
duplicate (track, artist) pairs. A handful of rows share identical audio features (likely the same recording released
under a different title), which is negligible. Train and test ids do not overlap.
""")

md("""
### 2.4 Target balance

The target is the variable we predict. Its balance decides whether we need resampling or class weights and which
metric is meaningful.
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
vc = train.target.value_counts().sort_index()
ax[0].bar(["0 (not a hit)", "1 (hit)"], vc.values, color=[C_MISS, C_HIT])
for i, v in enumerate(vc.values):
    ax[0].text(i, v, f"{v:,}\\n({v/len(train):.1%})", ha="center", va="bottom")
ax[0].set_title("Target distribution (train)"); ax[0].set_ylim(0, vc.max() * 1.25)
hr = train.groupby("decade").target.mean()
ax[1].plot(hr.index.astype(str), hr.values, marker="o", color=C_HIT)
ax[1].axhline(train.target.mean(), ls="--", color="grey", label="overall hit rate")
ax[1].set_title("Hit rate by decade"); ax[1].set_ylabel("share of hits"); ax[1].legend()
plt.tight_layout(); plt.show()
""")
md("""
**Observation:** the classes are close to balanced (about 54% non-hits, 46% hits), so accuracy is a reasonable
metric and heavy resampling is not required. The hit rate falls from about 60% in the 1960s to about 40% in the
2000s, so `decade` must be considered when reading every other feature.
""")

md("""
## 3. Helper functions

To keep every column comparable, all numeric columns go through the same 6-panel figure and all categorical
columns through the same 3-panel figure.

**Numeric figure (`explore_numeric`):**
1. *Train vs test histogram* (density): are the two files drawn from the same distribution?
2. *Box plot train vs test*: spread, median and outliers (points beyond 1.5 × IQR).
3. *Density by target*: do hits and non-hits sit in different ranges?
4. *Box plot by target*: same comparison, robust to outliers.
5. *Hit rate by decile*: share of hits in each tenth of the column. A slope means the column is predictive; a curve means the relation is non-linear.
6. *Mean by decade, by target*: does the effect hold within each decade, or is it just a decade effect?

Below the figure a small table gives summary statistics, IQR outlier counts, a Kolmogorov–Smirnov (KS) test for
train vs test drift, and a Mann–Whitney test for hits vs non-hits.
""")
code('''
def iqr_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return ((s < lo) | (s > hi)).sum(), lo, hi


def explore_numeric(col, log=False, clip_q=None):
    """6-panel view of a numeric column. log=True plots log1p(x); clip_q trims the x-axis for readability."""
    tr, te = train[col].astype(float), test[col].astype(float)
    f = (lambda s: np.log1p(s)) if log else (lambda s: s)
    lab = f"log1p({col})" if log else col
    trf, tef = f(tr), f(te)
    xlim = None
    if clip_q:
        xlim = (min(trf.quantile(1 - clip_q), tef.quantile(1 - clip_q)), max(trf.quantile(clip_q), tef.quantile(clip_q)))

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle(f"{col}", fontsize=15, fontweight="bold")

    # 1 train vs test distribution
    ax = axes[0, 0]
    bins = np.histogram_bin_edges(pd.concat([trf, tef]), bins=50)
    ax.hist(trf, bins=bins, density=True, alpha=0.55, color=C_TRAIN, label="train")
    ax.hist(tef, bins=bins, density=True, alpha=0.55, color=C_TEST, label="test")
    ax.set_title("Distribution: train vs test"); ax.set_xlabel(lab); ax.legend()
    if xlim: ax.set_xlim(xlim)

    # 2 boxplot train vs test
    ax = axes[0, 1]
    d = pd.DataFrame({lab: pd.concat([trf, tef]).values, "set": ["train"] * len(trf) + ["test"] * len(tef)})
    sns.boxplot(data=d, x="set", y=lab, hue="set", palette={"train": C_TRAIN, "test": C_TEST},
                ax=ax, fliersize=1.5, legend=False)
    ax.set_title("Spread and outliers: train vs test"); ax.set_xlabel("")

    # 3 density by target
    ax = axes[0, 2]
    for t in (0, 1):
        sns.kdeplot(trf[train.target == t], ax=ax, fill=True, alpha=0.35, color=PAL_TARGET[t],
                    label=f"target={t}", cut=0, warn_singular=False)
    ax.set_title("Density by target (train)"); ax.set_xlabel(lab); ax.legend()
    if xlim: ax.set_xlim(xlim)

    # 4 boxplot by target
    ax = axes[1, 0]
    sns.boxplot(x=train.target, y=trf, hue=train.target, palette=PAL_TARGET, ax=ax, fliersize=1.5, legend=False)
    ax.set_title("Box plot by target (train)"); ax.set_xlabel("target"); ax.set_ylabel(lab)

    # 5 hit rate by decile
    ax = axes[1, 1]
    try:
        bins_q = pd.qcut(tr, 10, duplicates="drop")
    except ValueError:
        bins_q = pd.cut(tr, 10)
    g = train.groupby(bins_q, observed=True).target.agg(["mean", "size"])
    mids = [iv.mid for iv in g.index]
    ax.plot(range(len(g)), g["mean"], marker="o", color=C_HIT)
    ax.axhline(train.target.mean(), ls="--", color="grey", lw=1)
    ax.set_xticks(range(len(g))); ax.set_xticklabels([f"{m:.3g}" for m in mids], rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1); ax.set_title("Hit rate by decile of " + col); ax.set_xlabel(f"{col} (bin midpoint)"); ax.set_ylabel("share of hits")

    # 6 mean by decade by target
    ax = axes[1, 2]
    m = train.groupby(["decade", "target"])[col].mean().unstack()
    for t in (0, 1):
        ax.plot(m.index.astype(str), m[t], marker="o", color=PAL_TARGET[t], label=f"target={t}")
    ax.set_title("Mean by decade and target"); ax.set_xlabel("decade"); ax.set_ylabel(f"mean {col}"); ax.legend()

    plt.tight_layout(); plt.show()

    n_out, lo, hi = iqr_outliers(tr)
    ks = ks_2samp(tr, te)
    mw = mannwhitneyu(tr[train.target == 1], tr[train.target == 0])
    stats = pd.DataFrame({
        "train": [tr.mean(), tr.median(), tr.std(), tr.min(), tr.max(), tr.skew(), (tr == 0).mean()],
        "test": [te.mean(), te.median(), te.std(), te.min(), te.max(), te.skew(), (te == 0).mean()],
        "target=0": [tr[train.target == 0].mean(), tr[train.target == 0].median(), tr[train.target == 0].std(),
                     tr[train.target == 0].min(), tr[train.target == 0].max(), tr[train.target == 0].skew(),
                     (tr[train.target == 0] == 0).mean()],
        "target=1": [tr[train.target == 1].mean(), tr[train.target == 1].median(), tr[train.target == 1].std(),
                     tr[train.target == 1].min(), tr[train.target == 1].max(), tr[train.target == 1].skew(),
                     (tr[train.target == 1] == 0).mean()],
    }, index=["mean", "median", "std", "min", "max", "skew", "share of zeros"])
    display(stats.round(4))
    print(f"IQR outliers (train): {n_out} rows ({n_out/len(tr):.1%}), fences [{lo:.4g}, {hi:.4g}]")
    print(f"Train vs test KS: stat={ks.statistic:.3f}, p={ks.pvalue:.3f}  ->  "
          + ("no evidence of drift" if ks.pvalue > 0.01 else "distributions differ"))
    print(f"Point-biserial corr with target: {tr.corr(train.target):+.3f}   Mann-Whitney p={mw.pvalue:.2e}")


def explore_categorical(col, labels=None):
    """3-panel view of a low-cardinality categorical column."""
    lab = (lambda v: labels.get(v, v)) if labels else (lambda v: v)
    p_tr = train[col].value_counts(normalize=True).sort_index()
    p_te = test[col].value_counts(normalize=True).reindex(p_tr.index.union(test[col].unique())).fillna(0)
    p_tr = p_tr.reindex(p_te.index).fillna(0)
    idx = p_tr.index

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    fig.suptitle(col, fontsize=15, fontweight="bold")
    x = np.arange(len(idx)); w = 0.4
    axes[0].bar(x - w/2, p_tr.values, w, color=C_TRAIN, label="train")
    axes[0].bar(x + w/2, p_te.values, w, color=C_TEST, label="test")
    axes[0].set_xticks(x); axes[0].set_xticklabels([lab(v) for v in idx])
    axes[0].set_title("Category share: train vs test"); axes[0].set_ylabel("share of rows"); axes[0].legend()

    g = train.groupby(col).target.agg(["mean", "size"]).reindex(idx)
    se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"])
    axes[1].bar(x, g["mean"], yerr=1.96 * se, color=C_HIT, alpha=0.85, capsize=3)
    axes[1].axhline(train.target.mean(), ls="--", color="grey", label="overall hit rate")
    for xi, (m, n) in enumerate(zip(g["mean"], g["size"])):
        if not np.isnan(m):
            axes[1].text(xi, 0.02, f"n={int(n)}", ha="center", fontsize=8, rotation=90, color="white")
    axes[1].set_xticks(x); axes[1].set_xticklabels([lab(v) for v in idx]); axes[1].set_ylim(0, 1)
    axes[1].set_title("Hit rate per category (95% CI)"); axes[1].legend()

    ct = pd.crosstab(train["decade"], train[col], normalize="index")
    sns.heatmap(ct, ax=axes[2], cmap="Blues", cbar_kws={"label": "share within decade"})
    axes[2].set_xticklabels([lab(v) for v in ct.columns], rotation=0)
    axes[2].set_title("Category mix by decade (train)")
    plt.tight_layout(); plt.show()

    chi2, p, _, _ = chi2_contingency(pd.crosstab(train[col], train.target))
    tbl = pd.DataFrame({"train_n": train[col].value_counts().reindex(idx).fillna(0).astype(int).values,
                        "train_share": p_tr.values, "test_share": p_te.values,
                        "hit_rate": g["mean"].values}, index=[lab(v) for v in idx])
    display(tbl.round(3))
    print(f"Chi-square test of independence with target: chi2={chi2:.1f}, p={p:.2e}")
''')

# ---------------- per column sections -----------------
md("## 4. Column-by-column analysis")

md("""
### 4.1 `id`

**What it is:** a row identifier. It should carry no information about the song, but identifiers sometimes encode
the order in which the data was collected, which can leak information. We check that below.
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].hist(train.id, bins=50, alpha=0.6, color=C_TRAIN, density=True, label="train")
axes[0].hist(test.id, bins=50, alpha=0.6, color=C_TEST, density=True, label="test")
axes[0].set_title("id distribution: train vs test"); axes[0].legend()
g = train.groupby(pd.qcut(train.id, 10), observed=True).target.mean()
axes[1].plot(range(10), g.values, marker="o", color=C_HIT); axes[1].set_ylim(0, 1)
axes[1].axhline(train.target.mean(), ls="--", color="grey")
axes[1].set_title("Hit rate by id decile"); axes[1].set_xlabel("id decile")
sns.boxplot(data=train, x="decade", y="id", ax=axes[2], color=C_TRAIN, fliersize=1)
axes[2].set_title("id by decade")
plt.tight_layout(); plt.show()
print("corr(id, target) =", round(train.id.corr(train.target), 3), "| corr(id, decade) =", round(train.id.corr(train.decade), 3))
""")
md("""
**Observation:** `id` ranges evenly from 1 to ~40,000 in both files. The hit rate rises with `id`, but the right-hand
plot shows why: ids were assigned in blocks by decade (2010s songs have the lowest ids, 1960s the highest). So `id` is
mostly a proxy for `decade`. It should be **dropped** from the features to avoid learning an artefact of how the
dataset was assembled.
""")

md("""
### 4.2 `track` (song title)

**What it is:** the song title. In the **test set titles are masked**: every letter is replaced by `*`, but the
length, spaces, digits/accents and punctuation like `(`, `-`, `'` are kept. So the words cannot be used, but the
**shape** of the title can. We engineer a few shape features that exist in both files:

* `title_len`: number of characters,
* `title_words`: number of words,
* `title_has_bracket`: contains `(`, `[` or ` - ` (often "Remastered", "Live", "feat.", "Remix" versions).
""")
code(r"""
def title_feats(s):
    s = s.astype(str)
    return pd.DataFrame({
        "title_len": s.str.len(),
        "title_words": s.str.split().str.len(),
        "title_has_bracket": s.str.contains(r"[\(\[]| - ", regex=True).astype(int),
    })

tf_tr, tf_te = title_feats(train.track), title_feats(test.track)
print("Example masked test titles:", test.track.head(6).tolist())

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
b = np.arange(0, 80, 2)
axes[0].hist(tf_tr.title_len.clip(upper=79), bins=b, density=True, alpha=0.6, color=C_TRAIN, label="train")
axes[0].hist(tf_te.title_len.clip(upper=79), bins=b, density=True, alpha=0.6, color=C_TEST, label="test")
axes[0].set_title("Title length: train vs test"); axes[0].set_xlabel("characters (clipped at 79)"); axes[0].legend()

g = train.assign(L=tf_tr.title_len).groupby(pd.qcut(tf_tr.title_len, 8, duplicates="drop"), observed=True).target.mean()
axes[1].plot(range(len(g)), g.values, marker="o", color=C_HIT); axes[1].set_ylim(0, 1)
axes[1].set_xticks(range(len(g))); axes[1].set_xticklabels([str(i) for i in g.index], rotation=45, ha="right", fontsize=8)
axes[1].axhline(train.target.mean(), ls="--", color="grey"); axes[1].set_title("Hit rate by title length bin")

g2 = train.groupby(tf_tr.title_has_bracket).target.agg(["mean", "size"])
axes[2].bar(["no bracket / dash", "has bracket / dash"], g2["mean"], color=[C_TRAIN, C_TEST])
for i, (m, n) in enumerate(zip(g2["mean"], g2["size"])):
    axes[2].text(i, m + 0.02, f"{m:.0%}  (n={n})", ha="center")
axes[2].set_ylim(0, 1); axes[2].set_title("Hit rate by bracket in title")
plt.tight_layout(); plt.show()

print("Share with bracket/dash  train:", round(tf_tr.title_has_bracket.mean(), 3), " test:", round(tf_te.title_has_bracket.mean(), 3))
print("Most common words in train titles inside brackets:")
print(train.track.str.extract(r"[\(\[]([^\)\]]+)")[0].str.lower().str.extract(r"(remaster\w*|live|feat\w*|remix|mono|stereo|version|edit|mix|demo)")[0].value_counts().head(10))
""")
md("""
**Observation:** title length looks the same in train and test, which confirms the masking keeps character counts.
Long titles (over about 23 characters) and titles with a bracket or dash are much less often hits. The bracket text is
most often "feat.", "Version", "Live" or "Remix": alternate versions that are album or catalogue tracks rather
than chart singles. `title_len` and `title_has_bracket` are **cheap, legitimate features that also work on the masked test set.**
""")

md("""
### 4.3 `artist`

**What it is:** the performing artist(s). It is a high-cardinality categorical column (thousands of distinct values),
so it cannot be one-hot encoded directly. Two useful angles:

* **Collaborations:** names containing `feat`, `&`, `,`, `x`, `with` indicate several artists.
* **Artist history:** an artist with hits in train is likely to have hits in test (target encoding), *if* test artists
  also appear in train.
""")
code(r"""
collab_re = r"feat\.?|featuring|&| x |,| with "
collab_tr = train.artist.str.contains(collab_re, case=False, regex=True)
collab_te = test.artist.str.contains(collab_re, case=False, regex=True)
art = train.groupby("artist").target.agg(["size", "mean"])

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
cnt = train.artist.value_counts()
axes[0].hist(cnt.values, bins=np.arange(1, cnt.max() + 2) - 0.5, color=C_TRAIN)
axes[0].set_yscale("log"); axes[0].set_title("Songs per artist (train)"); axes[0].set_xlabel("songs by the artist"); axes[0].set_ylabel("number of artists (log)")

g = train.groupby(collab_tr).target.agg(["mean", "size"])
axes[1].bar(["solo", "collaboration"], g["mean"], color=[C_TRAIN, C_HIT])
for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
    axes[1].text(i, m + 0.02, f"{m:.0%}  (n={n})", ha="center")
axes[1].set_ylim(0, 1); axes[1].set_title("Hit rate: solo vs collaboration")

multi = art[art["size"] >= 3]["mean"]
axes[2].hist(multi, bins=20, color=C_HIT)
axes[2].set_title(f"Artist hit rate (artists with ≥3 songs, n={len(multi)})"); axes[2].set_xlabel("share of the artist's songs that are hits")
plt.tight_layout(); plt.show()

print(f"Distinct artists  train: {train.artist.nunique():,}  test: {test.artist.nunique():,}")
print(f"Test rows whose artist appears in train: {test.artist.isin(train.artist).mean():.1%}")
print(f"Collaboration share  train: {collab_tr.mean():.1%}  test: {collab_te.mean():.1%}")
print("\nArtists with the most songs in train:")
display(art.sort_values("size", ascending=False).head(10).rename(columns={"size": "songs", "mean": "hit_rate"}).round(2))
""")
md("""
**Observation:** most artists appear only once or twice, but **about 57% of test rows have an artist that is also in
train**. The artist-level hit-rate histogram is strongly U-shaped: among the 970 artists with at least 3 songs, about
76% have either only hits or no hits at all. That makes an **out-of-fold target encoding of `artist`** potentially the single strongest feature (it must
be computed with cross-validation folds to avoid leakage). Collaborations are hits about 82% of the time versus about
42% for solo artists, so a `is_collab` flag is another cheap, strong feature.
""")

md("""
### 4.4 `decade`

**What it is:** the decade the song was released in (1960, 1970, …, 2010). It is an ordinal categorical variable
with 6 levels. The dataset was likely assembled from separate per-decade files, so it also shifts the base rate
of hits.
""")
code("explore_categorical('decade')")
md("""
**Observation:** decades are roughly equally represented and have the same mix in train and test. The hit rate
drops from about 60% (1960s) to about 40% (2000s and 2010s), a significant difference (chi-square p ≪ 0.01). Keep
`decade` as a feature (either ordinal or one-hot), and remember that many audio features also trend over time
(see section 5.3), so part of their apparent effect may be a decade effect.
""")

numeric_info = {
    "danceability": dict(
        desc="How suitable a track is for dancing, from 0 (least) to 1 (most), based on tempo, rhythm stability, beat strength and regularity.",
        obs="Bell-shaped, slightly left-skewed, with almost no outliers. Hits are clearly more danceable (mean about 0.62 vs 0.50) and the hit rate climbs steadily across deciles, in every decade. **One of the strongest individual predictors** (correlation about +0.31). Train and test match."),
    "energy": dict(
        desc="Perceptual measure of intensity and activity, 0 to 1. Fast, loud, noisy tracks (e.g. metal) score high; a Bach prelude scores low.",
        obs="Left-skewed, concentrated between 0.4 and 0.9. Hits have only slightly higher energy on average (correlation about +0.09), but the decile plot shows a clear **inverted U**: the quietest tenth of songs is a hit only about 15% of the time and the most energetic tenth about 23%, against about 58% in the middle. A linear model would miss this; mutual information ranks energy much higher than correlation does. Energy rises strongly across decades, so it is confounded with `decade`."),
    "loudness": dict(
        desc="Overall loudness in decibels (dB), averaged across the track. Values are typically between −60 and 0 dB; closer to 0 is louder.",
        obs="Strongly left-skewed with a long tail of very quiet tracks (about 3% IQR outliers below about −20 dB). Hits are louder (mean −8.6 vs −10.7 dB) and less spread out; no hit is quieter than about −28 dB. Loudness increases strongly after 2000 (the 'loudness war'), so compare within decade. Correlated with `energy` (see section 5.1)."),
    "speechiness": dict(
        desc="Presence of spoken words, 0 to 1. Above 0.66 is mostly speech (talk, poetry), 0.33 to 0.66 is a mix such as rap, below 0.33 is mostly music.",
        obs="Heavily right-skewed: most songs sit below 0.1, so about 12% of rows are flagged as IQR outliers, which are rap or spoken tracks rather than errors. Overall there is no linear relationship with the target (correlation about 0), but the decile curve is U-shaped and the decade plot shows **the effect flips over time**: from the 1960s to the 1980s hits contain less speech than non-hits, while from the 1990s onwards hits contain more (the rise of hip-hop). Use a log transform and consider an interaction with `decade`."),
    "acousticness": dict(
        desc="Confidence (0 to 1) that the track is acoustic, i.e. made without electric or electronic instruments.",
        obs="Spread across the whole 0 to 1 range with a pile-up near 0. Hits are less acoustic on average (0.26 vs 0.37). The decile plot is an **inverted U**: fully electronic/heavily produced tracks (bottom decile, about 19% hits) and fully acoustic tracks (top decile, about 14% hits) both rarely chart, while the middle reaches about 65%. That is why acousticness ranks second by mutual information despite a modest correlation. Acousticness falls sharply over the decades, so part of this effect is a decade effect. Strongly negatively correlated with `energy` and `loudness`."),
    "instrumentalness": dict(
        desc="Predicts whether a track contains no vocals, 0 to 1. Values above 0.5 suggest an instrumental track; 'ooh' and 'aah' count as instrumental.",
        obs="Extremely skewed: about 30% of tracks are exactly 0 and most others are near 0, so 21% of rows are IQR 'outliers' that are simply instrumental tracks. **This is the strongest single predictor** (correlation about −0.36): instrumental songs are almost never hits (hit mean 0.03 vs 0.25 for non-hits). The decile plot is flat and then drops off a cliff, so a binary flag such as `instrumentalness > 0.5` or a log transform captures it well."),
    "liveness": dict(
        desc="Probability (0 to 1) that the track was recorded live with an audience. Above 0.8 strongly suggests a live recording.",
        obs="Right-skewed: most tracks are between 0.05 and 0.3, with a tail of live recordings (about 6% outliers). Hits are slightly less 'live'. The relationship is weak, so this is a minor feature."),
    "valence": dict(
        desc="Musical positiveness, 0 to 1. High valence sounds happy or euphoric; low valence sounds sad, depressed or angry.",
        obs="Roughly uniform/bell-shaped, no outliers, and train and test match very closely. Hits are more positive (mean 0.61 vs 0.49), and the hit rate rises across deciles, consistently in every decade. A solid predictor (correlation about +0.23), partly overlapping with `danceability`."),
    "tempo": dict(
        desc="Estimated tempo in beats per minute (BPM).",
        obs="Roughly normal around 120 BPM with a few extremes (some very slow or above 200 BPM, likely tempo-doubling errors). Hits and non-hits have nearly identical tempo distributions and the decile curve is flat, so **tempo on its own carries almost no signal**."),
    "duration_ms": dict(
        desc="Duration of the track in milliseconds (180,000 ms = 3 minutes).",
        obs="Extremely right-skewed (skew about 6.5) because of a few very long tracks (up to about 63 minutes), so the histogram is plotted on a log1p scale. Hits cluster tightly around 3 to 4 minutes; very short and especially very long tracks are rarely hits. The decile curve is an **inverted U** (about 20% hits in the longest tenth), so use `log(duration)` and let a tree model find the sweet spot, or add a squared term. The gap is largest in the 1960s, when hits averaged under 3 minutes."),
    "chorus_hit": dict(
        desc="Estimated time (in seconds) when the chorus first starts. It is derived from the section boundaries in the Spotify audio analysis.",
        obs="Right-skewed with a long tail (max over 400 s; plotted on log1p scale) and a few zeros. Hits reach the chorus slightly earlier on average (about 40 s vs 41 s) and no hit has its chorus before about 14 s, but the difference is not significant (Mann-Whitney p about 0.05, mutual information about 0). Weak predictor on its own."),
    "sections": dict(
        desc="Number of sections in the track (e.g. intro, verse, chorus, bridge), as detected by the Spotify audio analysis.",
        obs="Count variable, strongly right-skewed (plotted on log1p scale), and it scales almost directly with `duration_ms` (longer songs have more sections). Hits have slightly fewer sections. This is the only column whose KS test hints at a small train/test difference (p about 0.03), but the effect is tiny and not a concern. Largely redundant with duration."),
}
plot_args = {"duration_ms": dict(log=True), "chorus_hit": dict(log=True), "sections": dict(log=True),
             "speechiness": dict(log=True)}

order = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
cat_info = {
    "key": dict(
        desc="The estimated overall key of the track using standard pitch-class notation: 0 = C, 1 = C♯/D♭, 2 = D, … 11 = B. It is a nominal categorical: key 11 is not 'more' than key 0.",
        call="explore_categorical('key', labels={0:'C',1:'C♯',2:'D',3:'D♯',4:'E',5:'F',6:'F♯',7:'G',8:'G♯',9:'A',10:'A♯',11:'B'})",
        obs="C, G, D and A are the most common keys; D♯ is rare. Hit rates vary only modestly between keys (roughly 41% to 53%), with C♯ and A♯ slightly above average. Train and test share the same mix. It is a weak feature; one-hot encoding (as done in `train_normalized.xlsx`) or target encoding both work."),
    "mode": dict(
        desc="Modality of the track: 1 = major, 0 = minor. Major keys are often perceived as brighter.",
        call="explore_categorical('mode', labels={0:'minor', 1:'major'})",
        obs="About 69% of songs are in a major key, identically in train and test. Major-key songs are hits slightly more often (48% vs 42%), a small but statistically significant difference. The share of minor-key songs grows over the decades."),
    "time_signature": dict(
        desc="Estimated time signature: how many beats per bar (3 = waltz-like 3/4, 4 = common 4/4, 5 = 5/4, etc.). Values 0 and 1 are usually detection failures.",
        call="explore_categorical('time_signature')",
        obs="Dominated by 4/4 (about 89% of songs). Non-4/4 songs are hits far less often (about 22% to 30% vs 48% for 4/4). A single row has `time_signature = 0` (almost certainly an error), and value 0 does not appear in test. A binary flag `is_4_4` (as in `ts_4`) captures nearly all the signal."),
}

for i, col in enumerate(order, start=5):
    if col in numeric_info:
        info_ = numeric_info[col]
        extra = ""
        if col in plot_args:
            extra = "\n\n*Plotted on a log1p scale because of strong right skew.*"
        md(f"### 4.{i} `{col}`\n\n**What it is:** {info_['desc']}{extra}")
        args = ", ".join(f"{k}={v!r}" for k, v in plot_args.get(col, {}).items())
        code(f"explore_numeric('{col}'{', ' + args if args else ''})")
        md(f"**Observation:** {info_['obs']}")
    else:
        info_ = cat_info[col]
        md(f"### 4.{i} `{col}`\n\n**What it is:** {info_['desc']}")
        code(info_["call"])
        md(f"**Observation:** {info_['obs']}")

md("""
### 4.20 `target`

**What it is:** the label. 1 = the song appeared on the top chart, 0 = it did not. It is covered in section 2.4:
the classes are close to balanced (46% hits) and the hit rate depends strongly on the decade.
""")

# ---------------- multivariate -----------------
md("## 5. Multivariate analysis")
md("""
### 5.1 Correlation matrix

Pearson correlations between the numeric features and the target (train). Strong off-diagonal values mean two
features carry overlapping information (multicollinearity), which matters for linear models and for interpreting
feature importance.
""")
code("""
num_cols = ["decade", "danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit",
            "sections", "target"]
corr = train[num_cols].corr()
fig, ax = plt.subplots(figsize=(13, 10))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            annot_kws={"size": 8}, ax=ax, cbar_kws={"shrink": .7})
ax.set_title("Correlation matrix (train)")
plt.tight_layout(); plt.show()
""")
md("""
**Observation:** `energy`, `loudness` and `acousticness` form a tightly linked group (energy–loudness about +0.77,
energy–acousticness about −0.71). `duration_ms` and `sections` are also strongly correlated (about +0.90). `danceability`
and `valence` are moderately correlated (about +0.53). For a linear model consider keeping one feature per group or using
regularisation; tree models handle this better.
""")

md("""
### 5.2 Feature ranking by association with the target

Absolute point-biserial correlation (linear association) side by side with mutual information (captures non-linear
relationships, e.g. the inverted U of duration).
""")
code("""
from sklearn.feature_selection import mutual_info_classif
feats = [c for c in num_cols if c != "target"]
extra = pd.DataFrame({
    "title_len": tf_tr.title_len, "title_has_bracket": tf_tr.title_has_bracket,
    "is_collab": collab_tr.astype(int),
})
Xr = pd.concat([train[feats], extra], axis=1)
mi = mutual_info_classif(Xr, train.target, discrete_features=[c in ("decade", "key", "mode", "time_signature", "title_has_bracket", "is_collab") for c in Xr.columns], random_state=0)
rank = pd.DataFrame({"corr_with_target": Xr.corrwith(train.target), "mutual_info": mi}, index=Xr.columns)
rank["abs_corr"] = rank.corr_with_target.abs()
rank = rank.sort_values("mutual_info", ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
colors = [C_HIT if v > 0 else "#C44E52" for v in rank.corr_with_target]
axes[0].barh(rank.index, rank.corr_with_target, color=colors)
axes[0].axvline(0, color="black", lw=0.8); axes[0].set_title("Correlation with target (green = positive)")
axes[1].barh(rank.index, rank.mutual_info, color=C_TRAIN); axes[1].set_title("Mutual information with target")
plt.tight_layout(); plt.show()
rank.sort_values("mutual_info", ascending=False).round(3)
""")
md("""
**Observation:** `instrumentalness` leads on both measures. By correlation `danceability`, `valence` and `loudness`
follow; by mutual information `acousticness`, `energy` and `duration_ms` move up because their effects are inverted-U
shaped, which correlation cannot see. The engineered `is_collab` (correlation +0.24), `title_has_bracket` and
`title_len` are as useful as several raw audio features. `tempo`, `key`, `liveness` and `chorus_hit` carry little signal.
""")

md("""
### 5.3 How the music changes over time

Average of each 0–1 audio feature per decade (train and test pooled). This shows why `decade` is a confounder:
features that trend over time will look predictive partly because hit rates also change over time.
""")
code("""
both = pd.concat([train.assign(set="train"), test.assign(set="test")])
trend_cols = ["danceability", "energy", "speechiness", "acousticness", "instrumentalness", "liveness", "valence"]
t = both.groupby("decade")[trend_cols].mean()
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
t.plot(ax=axes[0], marker="o", colormap="tab10"); axes[0].set_title("Mean audio features by decade"); axes[0].legend(fontsize=8, ncol=2)
both.groupby("decade")[["loudness"]].mean().plot(ax=axes[1], marker="o", legend=False, color=C_TRAIN)
ax2 = axes[1].twinx(); (both.groupby("decade").duration_ms.mean() / 60000).plot(ax=ax2, marker="s", color=C_TEST)
axes[1].set_ylabel("loudness (dB)", color=C_TRAIN); ax2.set_ylabel("duration (minutes)", color=C_TEST)
axes[1].set_title("Loudness and duration by decade")
plt.tight_layout(); plt.show()
""")
md("""
**Observation:** songs become louder, more energetic and far less acoustic over time, with the biggest jump in
loudness around 2000. Speechiness rises in the 2000s and 2010s. Because the hit rate also falls over time, models
should include `decade` so these features are judged within their era.
""")

md("""
### 5.4 Pair plot of the strongest features

Scatter plots of the top audio features, coloured by target (random sample of 2,000 rows for readability).
""")
code("""
top = ["danceability", "valence", "loudness", "acousticness", "instrumentalness", "energy"]
sample = train.sample(2000, random_state=0)
g = sns.pairplot(sample[top + ["target"]], hue="target", palette=PAL_TARGET, corner=True,
                 plot_kws=dict(s=8, alpha=0.5), diag_kws=dict(common_norm=False))
g.fig.suptitle("Pair plot of top features by target", y=1.01)
plt.show()
""")
md("""
**Observation:** no single pair separates the classes cleanly, but hits concentrate in the
"danceable, positive, loud, low-instrumental" corner. The near-vertical band of non-hits at high instrumentalness is
clearly visible. This suggests a non-linear model (gradient boosting, random forest) will do better than a linear one.
""")

# ---------------- drift -----------------
md("""
## 6. Train vs test comparison

If the test distribution differed from train, a model fitted on train could underperform on test. For each numeric
column the table reports the KS statistic (maximum gap between the two cumulative distributions, 0 = identical) and
the standardised mean difference (difference in means divided by the train standard deviation). Categorical columns
use a chi-square test on category counts.
""")
code("""
rows = []
for c in ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness", "liveness",
          "valence", "tempo", "duration_ms", "chorus_hit", "sections", "id"]:
    ks = ks_2samp(train[c], test[c])
    rows.append(dict(column=c, kind="numeric", train_mean=train[c].mean(), test_mean=test[c].mean(),
                     std_mean_diff=(test[c].mean() - train[c].mean()) / train[c].std(),
                     KS_stat=ks.statistic, p_value=ks.pvalue))
for c in ["decade", "key", "mode", "time_signature"]:
    ct = pd.concat([train[c].value_counts(), test[c].value_counts()], axis=1).fillna(0)
    chi2, p, _, _ = chi2_contingency(ct.T)
    rows.append(dict(column=c, kind="categorical", p_value=p))
drift = pd.DataFrame(rows).set_index("column")
drift["drift?"] = np.where(drift.p_value < 0.01, "yes", "no")
display(drift.round(4))

d = drift[drift.kind == "numeric"].sort_values("KS_stat")
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.barh(d.index, d.KS_stat, color=[C_TEST if p < 0.01 else C_TRAIN for p in d.p_value])
ax.axvline(0.05, ls="--", color="grey", label="KS = 0.05 (rule-of-thumb for meaningful drift)")
ax.set_title("Train vs test KS statistic per numeric column"); ax.legend(); ax.set_xlim(0, 0.1)
plt.tight_layout(); plt.show()
""")
md("""
**Observation:** every KS statistic is below 0.03 and well under the 0.05 rule-of-thumb, standardised mean
differences are tiny, and category mixes match. Train and test appear to be a **random split of the same
population**, so a cross-validation score on train should be a good estimate of test performance.
""")

md("""
### 6.1 Adversarial validation

A stronger drift check: train a classifier to tell train rows from test rows. An AUC near 0.5 means the two sets are
indistinguishable.
""")
code("""
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
adv_cols = [c for c in num_cols if c != "target"]
Xa = pd.concat([train[adv_cols], test[adv_cols]])
ya = np.r_[np.zeros(len(train)), np.ones(len(test))]
auc = cross_val_score(RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0),
                      Xa, ya, cv=5, scoring="roc_auc")
print(f"Adversarial validation ROC AUC: {auc.mean():.3f} ± {auc.std():.3f}")
""")
md("""
**Observation:** the AUC is close to 0.5, confirming the model cannot tell train from test using the audio features.
No drift correction is needed.
""")

md("""
## 7. Key takeaways for modelling

1. **Data quality is good:** no missing values, no duplicate ids, train and test come from the same distribution.
   The only clear anomaly is a single row with `time_signature = 0`.
2. **Target is balanced** (46% hits). Accuracy and ROC AUC are both appropriate.
3. **Drop `id`:** it is a decade proxy created by how the data was assembled.
4. **Strongest audio signals:** `instrumentalness` (negative), `danceability` (positive), `valence` (positive),
   `loudness` (positive), `acousticness` (negative).
5. **Non-linear signals:** `energy`, `acousticness` and `duration_ms` all have a middle "sweet spot"; `speechiness` flips direction between eras.
   Tree-based models or engineered terms will capture these.
6. **Skewed columns** (`duration_ms`, `sections`, `chorus_hit`, `speechiness`, `liveness`, `instrumentalness`) benefit
   from log transforms for linear models. Their IQR "outliers" are genuine songs (rap, live, instrumental, long
   tracks), so **cap or transform rather than delete** them.
7. **`decade` is a confounder:** the hit rate falls over time and many features trend over time. Always include it.
8. **Weak features:** `tempo`, `key`, `liveness`, `chorus_hit`.
9. **New features worth adding**, all available in test despite masking:
   * `is_collab` from `artist` (about 82% hit rate vs 42%),
   * out-of-fold target encoding of `artist` (57% of test artists appear in train),
   * `title_len` and `title_has_bracket` from `track` (masked titles keep their length and punctuation),
   * `is_4_4` from `time_signature`, `is_instrumental = instrumentalness > 0.5`.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/01_eda.ipynb")
print("written", len(cells), "cells")
