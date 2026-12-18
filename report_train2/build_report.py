"""Chart-by-chart EDA report for the new train2 sample (2026-12-18).
Run from repo root: python report_train2/build_report.py && node report_train2/render.js
Figures: report_train2/figs/fig01-26 come from the 01_eda notebook code run on data/train.xlsx = new train2 and
data/test.xlsx = test2 raw columns (see make_figs.py); fig27 compares with the previous train sample."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, chi2_contingency

tr = pd.read_excel("data/train2_new_2026-12-18.xlsx")
te = pd.read_excel("data/test2_raw.xlsx")
base = tr.target.mean()
pct = lambda v: f"{v:.0%}"


def fmt(v):
    a = abs(v)
    if a >= 10000: return f"{v:,.0f}"
    if a >= 100: return f"{v:.0f}"
    if a >= 10: return f"{v:.1f}"
    if a >= 1: return f"{v:.2f}"
    return f"{v:.3f}"


def numeric_notes(col, unit=""):
    s, t = tr[col].astype(float), te[col].astype(float)
    h, n = s[tr.target == 1], s[tr.target == 0]
    ks = ks_2samp(s, t)
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr))
    n_lo, n_hi = (s < q1 - 1.5 * iqr).sum(), (s > q3 + 1.5 * iqr).sum()
    side = "above the upper fence" if n_hi >= n_lo else "below the lower fence"
    try:
        bins = pd.qcut(s, 10, duplicates="drop")
    except ValueError:
        bins = pd.cut(s, 10)
    r = tr.groupby(bins, observed=True).target.mean().values
    lo, hi, pk, mn = r[0], r[-1], r.max(), r.min()
    ipk, imn = r.argmax(), r.argmin()
    if 0 < ipk < len(r) - 1 and pk - lo > .08 and pk - hi > .08:
        shape = f"<b>inverted U</b>: {pct(lo)} in the lowest bin, peaking at {pct(pk)}, back down to {pct(hi)} in the highest"
    elif 0 < imn < len(r) - 1 and lo - mn > .08 and hi - mn > .08:
        shape = f"<b>U-shaped</b>: {pct(lo)} at the low end, dipping to {pct(mn)}, back up to {pct(hi)} at the high end"
    elif hi - lo > .08:
        shape = f"<b>rises</b> from {pct(lo)} in the lowest bin to {pct(hi)} in the highest"
    elif lo - hi > .08:
        shape = f"<b>falls</b> from {pct(lo)} in the lowest bin to {pct(hi)} in the highest"
    else:
        shape = f"<b>flat</b>: between {pct(mn)} and {pct(pk)} in every bin, close to the {pct(base)} average"
    m = tr.groupby(["decade", "target"])[col].mean().unstack()
    above = int((m[1] > m[0]).sum())
    if above == 6: dec = "Hits score <b>higher in all 6 decades</b>, so the effect is not just a decade effect."
    elif above == 0: dec = "Hits score <b>lower in all 6 decades</b>, so the effect is not just a decade effect."
    else:
        dd = ", ".join(f"{d}s" for d in m.index[m[1] > m[0]])
        dec = f"The direction <b>changes over time</b>: hits score higher only in {dd}."
    mw = mannwhitneyu(h, n).pvalue
    sig = "a statistically significant gap" if mw < 0.001 else ("a small but significant gap" if mw < 0.05 else "not a significant gap")
    zeros = (s == 0).mean()
    ztxt = f" {pct(zeros)} of songs are exactly 0." if zeros > 0.05 else ""
    return [
        ("Train vs test", ("The two histograms overlap almost perfectly" if ks.pvalue > 0.01 else "The histograms nearly overlap") + f" (KS = {ks.statistic:.3f}, p = {ks.pvalue:.2f}): "
                          + ("no drift." if ks.pvalue > 0.01 else "a small but detectable difference.")
                          + f" Skew is {s.skew():+.1f}.{ztxt}"),
        ("Spread and outliers", f"{out.sum():,} songs ({out.mean():.1%}) fall outside the 1.5 × IQR fences, mostly {side}. "
                                f"Median {fmt(s.median())}{unit}, middle half between {fmt(q1)} and {fmt(q3)}{unit}."),
        ("Density by target", f"Hits average <b>{fmt(h.mean())}{unit}</b> vs <b>{fmt(n.mean())}{unit}</b> for non-hits, {sig}."),
        ("Box plot by target", f"Median {fmt(h.median())}{unit} for hits vs {fmt(n.median())}{unit} for non-hits; "
                               f"hits are {'less' if h.std() < n.std() else 'more'} spread out (std {fmt(h.std())} vs {fmt(n.std())})."),
        ("Hit rate by decile", f"The hit rate {shape}."),
        ("Mean by decade", dec),
    ]


def cat_notes(col, labels=None):
    lab = (lambda v: labels.get(v, v)) if labels else (lambda v: v)
    p_tr, p_te = tr[col].value_counts(normalize=True), te[col].value_counts(normalize=True)
    g = tr.groupby(col).target.agg(["mean", "size"])
    gmin = g[g["size"] >= 30]
    chi2, p, _, _ = chi2_contingency(pd.crosstab(tr[col], tr.target))
    top = p_tr.idxmax()
    maxdiff = (p_tr - p_te.reindex(p_tr.index).fillna(0)).abs().max()
    best, worst = gmin["mean"].idxmax(), gmin["mean"].idxmin()
    return [
        ("Category share", f"Most common: <b>{lab(top)}</b> ({pct(p_tr[top])} of songs). Train and test shares differ by at most "
                           f"{maxdiff * 100:.1f} percentage points."),
        ("Hit rate per category", f"Highest: <b>{lab(best)}</b> ({pct(gmin.loc[best, 'mean'])}); lowest: <b>{lab(worst)}</b> "
                                  f"({pct(gmin.loc[worst, 'mean'])}). Error bars show the 95% confidence interval; chi-square p = {p:.1e}."),
        ("Mix by decade", None),
    ]


# ------------------------------------------------------------------ slide content
S = []  # each: dict(kind, kicker, title, fig, notes[(head, text)], take)

S.append(dict(kind="title"))
S.append(dict(kind="guide"))

S.append(dict(kind="wide", kicker="Dataset overview", title="Neither file has a single missing value", fig="fig01",
              notes=[("What the chart shows", "Share of missing values per column, train (blue) vs test (orange)."),
                     ("Reading", "The chart is empty: 0 missing cells in 200,000 train cells and 95,000 test cells."),
                     ("Duplicates", "No duplicate ids or (track, artist) pairs, and no train id appears in test. 10 rows share identical audio features, which is negligible.")],
              take="No imputation or de-duplication is needed before modelling."))

S.append(dict(kind="wide", kicker="Target", title="51% of songs are hits, and the share still falls over time", fig="fig02",
              notes=[("Target distribution", "4,936 non-hits (49%) and 5,064 hits (51%). The classes are almost perfectly balanced."),
                     ("Hit rate by decade", "65% of 1960s songs are hits, falling to 42% in the 2000s and 46% in the 2010s."),
                     ("Why it matters", "Decade shifts the base rate, so every other feature should be read within its era.")],
              take="Accuracy and ROC AUC are both fair metrics; no resampling needed. Keep decade in the model."))

S.append(dict(kind="wide", kicker="Column · id", title="The row id is still a hidden proxy for decade, so it should be dropped", fig="fig03",
              notes=[("id distribution", "Ids from 5 to about 40,000, spread evenly in both files; train and test do not overlap."),
                     ("Hit rate by id decile", "Rises from 46% in the lowest ids to 66% in the highest, which looks predictive."),
                     ("id by decade", "Ids were assigned in decade blocks (2010s lowest, 1960s highest): correlation with decade is −0.98.")],
              take="The apparent signal is the decade effect in disguise. Drop id to avoid learning a data-assembly artefact."))

S.append(dict(kind="wide", kicker="Column · track (title)", title="Long titles and alternate versions rarely chart, even with masked test titles", fig="fig04",
              notes=[("Title length", "Train and test length distributions match (11% of titles have a bracket or dash in both), so the masking keeps character counts."),
                     ("Hit rate by length", "53–57% for titles up to about 21 characters, then 49% for 22–28 and only 30% above 28 characters."),
                     ("Brackets or dashes", "Titles with ( ), [ ] or ' - ' are hits only 24% of the time vs 54% for plain titles. Common tags: feat., Version, Mix, Live, Remix.")],
              take="Title length and an 'alternate version' flag are legitimate features that also work on the masked test set."))

S.append(dict(kind="wide", kicker="Column · artist", title="Collaborations are hits 91% of the time, and artists are all-or-nothing", fig="fig05",
              notes=[("Songs per artist", "6,066 artists; 83% appear once or twice (log scale). The busiest has 9 songs."),
                     ("Solo vs collaboration", "Songs with 'feat.', '&', ',' or 'with' in the artist (10% of rows) are hits 91% of the time vs 46% for solo artists."),
                     ("Artist hit rate", "Among 1,018 artists with 3+ songs, 85% have only hits or no hits. 58% of test songs come from an artist seen in train.")],
              take="Add an is_collab flag and an out-of-fold target encoding of artist: potentially the strongest features."))

S.append(dict(kind="cat", kicker="Column · decade", title="Decades are evenly represented, but the hit rate falls from 65% in the 1960s to 42% in the 2000s", fig="fig06",
              notes=cat_notes("decade"), extra="Each decade is about 14–19% of the data, identically in train and test.",
              take="Decade is both a feature and a confounder: many audio features trend over time."))

order = [
    ("danceability", "Column · danceability", "Danceability is one of the strongest positive signals", "",
     "Steady, monotonic effect present in every decade. The top positive predictor (correlation +0.34)."),
    ("energy", "Column · energy", "Energy has a sweet spot: the calmest and the most intense songs both struggle", "",
     "A non-linear signal that correlation (+0.11) understates. The only column with a detectable train/test gap (KS 0.030), still too small to matter."),
    ("key", None, None, None, None),
    ("loudness", "Column · loudness", "Hits are louder, and no song quieter than about −27 dB is a hit", " dB",
     "Strong positive signal (correlation +0.23), but confounded with the post-2000 loudness increase. Correlated with energy (+0.77)."),
    ("mode", None, None, None, None),
    ("speechiness", "Column · speechiness", "Speechiness matters only in context: its effect flips around 1990", "",
     "No linear signal overall (correlation −0.02). Use a log transform and an interaction with decade. Its outliers are rap and spoken tracks, not errors."),
    ("acousticness", "Column · acousticness", "Mixed production wins: fully electronic and fully acoustic tracks rarely chart", "",
     "Ranks second by mutual information despite a modest correlation (−0.18). Strongly tied to energy (−0.72) and to decade."),
    ("instrumentalness", "Column · instrumentalness", "The strongest single signal: instrumental songs almost never chart", "",
     "Correlation −0.38. Songs above 0.5 are hits 11% of the time vs 58% below, so a simple flag captures most of it. Its 22% 'outliers' are real instrumental tracks."),
    ("liveness", "Column · liveness", "Live recordings are slightly less likely to chart; a weak signal", "",
     "Minor feature (correlation −0.04), and the direction even flips in the 1960s and 1970s. Keep it, but don't expect much from it."),
    ("valence", "Column · valence", "Happier-sounding songs chart more often, in every decade", "",
     "Solid positive signal (correlation +0.26), partly overlapping with danceability (+0.54)."),
    ("tempo", "Column · tempo", "Tempo barely matters; only very slow and very fast songs do slightly worse", " BPM",
     "Average tempo is the same for hits and non-hits (Mann-Whitney p = 0.69). The mild inverted U is the only signal: a weak feature."),
    ("duration_ms", "Column · duration_ms", "Three to four minutes is the sweet spot; very long tracks rarely chart", " ms",
     "Use log(duration) and a non-linear model. Highly correlated with sections (+0.86); the longest track runs 70 minutes. Plotted on log1p scale."),
    ("time_signature", None, None, None, None),
    ("chorus_hit", "Column · chorus_hit", "Hits reach the chorus slightly sooner, but the effect is small", " s",
     "Weak predictor (mutual information 0.01). No hit has a chorus before about 13 s. Plotted on log1p scale."),
    ("sections", "Column · sections", "More sections means a longer song, and slightly lower odds", "",
     "Largely redundant with duration (correlation +0.86). Averages differ only slightly; the drop sits in the top decile of very long songs."),
]
cats = {
    "key": dict(title="Musical key makes only a modest difference", labels={0: 'C', 1: 'C♯', 2: 'D', 3: 'D♯', 4: 'E', 5: 'F', 6: 'F♯', 7: 'G', 8: 'G♯', 9: 'A', 10: 'A♯', 11: 'B'},
                extra="C, G, A and D dominate in every decade; C♯ and F♯ become more common after 1990; D♯ is rare throughout.",
                take="The weakest categorical column. One-hot or target encoding both work, but expect little lift."),
    "mode": dict(title="Major-key songs are hits more often", labels={0: "minor", 1: "major"},
                 extra="The share of minor-key songs grows from 22% in the 1960s to about 36% from the 1990s on.",
                 take="Small but significant effect (53% vs 46%). Keep as a binary feature."),
    "time_signature": dict(title="Songs not in 4/4 time rarely chart", labels=None,
                           extra="4/4 dominates in every decade. One train row has time signature 0, a likely detection error; test has none.",
                           take="A single is_4_4 flag captures nearly all the signal (53% vs 27–31% hit rate)."),
}
fig_i = 7
for col, kicker, title, unit, take in order:
    f = f"fig{fig_i:02d}"; fig_i += 1
    if col in cats:
        c = cats[col]
        S.append(dict(kind="cat", kicker=f"Column · {col}", title=c["title"], fig=f, notes=cat_notes(col, c["labels"]),
                      extra=c["extra"], take=c["take"]))
    else:
        S.append(dict(kind="num", kicker=kicker, title=title, fig=f, notes=numeric_notes(col, unit), take=take))

S.append(dict(kind="square", kicker="Multivariate · correlations", title="Energy, loudness and acousticness move together; so do duration and sections", fig="fig22",
              notes=[("What the chart shows", "Pearson correlation between every pair of numeric columns. Red = move together, blue = move in opposite directions."),
                     ("Strong clusters", "Energy–loudness +0.77, energy–acousticness −0.72, loudness–acousticness −0.58. Duration–sections +0.86."),
                     ("Moderate links", "Danceability–valence +0.54."),
                     ("Bottom row (target)", "Strongest: instrumentalness −0.38, danceability +0.34, valence +0.26, loudness +0.23.")],
              take="For linear models keep one feature per cluster or regularise; tree models cope with this redundancy."))

S.append(dict(kind="wide2", kicker="Multivariate · feature ranking", title="Correlation and mutual information agree on the leader, but disagree on the rest", fig="fig23",
              notes=[("Correlation (left)", "Instrumentalness (−0.38), danceability (+0.34), collaboration (+0.27), valence (+0.26), loudness (+0.23) lead."),
                     ("Mutual information (right)", "Instrumentalness leads again; acousticness moves to second, and energy and duration jump up because their effects are inverted-U shaped."),
                     ("Engineered features", "is_collab ranks sixth by mutual information; title_has_bracket (−0.19) and title_len (−0.17) beat most raw audio features on correlation."),
                     ("Weakest", "Tempo, key, mode, liveness and chorus start carry little signal on either measure.")],
              take="Rely on a non-linear model and add the engineered artist and title features."))

S.append(dict(kind="wide", kicker="Multivariate · trends", title="Songs became louder, more energetic and less acoustic over six decades", fig="fig24",
              notes=[("Audio features", "Acousticness fell from 0.59 (1960s) to 0.21 (2010s); energy rose from 0.47 to 0.67; speechiness rose from about 0.06 to 0.10 in the 2000s."),
                     ("Loudness", "Average loudness jumped about 2.7 dB between the 1990s and 2000s (the 'loudness war')."),
                     ("Duration", "Average track length grows from 3.1 minutes in the 1960s to about 4.2–4.3 minutes in the 1980s–2000s, then eases to 3.9.")],
              take="Because hit rates also fall over time, decade must be in the model so features are judged within their era."))

S.append(dict(kind="square", kicker="Multivariate · pair plot", title="No pair of features separates hits cleanly, but hits cluster in one corner", fig="fig25",
              notes=[("What the chart shows", "Scatter plots of the six strongest audio features for a random 2,000 songs; green = hit, grey = non-hit."),
                     ("Hit corner", "Hits concentrate where songs are danceable, positive, loud and low in instrumentalness."),
                     ("Non-hit band", "A dense band of non-hits sits at high instrumentalness in every panel of that row."),
                     ("Overlap", "The colours overlap heavily in every pair, so no single rule will do.")],
              take="Expect a non-linear model combining many features (e.g. gradient boosting) to beat a linear one."))

S.append(dict(kind="wide2", kicker="Train vs test", title="The test set is statistically indistinguishable from the new training set", fig="fig26",
              notes=[("What the chart shows", "Kolmogorov–Smirnov statistic per numeric column: the largest gap between train and test distributions (0 = identical)."),
                     ("Reading", "Every column is at or below 0.03, well under the 0.05 rule-of-thumb. Only energy reaches p < 0.01 (KS 0.030)."),
                     ("Categorical columns", "Decade, key, mode and time-signature mixes match (chi-square p ≥ 0.12)."),
                     ("Adversarial check", "A random forest trained to tell train from test scores AUC 0.51, no better than chance.")],
              take="Cross-validation scores on the new train2 should be a reliable estimate of test performance."))

S.append(dict(kind="wide", kicker="New vs previous sample", title="Same kind of songs as the previous sample, but more hits and slightly sharper signals", fig="fig27",
              notes=[("Hit rate by decade", "50.6% hits vs 46.2% in the previous train sample, higher by 3–6 points in every decade. No song is in both samples; 59% of new artists also appear in the old one."),
                     ("Feature distributions", "Every audio column has KS below 0.02 between the two samples (all p > 0.07), and decade, key, mode and time-signature mixes match within 1 point."),
                     ("Correlation with target", "The main signals are a little stronger in the new sample: instrumentalness −0.38 (was −0.36), danceability +0.34 (+0.31), valence +0.26 (+0.23).")],
              take="Same population of songs with a higher base rate. This fits the CV AUC rising from 0.835 to 0.861 for the same 14-feature CatBoost."))

S.append(dict(kind="summary"))
# ------------------------------------------------------------------ html

CSS = open("report/style.css").read()


def notes_html(notes, cls="notes"):
    items = []
    for i, (h, t) in enumerate(notes, 1):
        if t is None: continue
        items.append(f'<div class="note"><div class="nh"><span class="badge">{i}</span>{h}</div><p>{t}</p></div>')
    return f'<div class="{cls}">' + "".join(items) + "</div>"


pages = []
num = 0
for s in S:
    num += 1
    foot = f'<div class="footer"><span>Spotify hit prediction · EDA chart report · new train2</span><span>{num}</span></div>'
    k = s["kind"]
    if k == "title":
        pages.append(f'''<section class="slide dark"><div class="kicker">Business Analytics Hackathon · New train2 sample</div>
<h1>Exploratory data analysis of the new train2: a chart-by-chart report</h1>
<p class="sub">The EDA notebook re-run on the new 10,000-song train2 sample, with what each chart shows and what it means for predicting whether a song reaches the top chart. Test: the same 5,000 songs as before.</p>
<div class="footer"><span>IESE MBA · Business Analytics</span><span>December 2026</span></div></section>''')
    elif k == "guide":
        pages.append(f'''<section class="slide"><div class="kicker">How to read this report</div>
<h1>Each numeric column gets the same six-panel chart</h1>
<div class="guide">
<div class="g"><span class="badge">1</span><b>Distribution: train vs test.</b> Overlaid histograms. If they match, the model sees the same kind of data at test time.</div>
<div class="g"><span class="badge">2</span><b>Spread and outliers.</b> Box plots; dots beyond the whiskers are outside 1.5 × the interquartile range (IQR).</div>
<div class="g"><span class="badge">3</span><b>Density by target.</b> Where hits (green) and non-hits (grey) sit along the column.</div>
<div class="g"><span class="badge">4</span><b>Box plot by target.</b> The same comparison, robust to outliers.</div>
<div class="g"><span class="badge">5</span><b>Hit rate by decile.</b> Songs split into ten equal groups; the line shows the share of hits in each. A slope means the column predicts hits; a curve means the effect is non-linear. Dashed line = 51% average.</div>
<div class="g"><span class="badge">6</span><b>Mean by decade and target.</b> Checks whether the gap between hits and non-hits holds within each decade, or is just a time effect.</div>
</div>
<p class="sub" style="margin-top:22px">Categorical columns (decade, key, mode, time signature) use three panels: share in train vs test, hit rate per category with 95% confidence intervals, and the category mix by decade. Panel numbers on each slide match this order.</p>
{foot}</section>''')
    elif k == "summary":
        pages.append(f'''<section class="slide"><div class="kicker">Summary</div>
<h1>What the charts tell us to do in the model</h1>
<div class="sumgrid">
<div class="card"><h2>Strong signals</h2><p>Instrumentalness (−), danceability (+), valence (+), loudness (+), collaboration (+, 91% hit rate), alternate-version titles (−).</p></div>
<div class="card"><h2>Non-linear signals</h2><p>Energy, acousticness and duration have a middle sweet spot; speechiness flips direction around 1990.</p></div>
<div class="card"><h2>Weak signals</h2><p>Tempo, key, mode, liveness and chorus start. Keep them, but expect little lift.</p></div>
<div class="card"><h2>Data preparation</h2><p>No missing values. Drop id (decade proxy, −0.98). Log-transform skewed columns; keep outliers, which are real songs. Flag 4/4 time and instrumental tracks.</p></div>
<div class="card"><h2>New features</h2><p>is_collab, out-of-fold artist hit rate (58% of test songs have an artist seen in train), title length, alternate-version flag.</p></div>
<div class="card"><h2>Validation</h2><p>Balanced classes (51% hits) and no train/test drift (adversarial AUC 0.51): cross-validation is a reliable guide. Same profile as the previous sample, with a higher hit rate.</p></div>
</div>{foot}</section>''')
    else:
        img = f'<img src="figs/{s["fig"]}.png">'
        take = f'<div class="take"><span>Takeaway</span>{s["take"]}</div>'
        head = f'<div class="kicker">{s["kicker"]}</div><h1>{s["title"]}</h1>'
        if k == "num":
            body = f'<div class="row"><div class="fig f-num">{img}</div>{notes_html(s["notes"], "notes side")}</div>'
        elif k == "cat":
            notes = list(s["notes"]); notes[2] = ("Mix by decade", s["extra"])
            body = f'<div class="fig f-wide">{img}</div>{notes_html(notes, "notes cols3")}'
        elif k == "wide":
            body = f'<div class="fig f-wide">{img}</div>{notes_html(s["notes"], "notes cols3")}'
        elif k == "wide2":
            body = f'<div class="row"><div class="fig f-w2">{img}</div>{notes_html(s["notes"], "notes side")}</div>'
        elif k == "square":
            body = f'<div class="row"><div class="fig f-sq">{img}</div>{notes_html(s["notes"], "notes side wide")}</div>'
        pages.append(f'<section class="slide">{head}{body}{take}{foot}</section>')

html = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>EDA Chart Report - new train2</title><style>{CSS}</style></head><body>{"".join(pages)}</body></html>'
open("report_train2/report.html", "w").write(html)
print(len(pages), "slides")
