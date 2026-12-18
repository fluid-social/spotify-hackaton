"""Presentation charts for the EDA deck. Run from repo root: python slides/make_charts.py"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import ks_2samp

OUT = "slides/charts"
os.makedirs(OUT, exist_ok=True)

for f in font_manager.findSystemFonts():
    if "Inter" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Inter", "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "semibold",
    "axes.labelsize": 12, "axes.labelcolor": "#4A5260", "xtick.color": "#4A5260", "ytick.color": "#4A5260",
    "axes.edgecolor": "#C9CED6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ECEEF2", "grid.linewidth": 1, "axes.axisbelow": True,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.15, "legend.frameon": False,
})
GREEN, GREY, INK, RED, BLUE, ORANGE = "#1DB954", "#A3ABB8", "#191414", "#E0533D", "#3D6FB6", "#E8913A"

tr = pd.read_excel("data/train.xlsx")
te = pd.read_excel("data/test.xlsx")
base = tr.target.mean()


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", transparent=False, facecolor="white")
    plt.close(fig)


def decile_rate(col):
    g = tr.groupby(pd.qcut(tr[col], 10, duplicates="drop"), observed=True).target.mean()
    return np.arange(1, len(g) + 1), g.values


# 1. hit rate by decade
g = tr.groupby("decade").target.mean()
fig, ax = plt.subplots(figsize=(7.5, 4.3))
bars = ax.bar(g.index.astype(str) + "s", g.values * 100, color=[GREEN if v > base else GREY for v in g.values], width=0.62)
ax.axhline(base * 100, ls="--", color=INK, lw=1)
ax.text(5.45, base * 100 + 1, f"avg {base:.0%}", ha="right", fontsize=11, color=INK)
for b, v in zip(bars, g.values):
    ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1, f"{v:.0%}", ha="center", fontsize=12, fontweight="semibold")
ax.set_ylim(0, 70); ax.set_ylabel("share of songs that are hits (%)"); ax.grid(axis="x", visible=False)
save(fig, "decade")

# 2. feature association ranking
collab = tr.artist.str.contains(r"feat\.?|featuring|&| x |,| with ", case=False, regex=True).astype(int)
bracket = tr.track.str.contains(r"[\(\[]| - ", regex=True).astype(int)
feats = pd.concat([tr[["instrumentalness", "danceability", "valence", "loudness", "acousticness", "duration_ms",
                       "sections", "decade", "energy", "time_signature", "liveness", "mode", "chorus_hit", "key",
                       "tempo", "speechiness"]],
                   pd.DataFrame({"collaboration": collab, "title has ( ) or -": bracket,
                                 "title length": tr.track.str.len()})], axis=1)
corr = feats.corrwith(tr.target).sort_values(key=abs)
labels = {"duration_ms": "duration", "time_signature": "time signature (4/4)", "chorus_hit": "chorus start"}
fig, ax = plt.subplots(figsize=(7.2, 6.6))
ax.barh([labels.get(c, c) for c in corr.index], corr.values,
        color=[GREEN if v > 0 else RED for v in corr.values], height=0.66)
for i, v in enumerate(corr.values):
    ax.text(v + (0.008 if v >= 0 else -0.008), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=10.5)
ax.axvline(0, color=INK, lw=0.8); ax.set_xlim(-0.45, 0.42); ax.grid(axis="y", visible=False)
ax.set_xlabel("correlation with being a hit")
save(fig, "ranking")

# 3. instrumentalness
inst = pd.cut(tr.instrumentalness, [-0.01, 0, 0.01, 0.1, 0.5, 1.0],
              labels=["0 (vocals)", "0–0.01", "0.01–0.1", "0.1–0.5", ">0.5 (instrumental)"])
g = tr.groupby(inst, observed=True).target.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(7.5, 4.3))
bars = ax.bar(g.index.astype(str), g["mean"] * 100, color=[GREEN, GREEN, GREY, GREY, RED], width=0.62)
for b, (m, n) in zip(bars, g.values):
    ax.text(b.get_x() + b.get_width() / 2, m * 100 + 1.2, f"{m:.0%}", ha="center", fontsize=12, fontweight="semibold")
ax.axhline(base * 100, ls="--", color=INK, lw=1)
ax.set_ylim(0, 75); ax.set_ylabel("hit rate (%)"); ax.set_xlabel("instrumentalness"); ax.grid(axis="x", visible=False)
save(fig, "instrumentalness")

# 4. danceability & valence deciles
fig, ax = plt.subplots(figsize=(7.5, 4.3))
for col, c in [("danceability", GREEN), ("valence", BLUE), ("loudness", ORANGE)]:
    x, y = decile_rate(col)
    ax.plot(x, y * 100, marker="o", color=c, lw=2.4, label=col)
ax.axhline(base * 100, ls="--", color=INK, lw=1)
ax.set_xticks(range(1, 11)); ax.set_xlabel("decile (1 = lowest 10% of songs, 10 = highest 10%)")
ax.set_ylabel("hit rate (%)"); ax.set_ylim(0, 85); ax.legend(loc="upper left")
save(fig, "positive")

# 5. sweet spots
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, (col, title, c) in zip(axes, [("energy", "Energy", ORANGE), ("acousticness", "Acousticness", BLUE),
                                     ("duration_ms", "Duration", GREEN)]):
    x, y = decile_rate(col)
    ax.plot(x, y * 100, marker="o", color=c, lw=2.4)
    ax.fill_between(x, y * 100, 0, color=c, alpha=0.08)
    ax.axhline(base * 100, ls="--", color=INK, lw=1)
    ax.set_title(title); ax.set_xticks([1, 5, 10]); ax.set_xticklabels(["lowest", "middle", "highest"])
    ax.set_ylim(0, 75)
axes[0].set_ylabel("hit rate (%)")
plt.tight_layout()
save(fig, "sweetspots")

# 6. collaborations & artist history
art = tr.groupby("artist").target.agg(["size", "mean"])
multi = art[art["size"] >= 3]["mean"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.4]})
g = tr.groupby(collab).target.mean()
bars = axes[0].bar(["Solo artist", "Collaboration"], g.values * 100, color=[GREY, GREEN], width=0.55)
for b, v in zip(bars, g.values):
    axes[0].text(b.get_x() + b.get_width() / 2, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=14, fontweight="semibold")
axes[0].set_ylim(0, 100); axes[0].set_ylabel("hit rate (%)"); axes[0].grid(axis="x", visible=False)
axes[0].set_title("Collaborations chart twice as often")
axes[1].hist(multi * 100, bins=10, range=(0, 100), color=[GREEN], rwidth=0.88)
axes[1].set_xlabel("artist's own hit rate (%)"); axes[1].set_ylabel("number of artists")
axes[1].set_title(f"Artists are all-or-nothing ({len(multi)} artists, 3+ songs)")
axes[1].grid(axis="x", visible=False)
plt.tight_layout()
save(fig, "artists")

# 7. title signals
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
g = tr.groupby(bracket).target.mean()
bars = axes[0].bar(["Plain title", "Title with ( ) or –"], g.values * 100, color=[GREEN, RED], width=0.55)
for b, v in zip(bars, g.values):
    axes[0].text(b.get_x() + b.get_width() / 2, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=14, fontweight="semibold")
axes[0].set_ylim(0, 70); axes[0].set_ylabel("hit rate (%)"); axes[0].grid(axis="x", visible=False)
axes[0].set_title("Alternate versions rarely chart")
L = tr.track.str.len()
bins = pd.cut(L, [0, 10, 15, 20, 25, 35, 200], labels=["≤10", "11–15", "16–20", "21–25", "26–35", ">35"])
g = tr.groupby(bins, observed=True).target.mean()
axes[1].plot(g.index.astype(str), g.values * 100, marker="o", color=BLUE, lw=2.4)
axes[1].axhline(base * 100, ls="--", color=INK, lw=1)
axes[1].set_ylim(0, 70); axes[1].set_xlabel("title length (characters)"); axes[1].set_title("Short titles do better")
plt.tight_layout()
save(fig, "titles")

# 8. trends over decades
both = pd.concat([tr, te])
t = both.groupby("decade")[["acousticness", "energy", "danceability", "speechiness"]].mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for col, c in zip(t.columns, [BLUE, ORANGE, GREEN, "#8E5BB5"]):
    axes[0].plot(t.index.astype(str) + "s", t[col], marker="o", lw=2.4, color=c, label=col)
axes[0].set_ylim(0, 0.8); axes[0].legend(ncol=2, loc="upper left", fontsize=11); axes[0].set_title("Audio features (0–1 scale)")
l = both.groupby("decade").loudness.mean()
axes[1].plot(l.index.astype(str) + "s", l.values, marker="o", lw=2.4, color=RED)
axes[1].set_ylabel("average loudness (dB)"); axes[1].set_title("Songs got louder (the 'loudness war')")
plt.tight_layout()
save(fig, "trends")

# 9. weak signals
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for ax, col in zip(axes, ["tempo", "liveness", "chorus_hit", "key"]):
    if col == "key":
        g = tr.groupby("key").target.mean()
        ax.bar(range(12), g.values * 100, color=GREY, width=0.7)
        ax.set_xticks([0, 4, 7, 11]); ax.set_xticklabels(["C", "E", "G", "B"])
    else:
        x, y = decile_rate(col)
        ax.plot(x, y * 100, marker="o", color=GREY, lw=2.2); ax.set_xticks([1, 10]); ax.set_xticklabels(["low", "high"])
    ax.axhline(base * 100, ls="--", color=INK, lw=1)
    ax.set_title({"chorus_hit": "chorus start"}.get(col, col)); ax.set_ylim(0, 75)
axes[0].set_ylabel("hit rate (%)")
plt.tight_layout()
save(fig, "weak")

# 10. train vs test KS
cols = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness", "liveness",
        "valence", "tempo", "duration_ms", "chorus_hit", "sections"]
ks = pd.Series({labels.get(c, c): ks_2samp(tr[c], te[c]).statistic for c in cols}).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh(ks.index, ks.values, color=BLUE, height=0.6)
ax.axvline(0.05, ls="--", color=RED, lw=1.2)
ax.text(0.0505, -0.6, "drift threshold 0.05", color=RED, fontsize=10.5)
ax.set_xlim(0, 0.07); ax.set_xlabel("train vs test difference (KS statistic)"); ax.grid(axis="y", visible=False)
save(fig, "drift")

# 11. target balance donut
fig, ax = plt.subplots(figsize=(4, 4))
v = tr.target.value_counts().sort_index()
ax.pie(v.values, colors=[GREY, GREEN], startangle=90, counterclock=False, wedgeprops=dict(width=0.32, edgecolor="white"))
ax.text(0, 0.08, f"{v[1]/len(tr):.0%}", ha="center", va="center", fontsize=30, fontweight="bold", color=INK)
ax.text(0, -0.2, "hits", ha="center", va="center", fontsize=13, color="#4A5260")
save(fig, "balance")
print("charts:", sorted(os.listdir(OUT)))
