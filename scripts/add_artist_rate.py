"""Add artist_rate and artist_seen columns to data/train.xlsx and data/test.xlsx.

artist_rate = (artist's hits + 10 * overall hit rate) / (artist's songs + 10)
  - train rows: computed OUT-OF-FOLD (5 stratified folds, seed 42), i.e. only from the other training songs,
    never from the song's own label (same as build_sets() in the notebooks)
  - test rows: computed from all 10,000 training songs
artist_seen = 1 if the artist has at least one song in the data used for that row's rate, else 0

Run from repo root:  python scripts/add_artist_rate.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SMOOTHING, SEED = 10, 42


def artist_encode(fit_df, apply_df):
    g = fit_df.groupby("artist")["target"].agg(["sum", "count"])
    prior = fit_df["target"].mean()
    s = apply_df["artist"].map(g["sum"]).fillna(0)
    c = apply_df["artist"].map(g["count"]).fillna(0)
    return ((s + SMOOTHING * prior) / (c + SMOOTHING)).values, (c > 0).astype(int).values


train = pd.read_excel("data/train.xlsx")
test = pd.read_excel("data/test.xlsx")

rate, seen = np.zeros(len(train)), np.zeros(len(train), dtype=int)
for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, train["target"]):
    rate[b], seen[b] = artist_encode(train.iloc[a], train.iloc[b])
train_out = train.copy()
train_out.insert(train.columns.get_loc("artist") + 1, "artist_rate", rate.round(5))
train_out.insert(train.columns.get_loc("artist") + 2, "artist_seen", seen)

r, s = artist_encode(train, test)
test_out = test.copy()
test_out.insert(test.columns.get_loc("artist") + 1, "artist_rate", r.round(5))
test_out.insert(test.columns.get_loc("artist") + 2, "artist_seen", s)

train_out.to_excel("data/train_artist_rate.xlsx", index=False)
test_out.to_excel("data/test_artist_rate.xlsx", index=False)
print("train:", train_out.shape, "artist_seen", f"{train_out.artist_seen.mean():.1%}",
      "| corr(artist_rate, target)", round(train_out.artist_rate.corr(train_out.target), 3))
print("test: ", test_out.shape, "artist_seen", f"{test_out.artist_seen.mean():.1%}")
print(train_out[["artist", "artist_rate", "artist_seen", "target"]].head())
