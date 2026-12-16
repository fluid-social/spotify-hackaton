# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "openpyxl", "scikit-learn", "catboost", "xgboost"]
# ///
"""HitPredict pipeline (IESE Business Analytics hackathon, Session 8).

Run from this folder with uv (it installs what is needed on first use):

    uv run hitpredict.py smoke                      # three self-checks, ~3 min
    uv run hitpredict.py cv --note "what I changed" # scoreboard, logged to experiments_log.csv
    uv run hitpredict.py cv --quick --note "..."    # one split instead of three, for a first look
    uv run hitpredict.py compare <change flags>     # is this change better? verdict KEEP / DROP / UNCLEAR
    uv run hitpredict.py predict                    # fit on all of train, write output/Team_<n>_v<k>.xlsx
    uv run hitpredict.py diagnose                   # CatBoost only: drivers, calibration, overfitting gap
    uv run hitpredict.py features                   # list every feature, model and setting you can switch

Change flags work with cv, compare and predict, so nobody edits this file under time pressure:
    --without rf            switch a helper model off (mlp, rf, xgb); --with xgb switches one on
    --feature NAME          add a feature (see `features`); --no-feature NAME removes one
    --set PATH=VALUE        any CONFIG value, e.g. --set model.depth=5, --set post.threshold=0.45,
                            --set features.decade_cat=true, --set model.model_size_reg=0
    --preset NAME           submit (CONFIG as written), safe (CatBoost alone), fast (quick checks)
    --train FILE --test FILE   use other data files (the data guard checks them first)

To test an idea: `compare` with the flags for that one change. It runs CONFIG and CONFIG + change
on the same two sets of three splits (six in all) and keeps the change only if it wins on both
sets and on at least 5 of the 6 splits. Each model's held-out predictions are saved in cache/, so
anything already trained is reused: re-scoring a model switch, a smoothing weight or a threshold
takes seconds; a new feature or CatBoost setting retrains.
"""
import argparse, copy, csv, datetime, hashlib, json, re, shutil, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------------
# CONFIG: the four tiers. Change one thing at a time.
# ----------------------------------------------------------------------------------
CONFIG = {
    "team_number": "X",  # set once Roberto assigns it; names the output file
    # Tier 1: which feature groups go in
    "features": {
        "audio": True,           # the 16 Spotify columns incl. decade
        "title_shape": True,     # title length and word count (survive the * masking)
        "artist_shape": True,    # name length, "feat/&" flag, non-English characters
        "artist_count": True,    # how many songs the artist has in train + test together
        "artist_cat": True,      # the artist name itself as a category  <- the big one
        "artist_decade_cat": False,
        # names of features defined in thesis_features(). Added 6 Dec 2026 (85.5% -> 86.5% together):
        # song length, loudness and chorus position relative to the decade; title characters.
        "thesis": ["dur_vs_decade", "loud_vs_decade", "chorus_share",
                   "title_nonascii", "title_digit", "title_apostrophe"],
        # track record of each member of a collaboration ("A feat. B" borrows from A's and B's
        # other songs). Uses the answers, so it is rebuilt inside every fold: see member_features().
        "collab_members": True,
        # "hit sound of the decade": a small logistic model per decade, sound columns only,
        # trained on that decade's training songs; its score is an input. Uses the answers,
        # so it is rebuilt inside every fold (see decade_sound_features). Added 13 Dec 2026.
        "decade_hit_sound": False,
        # input columns to leave out by name, e.g. one of each correlated pair. Added 13 Dec 2026
        # for the collinearity check; empty = nothing dropped.
        "drop": [],
        # decade also passed as a category (CatBoost only). Tested 6 Dec: +0.14, not kept.
        "decade_cat": False,
        # 14 Dec 2026: key and time signature as categories INSTEAD of numbers (key 0-11 is a
        # pitch class, so its order means nothing). CatBoost gets the category, the helper
        # models get one column per value. lead_cat: the lead artist (first name before
        # feat/&/,/with/x) as an extra CatBoost category.
        "key_cat": False,
        "timesig_cat": False,
        "lead_cat": False,
    },
    # Helper models averaged with CatBoost (CatBoost is always in). Plain equal average of
    # probabilities, then the artist-decade averaging, then the cut-off. Tested 13 Dec 2026 on
    # two sets of three splits: CatBoost + mlp + rf +0.34 / +0.27, all six splits won; rf on top
    # of mlp +0.08 / +0.06, 4 of 6 (marginal, kept); xgb on top of all three +0.10 / -0.02 (off).
    "ensemble": {"mlp": True, "rf": True, "xgb": False},
    # one CatBoost per decade instead of one for all (13 Dec 2026 test)
    "model_per_decade": False,
    # Tier 2: model settings (CatBoost gradient boosting).
    # 16 Dec 2026: anti-overfitting settings (was {"iterations": 1500, "learning_rate": 0.03, "depth": 6},
    # which scored 98% on its own training songs vs 86% held out). Shallower trees, stronger L2,
    # Bernoulli row sampling, 70% of columns per split, more split randomness, and early stopping.
    # The old settings stay available as --preset dec14.
    "model": {"iterations": 3000, "learning_rate": 0.03, "depth": 5, "l2_leaf_reg": 10,
              "bootstrap_type": "Bernoulli", "subsample": 0.8, "rsm": 0.7, "random_strength": 3},
    # Early stopping: hold out this share of the training songs (stratified), stop when its log loss
    # has not improved for `rounds` trees, then refit on ALL training songs with that many trees.
    # rounds 0 = off (train the full model.iterations).
    "early_stopping": {"rounds": 100, "holdout": 0.15},
    # Tier 3: after the model. Blend each song's probability with the average for
    # the same artist and decade among the songs being scored. 0 = off, 1 = full average.
    "post": {"artist_smooth": 1.0, "threshold": 0.45,
             # how the models' probabilities are combined: "mean" (plain average) or "logit"
             # (average the log-odds, then back to a probability). Weights are relative, over the
             # models switched on. Added 14 Dec 2026 for the logit-blend test.
             "blend": "mean", "weights": {"cb": 1.0, "mlp": 1.0, "rf": 1.0, "xgb": 1.0}},  # 13 Dec: compare KEEP, +0.18 / +0.10, 5 of 6
    # Tier 4: seeds. Not something to tune: CV uses the first one, `predict` averages all.
    "seeds": [1, 2, 3],
    # Scoreboard: 5-fold cross-validation, repeated with different splits
    "cv": {"folds": 5, "repeats": 3},
}

# Named starting points for --preset. Each is a list of --set style changes to CONFIG.
PRESETS = {
    "submit": {},                                                     # CONFIG as written
    "safe": {"ensemble.mlp": False, "ensemble.rf": False, "ensemble.xgb": False},  # CatBoost alone
    "fast": {"model.iterations": 300, "cv.repeats": 1},              # quick look, not a verdict
    "dec14": {"model": {"iterations": 1500, "learning_rate": 0.03, "depth": 6},   # settings before 16 Dec
              "early_stopping.rounds": 0},
}
HELPERS = ("mlp", "rf", "xgb")

AUDIO = ["decade", "danceability", "energy", "key", "loudness", "mode", "speechiness",
         "acousticness", "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
         "time_signature", "chorus_hit", "sections"]
COLLAB = r"feat|&|,| x | with "
SOUND = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "chorus_hit", "sections"]
MEMBER_SPLIT = r"\s+(?:featuring|feat\.?|ft\.?|with|x|and)\s+|\s*&\s*|\s*,\s*"


def _has_foreign_letter(s):
    return int(any(ord(c) > 127 and c.isalpha() for c in str(s)))


def thesis_features(df, both):
    """Team theses go here: one new column each, built ONLY from the provided data.
    `df` is the file being prepared; `both` is train and test stacked (no target), for
    things like decade averages. Return {name: column}. Switch one on by adding its name
    to CONFIG["features"]["thesis"].
    """
    by_decade = both.groupby("decade")
    by_artist = both.groupby("artist")
    title = df.track.astype(str)
    # how unusual the song sounds for its decade: distance from the decade's average song,
    # each sound column measured in that decade's standard deviations (Askin & Mauskapf's idea)
    mu, sd = by_decade[SOUND].mean(), by_decade[SOUND].std()
    z = (df[SOUND].values - mu.loc[df.decade].values) / sd.loc[df.decade].values
    # share of the decade's songs (both files) that are no more instrumental than this one
    instr_sorted = {d: np.sort(g.values) for d, g in by_decade.instrumentalness}
    instr_rank = [np.searchsorted(instr_sorted[d], v, side="right") / len(instr_sorted[d])
                  for d, v in zip(df.decade, df.instrumentalness)]
    return {
        # --- Tested 6 Dec 2026 and NOT switched on (see playbook). Group 1: four interactions
        # from a public notebook on a different Spotify dataset (the idea only, none of its data)
        "energy_x_dance": df.energy * df.danceability,
        "energy_minus_acoustic": df.energy - df.acousticness,
        "acoustic_x_instr": df.acousticness * df.instrumentalness,
        "speech_x_vocal": df.speechiness * (1 - df.instrumentalness),
        # Group 2: sections per minute; tempo relative to the decade; happy-and-danceable;
        # instrumentalness ranked within the decade
        "sections_per_min": df.sections / (df.duration_ms / 60000),
        "tempo_vs_decade": df.tempo / df.decade.map(by_decade.tempo.median()),
        "valence_x_dance": df.valence * df.danceability,
        "instr_rank_decade": pd.Series(instr_rank, index=df.index),
        "atypical_vs_decade": pd.Series(np.sqrt((z ** 2).sum(axis=1)), index=df.index),
        # From 02_models.ipynb: alternate-version marker, log length, 4/4 flag
        "title_bracket": title.str.contains(r"[\(\[]| - ").astype(int),
        "log_duration": np.log(df.duration_ms),
        "ts_4": (df.time_signature == 4).astype(int),
        # title characters that survive the * masking: accented/non-English letters, digits, apostrophes
        "title_nonascii": title.map(lambda s: int(any(ord(c) > 127 for c in s))),
        "title_digit": title.str.contains(r"\d").astype(int),
        "title_apostrophe": title.str.contains("'").astype(int),
        # --- Added 13 Dec 2026 for the report comments, OFF unless switched on.
        # Only accented/non-English LETTERS (title_nonascii also catches curly quotes and dashes)
        "title_nonascii_letter": title.map(_has_foreign_letter),
        # Language at the artist level: share of the artist's songs, both files, whose title has
        # non-English letters (titles only, no labels)
        "artist_lang_share": df.artist.map(both.assign(_f=both.track.astype(str).map(_has_foreign_letter))
                                           .groupby("artist")._f.mean()).fillna(0),
        # A colon survives the masking and marks classical and opera titles ("Symphony No. 3: ...")
        "title_colon": title.str.contains(":").astype(int),
        # Sad hits: sad (valence in the bottom third, 0.413), sung, more danceable and louder
        # than the decade's median. 279 training songs, 68% hits against 32% for sad songs overall
        "sad_dance_hit": ((df.valence <= 0.413) & (df.instrumentalness < 0.1)
                          & (df.danceability >= df.decade.map(by_decade.danceability.median()))
                          & (df.loudness >= df.decade.map(by_decade.loudness.median()))).astype(int),
        # Catalogue numbers survive the masking as a full stop then a digit ("No. 3" -> "**. 3")
        "title_catalogue": title.str.contains(r"\.\s?\d").astype(int),
        # Classical and other ensembles named in the artist (not masked): orchestra, choir, quartet...
        "artist_ensemble": df.artist.astype(str).str.contains(
            r"(?i)orchest|philharm|symphon|sinfoni|quartet|quintet|trio\b|ensemble|choir|chorus|chamber|"
            r"kammer|opera|staatskapelle|consort|baroque|camerata|academy of|chor\b|kapelle|virtuos").astype(int),
        # song length relative to what was normal in its decade
        "dur_vs_decade": df.duration_ms / df.decade.map(by_decade.duration_ms.median()),
        # loudness relative to its decade (records got louder over time)
        "loud_vs_decade": df.loudness - df.decade.map(by_decade.loudness.median()),
        # --- Tested 12 Dec 2026 (papers; see playbook), all OFF. Nothing here uses the labels.
        # Schellenberg & von Scheve 2012: major mode only before the 1990s (mode 1 = major)
        "mode_x_era": df["mode"] * (df.decade <= 1980).astype(int),
        # Schellenberg & von Scheve 2012: fast-minor or slow-major (fast = above the decade's median tempo)
        "mixed_cue": (((df.tempo > df.decade.map(by_decade.tempo.median())) & (df["mode"] == 0)) |
                      ((df.tempo < df.decade.map(by_decade.tempo.median())) & (df["mode"] == 1))).astype(int),
        # Interiano et al. 2018: happiness and danceability against the decade's median
        "valence_vs_decade": df.valence - df.decade.map(by_decade.valence.median()),
        "dance_vs_decade": df.danceability - df.decade.map(by_decade.danceability.median()),
        # Serra et al. 2012: long-term trends in energy and acousticness
        "energy_vs_decade": df.energy - df.decade.map(by_decade.energy.median()),
        "acoustic_vs_decade": df.acousticness - df.decade.map(by_decade.acousticness.median()),
        # how far into the song the chorus arrives
        "chorus_share": df.chorus_hit * 1000 / df.duration_ms,
        # the artist's typical sound across all their songs in both files
        "artist_instr_mean": df.artist.map(by_artist.instrumentalness.mean()),
        "artist_dance_mean": df.artist.map(by_artist.danceability.mean()),
    }


def member_features(A, yA, D, k=5):
    """Collaboration members' track record, for the rows of D, learned from training rows A.

    An artist string is split into members ("A feat. B" -> A, B). Each member's hit rate is
    counted ONLY from training rows whose artist string is different from the row's own, so
    a song never sees its own answer or its own artist's answers (the artist category
    already covers those). `member_rate` is the best member's rate, pulled towards the
    overall rate when there are few songs; `member_n` is how many songs it rests on.
    Returns D with the two columns added.
    """
    parts = {a: [m.strip().lower() for m in re.split(MEMBER_SPLIT, a, flags=re.I) if m.strip()]
             for a in set(A.artist) | set(D.artist)}
    g = pd.DataFrame({"artist": A.artist.values, "t": yA}).groupby("artist").t.agg(["sum", "count"])
    prior = float(np.mean(yA))
    hits, songs = {}, {}
    for a, s, c in zip(g.index, g["sum"], g["count"]):
        for m in parts[a]:
            hits[m] = hits.get(m, 0) + s
            songs[m] = songs.get(m, 0) + c
    rate, n = {}, {}
    for a in D.artist.unique():
        s0, c0 = (g.at[a, "sum"], g.at[a, "count"]) if a in g.index else (0, 0)
        cand, total = [], 0
        for m in parts[a]:
            c, s = songs.get(m, 0) - c0, hits.get(m, 0) - s0
            if c > 0:
                cand.append((s + k * prior) / (c + k))
                total += c
        rate[a] = max(cand) if cand else np.nan
        n[a] = total
    D = D.copy()
    D["member_rate"] = D.artist.map(rate).values
    D["member_n"] = D.artist.map(n).values
    return D


def decade_sound_features(A, yA, D, inner=5, pooled=False):
    """Score each row of D by how much it sounds like that decade's hits, learned from A.

    One logistic regression per decade on the standardised sound columns (no artist, no
    title). Rows of D that are also in A get an inner out-of-fold score, so a training song
    never scores itself. pooled=True fits one model across all decades instead (control).
    Returns D with `decade_hit_sound` added.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = SOUND + ["mode", "key"]
    yA = pd.Series(yA, index=A.index)
    out = pd.Series(np.nan, index=D.index)
    groups = [(None, A, D)] if pooled else [(d, A[A.decade == d], D[D.decade == d]) for d in sorted(D.decade.unique())]
    for _, a, d in groups:
        model = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        in_a = d.index.isin(a.index)
        if (~in_a).any():
            out.loc[d.index[~in_a]] = model().fit(a[X], yA[a.index]).predict_proba(d.loc[~in_a, X])[:, 1]
        if in_a.any():
            folds = StratifiedKFold(inner, shuffle=True, random_state=7)
            for i, j in folds.split(a, yA[a.index]):
                m = model().fit(a.iloc[i][X], yA[a.index[i]])
                out.loc[a.index[j]] = m.predict_proba(a.iloc[j][X])[:, 1]
    D = D.copy()
    D["decade_hit_sound"] = out.loc[D.index].values
    return D


# ----------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------
def prepare(train, test, cfg):
    """Add feature columns to both files. Returns (train, test, columns, categorical columns)."""
    f = cfg["features"]
    train, test = train.copy().reset_index(drop=True), test.copy()
    # test rows numbered after the training rows: decade_sound_features tells the two apart by index
    test.index = pd.RangeIndex(len(train), len(train) + len(test))
    both = pd.concat([train.drop(columns="target"), test], ignore_index=True)
    artist_n = both.artist.astype(str).value_counts()
    for df in (train, test):
        df["artist"] = df.artist.astype(str)
        title = df.track.astype(str)
        df["title_len"] = title.str.len()
        df["title_words"] = title.str.split().str.len()
        df["artist_len"] = df.artist.str.len()
        df["artist_collab"] = df.artist.str.contains(COLLAB, case=False).astype(int)
        df["artist_nonascii"] = df.artist.map(lambda s: int(any(ord(c) > 127 for c in s)))
        df["artist_n"] = df.artist.map(artist_n)
        df["artist_decade"] = df.artist + "|" + df.decade.astype(str)
        df["decade_cat"] = df.decade.astype(str)
        df["key_cat"] = df.key.astype(int).astype(str)
        df["timesig_cat"] = df.time_signature.astype(int).astype(str)
        df["lead_cat"] = df.artist.map(lambda a: (re.split(MEMBER_SPLIT, a, flags=re.I)[0].strip() or a).lower())
        for name, col in thesis_features(df, both).items():
            df[name] = col
    cols, cats = [], []
    if f["audio"]: cols += AUDIO
    if f["title_shape"]: cols += ["title_len", "title_words"]
    if f["artist_shape"]: cols += ["artist_len", "artist_collab", "artist_nonascii"]
    if f["artist_count"]: cols += ["artist_n"]
    known = set(thesis_features(train, both))
    for name in f["thesis"]:
        if name not in known:
            sys.exit(f"Unknown thesis feature '{name}'. Defined: {sorted(known)}")
        cols.append(name)
    if f.get("collab_members"): cols += ["member_rate", "member_n"]  # filled in by fit_predict
    if f.get("decade_hit_sound"): cols += ["decade_hit_sound"]  # filled in by fit_predict
    if f["artist_cat"]: cols.append("artist"); cats.append("artist")
    if f["artist_decade_cat"]: cols.append("artist_decade"); cats.append("artist_decade")
    if f.get("decade_cat"): cols.append("decade_cat"); cats.append("decade_cat")
    for name, number in (("key_cat", "key"), ("timesig_cat", "time_signature"), ("lead_cat", None)):
        if f.get(name):
            cols.append(name); cats.append(name)
            if number in cols: cols.remove(number)  # the category replaces the number
    drop = f.get("drop", [])
    if set(drop) - set(cols):
        sys.exit(f"features.drop: not an input now: {sorted(set(drop) - set(cols))}")
    cols = [c for c in cols if c not in drop]
    cats = [c for c in cats if c not in drop]
    return train, test, cols, cats


# ----------------------------------------------------------------------------------
# Models: CatBoost plus optional helper models, averaged
# ----------------------------------------------------------------------------------
def models_on(cfg):
    """The models in the average: CatBoost always, plus each helper switched on."""
    return ["cb"] + [m for m in HELPERS if cfg["ensemble"].get(m)]


def fit_catboost(A, yA, B, cols, cats, cfg, seeds):
    """Train CatBoost on A, return hit probabilities for B, averaged over the seeds given.
    A and B already carry the answer-based columns (members, decade sound) when those are on."""
    if cfg.get("model_per_decade"):
        p = np.zeros(len(B))
        sub = dict(cfg, model_per_decade=False)
        for d in np.unique(B.decade):
            ia, ib = (A.decade == d).values, (B.decade == d).values
            p[ib] = fit_catboost(A[ia], np.asarray(yA)[ia], B[ib], cols, cats, sub, seeds)
        return p
    out = []
    for seed in seeds:
        model = train_catboost(A, yA, cols, cats, cfg, seed)
        out.append(model.predict_proba(B[cols])[:, 1])
    return np.mean(out, axis=0)


TREES_USED = []   # trees chosen by early stopping, one entry per CatBoost fit (for the run summary)


def train_catboost(A, yA, cols, cats, cfg, seed):
    """One CatBoost on A. With early stopping on: find the number of trees on a stratified
    holdout carved from A (never the held-out fold), then refit on all of A with that many."""
    es = cfg.get("early_stopping", {}) or {}
    params = dict(cfg["model"])
    yA = np.asarray(yA)
    if es.get("rounds"):
        from sklearn.model_selection import train_test_split
        ia, iv = train_test_split(np.arange(len(A)), test_size=es.get("holdout", 0.15),
                                  stratify=yA, random_state=seed)
        probe = CatBoostClassifier(**params, random_seed=seed, cat_features=cats, verbose=0,
                                   allow_writing_files=False, early_stopping_rounds=es["rounds"])
        probe.fit(A.iloc[ia][cols], yA[ia], eval_set=(A.iloc[iv][cols], yA[iv]), use_best_model=True)
        params["iterations"] = max(50, probe.get_best_iteration() + 1)
        TREES_USED.append(params["iterations"])
    model = CatBoostClassifier(**params, random_seed=seed, cat_features=cats,
                               verbose=0, allow_writing_files=False)
    return model.fit(A[cols], yA)


def artist_rate(artA, yA, artD, k=5):
    """Each artist's hit rate in the training rows, pulled towards the overall rate."""
    g = pd.DataFrame({"a": artA, "t": yA}).groupby("a").t.agg(["sum", "count"])
    s = pd.Series(artD).map(g["sum"]).fillna(0).values
    c = pd.Series(artD).map(g["count"]).fillna(0).values
    return (s + k * float(np.mean(yA))) / (c + k), c


def numeric_inputs(A, yA, D, cols, cats, decades, own, seed):
    """Input matrix for the helper models (they cannot read an artist name as CatBoost can).
    Same columns as CatBoost minus the text categories, plus decade dummies and the artist's
    hit rate counted from training rows. own=True means D is A itself: the rate is then
    counted 5-fold, so no song sees its own answer. Copied from the 7 Dec stacking test."""
    num = [c for c in cols if c not in cats]
    X = D[num].copy().astype(float)
    if "member_rate" in X:
        X["member_missing"] = X.member_rate.isna().astype(int)
        X["member_rate"] = X.member_rate.fillna(float(np.mean(yA)))
        X["member_n"] = np.log1p(X.member_n)
    if "artist_n" in X: X["artist_n"] = np.log1p(X.artist_n)
    if "duration_ms" in X: X["duration_ms"] = np.log(X.duration_ms)
    for d in decades:
        X[f"dec_{d}"] = (D.decade.values == d).astype(int)
    for c, levels in (("key_cat", range(12)), ("timesig_cat", range(6))):  # Spotify's ranges, fixed
        if c in cats:                                                       # so every fold gets the same columns
            for v in map(str, levels):
                X[f"{c}_{v}"] = (D[c].values == v).astype(int)
    if own:
        r, n = np.zeros(len(A)), np.zeros(len(A))
        for a2, b2 in StratifiedKFold(5, shuffle=True, random_state=seed).split(A, yA):
            r[b2], n[b2] = artist_rate(A.artist.values[a2], yA[a2], A.artist.values[b2])
    else:
        r, n = artist_rate(A.artist.values, yA, D.artist.values)
    X["art_rate"], X["art_n"], X["art_seen"] = r, np.log1p(n), (n > 0).astype(int)
    if X.isna().any().any():
        sys.exit(f"Helper-model inputs have missing values in: {list(X.columns[X.isna().any()])}")
    return X.values


def make_helper(name, seed):
    if name == "mlp":   # small neural network, inputs standardised first
        return make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-3, early_stopping=True,
                                                             max_iter=400, random_state=seed))
    if name == "rf":
        return RandomForestClassifier(500, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    if name == "xgb":
        try:
            from xgboost import XGBClassifier
        except Exception as e:  # on a Mac without libomp the import fails
            sys.exit(f"XGBoost would not load ({e}). On a Mac: brew install libomp. Or leave it off.")
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
                             n_jobs=4, random_state=seed, verbosity=0)
    raise ValueError(name)


def answer_features(A, yA, B, cfg):
    """Add the columns that are learned from the answers (members' record, decade sound).
    Rebuilt from A alone, every time, so held-out rows never contribute their own answers."""
    if cfg["features"].get("collab_members"):
        A, B = member_features(A, yA, A), member_features(A, yA, B)
    if cfg["features"].get("decade_hit_sound"):
        pooled = cfg["features"]["decade_hit_sound"] == "pooled"
        A, B = decade_sound_features(A, yA, A, pooled=pooled), decade_sound_features(A, yA, B, pooled=pooled)
    return A, B


def fit_models(A, yA, B, cols, cats, cfg, seeds, which):
    """Train each model named in `which` on A. Returns {model: hit probabilities for B}."""
    yA = np.asarray(yA)
    A, B = answer_features(A, yA, B, cfg)
    out = {}
    if "cb" in which:
        out["cb"] = fit_catboost(A, yA, B, cols, cats, cfg, seeds)
    helpers = [m for m in which if m != "cb"]
    if helpers:
        decades = sorted(set(A.decade) | set(B.decade))
        XB = numeric_inputs(A, yA, B, cols, cats, decades, False, seeds[0])
        ps = {m: [] for m in helpers}
        for seed in seeds:
            XA = numeric_inputs(A, yA, A, cols, cats, decades, True, seed)
            for m in helpers:
                ps[m].append(make_helper(m, seed).fit(XA, yA).predict_proba(XB)[:, 1])
        out.update({m: np.mean(v, axis=0) for m, v in ps.items()})
    return out


def fit_predict(A, yA, B, cols, cats, cfg, seeds):
    """Train every model switched on, return the plain average of their probabilities for B."""
    P = fit_models(A, yA, B, cols, cats, cfg, seeds, models_on(cfg))
    return blend(P, models_on(cfg), cfg)


def blend(P, which, cfg, idx=slice(None)):
    """Combine the models' probabilities: weighted mean, or weighted mean of the log-odds."""
    post = cfg["post"]
    w = np.array([float(post.get("weights", {}).get(m, 1.0)) for m in which])
    w = w / w.sum()
    X = np.array([P[m][idx] for m in which])
    if post.get("blend", "mean") == "logit":
        X = np.clip(X, 1e-6, 1 - 1e-6)
        z = np.tensordot(w, np.log(X / (1 - X)), axes=1)
        return 1 / (1 + np.exp(-z))
    if post.get("blend", "mean") != "mean":
        sys.exit(f"post.blend must be 'mean' or 'logit', not {post['blend']!r}")
    return np.tensordot(w, X, axes=1)


def smooth(p, B, weight):
    """Blend each probability with the mean for the same artist and decade within B."""
    if not weight:
        return p
    group_mean = pd.Series(p, index=B.index).groupby(B["artist_decade"]).transform("mean").values
    return (1 - weight) * p + weight * group_mean


# ----------------------------------------------------------------------------------
# Scoreboard, with saved held-out predictions (cache/)
# ----------------------------------------------------------------------------------
CACHE = HERE / "cache"


def code_signature():
    """Source of every function that shapes a prediction, plus library versions. Editing any of
    them, or upgrading a library, retires old cache files automatically."""
    import inspect, sklearn, catboost
    h = hashlib.sha1()
    for fn in (thesis_features, member_features, decade_sound_features, prepare, answer_features,
               fit_catboost, train_catboost, artist_rate, numeric_inputs, make_helper, fit_models):
        h.update(inspect.getsource(fn).encode())
    h.update(f"{pd.__version__}|{np.__version__}|{sklearn.__version__}|{catboost.__version__}".encode())
    h.update(json.dumps(AUDIO + SOUND).encode())
    return h.hexdigest()[:12]


def data_signature(train, test, y):
    h = hashlib.sha1()
    for df in (train, test):
        h.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    h.update(np.asarray(y).astype(np.int64).tobytes())
    return h.hexdigest()[:16]


def cache_path(model, cfg, sig, split_seed):
    """One file per model and split. The key holds everything that changes what that model
    learns, so a file is reused only when its predictions would come out the same."""
    key = {"model": model, "features": cfg["features"], "seed": cfg["seeds"][0],
           "folds": cfg["cv"]["folds"], "split_seed": split_seed, "data": sig, "code": code_signature()}
    if model == "cb":
        key["settings"] = cfg["model"]
        key["early_stopping"] = cfg.get("early_stopping")
        key["per_decade"] = cfg.get("model_per_decade", False)
    digest = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return CACHE / f"{model}_s{split_seed}_{digest}.npy"


def cross_validate(train, test, cfg, y=None, repeats=None, quiet=False, split_base=123,
                   use_cache=True, cache_only=False):
    """Repeated stratified k-fold on train. Returns a dict of accuracies, or None when
    cache_only=True and some model has not been run yet."""
    train, test, cols, cats = prepare(train, test, cfg)
    y = train.target.values if y is None else np.asarray(y)
    repeats = repeats or cfg["cv"]["repeats"]
    which = models_on(cfg)
    sig = data_signature(train, test, y)
    W, cut = cfg["post"]["artist_smooth"], cfg["post"].get("threshold", 0.5)
    per_repeat, seen_acc, unseen_acc = [], [], []
    alone = {m: [] for m in which}
    for r in range(repeats):
        split_seed = split_base + r
        folds = list(StratifiedKFold(cfg["cv"]["folds"], shuffle=True, random_state=split_seed).split(train, y))
        P, need = {}, []
        for m in which:
            path = cache_path(m, cfg, sig, split_seed)
            loaded = None
            if use_cache and path.exists():
                try:
                    loaded = np.load(path)
                    if loaded.shape != (len(train),) or np.isnan(loaded).any(): loaded = None
                except Exception:
                    loaded = None   # half-written or damaged file: train again
            if loaded is not None:
                P[m] = loaded
            else:
                need.append(m); P[m] = np.full(len(train), np.nan)
        if need and cache_only:
            return None
        for k, (a, b) in enumerate(folds):
            if need:
                out = fit_models(train.iloc[a], y[a], train.iloc[b], cols, cats, cfg, cfg["seeds"][:1], need)
                for m in need:
                    P[m][b] = out[m]
                if not quiet:
                    print(f"  split {r + 1}/{repeats}, fold {k + 1}/{len(folds)}: trained {', '.join(need)}", flush=True)
        if use_cache and need:
            CACHE.mkdir(exist_ok=True)
            for m in need:   # write to a temporary name, then rename: never a half-written file
                final = cache_path(m, cfg, sig, split_seed)
                tmp = final.with_suffix(f".tmp{np.random.randint(1e9)}.npy")
                np.save(tmp, P[m]); tmp.replace(final)
        correct = np.zeros(len(train), dtype=bool)
        seen = np.zeros(len(train), dtype=bool)
        model_ok = {m: np.zeros(len(train), dtype=bool) for m in which}
        for a, b in folds:
            B = train.iloc[b]
            p = smooth(blend(P, which, cfg, b), B, W)
            correct[b] = (p > cut).astype(int) == y[b]
            seen[b] = B.artist.isin(train.artist.iloc[a]).values
            for m in which:
                model_ok[m][b] = (smooth(P[m][b], B, W) > cut).astype(int) == y[b]
        per_repeat.append(correct.mean())
        seen_acc.append(correct[seen].mean() if seen.any() else float("nan"))
        unseen_acc.append(correct[~seen].mean() if (~seen).any() else float("nan"))
        for m in which:
            alone[m].append(model_ok[m].mean())
    return {"accuracy": float(np.mean(per_repeat)), "spread": float(np.std(per_repeat)),
            "seen_artists": float(np.mean(seen_acc)), "unseen_artists": float(np.mean(unseen_acc)),
            "repeats": repeats, "n_features": len(cols), "per_repeat": [float(v) for v in per_repeat],
            "alone": {m: float(np.mean(v)) for m, v in alone.items()}, "models": which}


def compare(train, test, base_cfg, var_cfg, label):
    """Run CONFIG and CONFIG + change on the scoreboard splits (123-125) and fresh ones (200-202)."""
    sets = {}
    for name, sb in (("scoreboard splits", 123), ("fresh splits", 200)):
        print(f"{name}: current setup ...", flush=True)
        b = cross_validate(train, test, base_cfg, split_base=sb, quiet=True)
        print(f"{name}: with the change ...", flush=True)
        v = cross_validate(train, test, var_cfg, split_base=sb, quiet=True)
        sets[name] = (b, v)
    print(f"\nCHANGE: {label}")
    wins = total = 0
    gains = []
    for name, (b, v) in sets.items():
        g = 100 * (v["accuracy"] - b["accuracy"])
        gains.append(g)
        w = sum(x > y for x, y in zip(v["per_repeat"], b["per_repeat"]))
        wins += w; total += len(b["per_repeat"])
        print(f"  {name:18s} current {b['accuracy']:.4f}  with change {v['accuracy']:.4f}  "
              f"gain {g:+.2f} points  splits won {w}/{len(b['per_repeat'])}")
    need = total - 1 if total >= 4 else total   # 5 of 6 with the usual three repeats
    if all(g > 0 for g in gains) and wins >= need:
        verdict = "KEEP: better on both sets and on nearly every split"
    elif np.mean(gains) <= 0:
        verdict = "DROP: no better on average"
    else:
        verdict = "UNCLEAR: a small gain that does not hold on every split. Do not keep it on this result"
    print(f"  splits won overall {wins}/{total}  ->  {verdict}")
    log_result(f"COMPARE: {label}", sets["scoreboard splits"][1], var_cfg)
    return verdict


def diagnose(train, test, cfg):
    """Three diagnostics on one 5-fold split, written to output/diagnostics.md.
    1. Train vs held-out accuracy. 2. Importance: shuffle one input (or one group of inputs)
    among the held-out songs and measure how far accuracy falls. 3. Calibration: of the songs
    given a probability near x, what share were hits. 1 and 2 use the model's own probabilities
    (before the artist-decade averaging); 3 uses the final ones.
    """
    train, test, cols, cats = prepare(train, test, cfg)
    y = train.target.values
    acc = lambda p, t: float(((p > 0.5).astype(int) == t).mean())
    groups = {
        "GROUP sound (16 Spotify columns incl. decade)": AUDIO,
        "GROUP sound relative to decade": ["dur_vs_decade", "loud_vs_decade", "chorus_share", "atypical_vs_decade", "log_duration", "ts_4"],
        "GROUP title": ["title_len", "title_words", "title_nonascii", "title_digit", "title_apostrophe", "title_bracket"],
        "GROUP artist name shape": ["artist_len", "artist_collab", "artist_nonascii"],
        "GROUP collaboration members": ["member_rate", "member_n"],
        "GROUP everything about the artist": ["artist", "artist_decade", "artist_n", "artist_len", "artist_collab",
                                              "artist_nonascii", "member_rate", "member_n"],
    }
    items = {c: [c] for c in cols}
    items.update({g: [c for c in cs if c in cols] for g, cs in groups.items() if any(c in cols for c in cs)})
    drops = {k: [] for k in items}
    oof, raw, train_acc, held_acc = np.zeros(len(train)), np.zeros(len(train)), [], []
    rng = np.random.default_rng(0)
    for k, (a, b) in enumerate(StratifiedKFold(cfg["cv"]["folds"], shuffle=True, random_state=123).split(train, y)):
        A, B = train.iloc[a], train.iloc[b]
        A, B = answer_features(A, y[a], B, cfg)
        model = train_catboost(A, y[a], cols, cats, cfg, cfg["seeds"][0])
        p = model.predict_proba(B[cols])[:, 1]
        raw[b] = p
        oof[b] = smooth(p, B, cfg["post"]["artist_smooth"])
        train_acc.append(acc(model.predict_proba(A[cols])[:, 1], y[a])); held_acc.append(acc(p, y[b]))
        for name, cs in items.items():
            perm, Bp = rng.permutation(len(B)), B.copy()
            for c in cs:
                Bp[c] = B[c].values[perm]
            drops[name].append(held_acc[-1] - acc(model.predict_proba(Bp[cols])[:, 1], y[b]))
        print(f"  fold {k + 1}: train {train_acc[-1]:.4f}, held-out {held_acc[-1]:.4f}", flush=True)
    out = ["# HitPredict diagnostics", "",
           f"Written {datetime.datetime.now():%Y-%m-%d %H:%M} by `hitpredict.py diagnose`: one 5-fold split, {len(cols)} inputs.", "",
           "## 1. Train vs held-out accuracy", "",
           f"- Songs the model trained on: {np.mean(train_acc):.1%}",
           f"- Held-out songs: {np.mean(held_acc):.1%} (before artist-decade averaging), {acc(oof, y):.1%} (after)", "",
           "| Held-out songs | Accuracy | AUC | Precision | RMSE |", "|---|---|---|---|---|",
           *[f"| {name} | {acc(q, y):.1%} | {roc_auc_score(y, q):.4f} | {y[q > 0.5].mean():.1%} | {np.sqrt(np.mean((q - y) ** 2)):.4f} |"
             for name, q in (("Model alone", raw), ("After artist-decade averaging (what we submit)", oof))], "",
           "AUC: how often a random hit is scored above a random flop. Precision: share of our hit calls",
           "that are hits. RMSE: typical gap between the probability and the 0/1 answer (lower is better).", "",
           "## 2. Importance: accuracy lost when the input is shuffled (points, mean over 5 folds)", "",
           "| Input | Points lost | Lowest fold | Highest fold |", "|---|---|---|---|"]
    for name, d in sorted(drops.items(), key=lambda kv: -np.mean(kv[1])):
        out.append(f"| {name} | {100 * np.mean(d):.2f} | {100 * min(d):.2f} | {100 * max(d):.2f} |")
    out += ["", "## 3. Calibration: predicted probability against what happened (held-out songs)", "",
            "| Predicted | Songs | Mean predicted | Actual hit rate | Our call right |", "|---|---|---|---|---|"]
    for lo in np.arange(0, 1, 0.1):
        m = (oof >= lo) & ((oof < lo + 0.1) | (lo > 0.85))
        if m.any():
            out.append(f"| {lo:.1f}-{lo + 0.1:.1f} | {m.sum()} | {oof[m].mean():.3f} | {y[m].mean():.3f} | "
                       f"{((oof[m] > 0.5).astype(int) == y[m]).mean():.1%} |")
    path = HERE / "output" / "diagnostics.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out[4:]))
    print(f"\nWrote {path}")


LOG = HERE / "experiments_log.csv"
LOG_FIELDS = ["when", "note", "accuracy", "spread", "seen_artists", "unseen_artists",
              "profit_on_5000", "repeats", "config"]


def log_result(note, res, cfg):
    rows = list(csv.DictReader(LOG.open())) if LOG.exists() else []
    row = {"when": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "note": note,
           "accuracy": f"{res['accuracy']:.4f}", "spread": f"{res['spread']:.4f}",
           "seen_artists": f"{res['seen_artists']:.4f}", "unseen_artists": f"{res['unseen_artists']:.4f}",
           "profit_on_5000": round((2 * res["accuracy"] - 1) * 5000), "repeats": res["repeats"],
           "config": json.dumps({k: cfg.get(k) for k in ("features", "model", "post", "ensemble")})}
    with LOG.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if not rows:
            w.writeheader()
        w.writerow(row)
    return rows


# ----------------------------------------------------------------------------------
# Submission file
# ----------------------------------------------------------------------------------
def write_submission(pred, template, out_path):
    """Write 0/1 predictions into a copy of Roberto's template, then check the result."""
    import openpyxl
    wb = openpyxl.load_workbook(template)
    ws = wb.active
    if ws.max_row > len(pred):  # template longer than this test file: clear the leftover rows
        ws.delete_rows(len(pred) + 1, ws.max_row - len(pred))
    for i, v in enumerate(pred, start=1):
        ws.cell(row=i, column=1).value = int(v)
    wb.save(out_path)
    return check_submission(out_path, len(pred))


def check_submission(path, n_expected=5000):
    """Re-open the saved file and test every rule in the brief. Returns a list of problems."""
    import openpyxl
    ws = openpyxl.load_workbook(path).active
    problems = []
    if ws.max_column != 1: problems.append(f"{ws.max_column} columns, need 1")
    if ws.max_row != n_expected: problems.append(f"{ws.max_row} rows, need {n_expected}")
    vals = [ws.cell(row=i, column=1).value for i in range(1, ws.max_row + 1)]
    bad = [i + 1 for i, v in enumerate(vals) if type(v) is not int or v not in (0, 1)]
    if bad: problems.append(f"{len(bad)} cells are not the number 0 or 1 (first: A{bad[0]})")
    return problems


# ----------------------------------------------------------------------------------
# Smoke tests
# ----------------------------------------------------------------------------------
def synthetic(n_train=2000, n_test=200, seed=0):
    """Fake data with the real columns and a planted rule: each artist is all-hit or all-flop."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    artist_id = rng.integers(0, 100, n)
    df = pd.DataFrame({c: rng.random(n) for c in AUDIO})
    df["decade"] = rng.choice([1960, 1970, 1980, 1990, 2000, 2010], n)
    df["duration_ms"] = rng.integers(120_000, 360_000, n)
    df.insert(0, "artist", [f"Artist {i}" for i in artist_id])
    df.insert(0, "track", "**** ****")
    df.insert(0, "id", np.arange(n))
    df["target"] = artist_id % 2
    return df.iloc[:n_train].reset_index(drop=True), df.iloc[n_train:].drop(columns="target").reset_index(drop=True)


def smoke(train, test, cfg):
    fast = json.loads(json.dumps(cfg))
    fast["model"]["iterations"] = 300
    ok = True

    print(f"Models in the average: {', '.join(models_on(fast))} (CatBoost at 300 trees for speed)")
    print("1. Shuffled labels on the real data (pipeline must NOT find a signal)")
    y = np.random.default_rng(0).permutation(train.target.values)
    acc = cross_validate(train, test, fast, y=y, repeats=1, quiet=True, use_cache=False)["accuracy"]
    passed = acc < 0.57
    ok &= passed
    print(f"   accuracy {acc:.3f}; expected about 0.50-0.54 -> {'PASS' if passed else 'FAIL: the pipeline leaks the answer'}")

    print("2. Planted rule in fake data (pipeline MUST find it)")
    s_train, s_test = synthetic()
    acc = cross_validate(s_train, s_test, fast, repeats=1, quiet=True, use_cache=False)["accuracy"]
    passed = acc > 0.95
    ok &= passed
    print(f"   accuracy {acc:.3f}; expected above 0.95 -> {'PASS' if passed else 'FAIL'}")

    print("3. Submission file format on a 200-row fake test file")
    a, b, cols, cats = prepare(s_train, s_test, fast)
    p = smooth(fit_predict(a, a.target.values, b, cols, cats, fast, [1]), b, fast["post"]["artist_smooth"])
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "Team_0.xlsx"
        import openpyxl
        wb = openpyxl.Workbook(); wb.save(out)  # blank stand-in for the template
        problems = write_submission((p > 0.5).astype(int), out, out)
        problems = [x for x in check_submission(out, 200)]
    passed = not problems
    ok &= passed
    print(f"   {'PASS' if passed else 'FAIL: ' + '; '.join(problems)}")
    print("\nAll smoke tests passed." if ok else "\nSMOKE TESTS FAILED. Do not submit.")
    return ok


# ----------------------------------------------------------------------------------
# Data guard: stop loudly on a file that does not look like the brief's
# ----------------------------------------------------------------------------------
def load_data(train_path, test_path):
    train, test = pd.read_excel(train_path), pd.read_excel(test_path)
    need = ["track", "artist"] + AUDIO
    stop, warn = [], []
    for name, df, extra in (("train", train, ["target"]), ("test", test, ["id"])):
        missing = [c for c in need + extra if c not in df.columns]
        if missing: stop.append(f"{name} is missing columns {missing}")
        bad = [c for c in AUDIO if c in df and not pd.api.types.is_numeric_dtype(df[c])]
        if bad: stop.append(f"{name}: these columns are not numbers: {bad}")
        gaps = [c for c in need + extra if c in df and df[c].isna().any()]
        if gaps: stop.append(f"{name}: empty cells in {gaps}")
        inf = [c for c in AUDIO if c in df and pd.api.types.is_numeric_dtype(df[c]) and np.isinf(df[c]).any()]
        if inf: stop.append(f"{name}: infinite values in {inf}")
        if "duration_ms" in df and pd.api.types.is_numeric_dtype(df.duration_ms) and (df.duration_ms <= 0).any():
            stop.append(f"{name}: {(df.duration_ms <= 0).sum()} songs with zero or negative duration_ms")
        new_cols = [c for c in df.columns if c not in need + ["id", "target"]]
        if new_cols: warn.append(f"{name} has columns the model does not use: {new_cols}")
    if not stop:
        if not set(train.target.unique()) <= {0, 1}: stop.append("train target is not only 0/1")
        if test.id.duplicated().any(): stop.append("test has repeated ids")
        new_dec = sorted(set(test.decade) - set(train.decade))
        if new_dec: stop.append(f"test has decades that train does not have: {new_dec}")
        if len(test) != 5000: warn.append(f"test has {len(test)} rows. THE BRIEF ASKS FOR EXACTLY 5,000: "
                                          f"the submission will have {len(test)}. Check with Roberto before uploading.")
    for w in warn: print(f"DATA NOTE: {w}")
    if stop:
        sys.exit("DATA PROBLEM, nothing run:\n  " + "\n  ".join(stop))
    print(f"Data: train {len(train):,} songs ({train.target.mean():.1%} hits), test {len(test):,}, "
          f"decades {[int(d) for d in sorted(train.decade.unique())]}")
    return train, test


# ----------------------------------------------------------------------------------
# Command-line changes to CONFIG
# ----------------------------------------------------------------------------------
def set_path(cfg, path, value):
    keys, d = path.split("."), cfg
    for k in keys[:-1]:
        if not isinstance(d.get(k), dict):
            sys.exit(f"--set {path}: CONFIG has no section '{k}'")
        d = d[k]
    if keys[-1] not in d and keys[0] != "model":  # model.* passes any CatBoost setting through
        sys.exit(f"--set {path}: unknown setting '{keys[-1]}'. Known here: {sorted(d)}")
    if keys[-1] in d:
        old = d[keys[-1]]
        kind = lambda v: "switch (true/false)" if isinstance(v, bool) else "number" if isinstance(v, (int, float)) \
            else "list" if isinstance(v, list) else "section" if isinstance(v, dict) else "text"
        ok = kind(old) == kind(value) or (path == "features.decade_hit_sound" and value in (True, False, "pooled"))
        if not ok:
            sys.exit(f"--set {path}: expects a {kind(old)} (now {json.dumps(old)}), got {json.dumps(value)}")
        if isinstance(old, int) and not isinstance(old, bool) and isinstance(value, float) and path.startswith(("cv.", "model.iterations", "model.depth")):
            sys.exit(f"--set {path}: expects a whole number")
    d[keys[-1]] = value


def parse_value(text):
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return json.loads(text)
    except ValueError:
        return text


def apply_changes(cfg, args):
    """CONFIG + preset + flags. Returns (new config, a short description of the flags)."""
    cfg, said = copy.deepcopy(cfg), []
    for path, value in PRESETS[args.preset].items():
        set_path(cfg, path, value)
    both_ways = {n for m in args.without or [] for n in m.split(",")} & {n for m in args.with_ or [] for n in m.split(",")}
    if both_ways: sys.exit(f"--with and --without both name {sorted(both_ways)}: pick one")
    for m in args.without or []:
        for name in m.split(","):
            if name not in HELPERS: sys.exit(f"--without {name}: helper models are {HELPERS} (CatBoost is always in)")
            cfg["ensemble"][name] = False; said.append(f"without {name}")
    for m in args.with_ or []:
        for name in m.split(","):
            if name not in HELPERS: sys.exit(f"--with {name}: helper models are {HELPERS}")
            cfg["ensemble"][name] = True; said.append(f"with {name}")
    known = set(thesis_features(*_tiny_frames()))
    for name in args.feature or []:
        if name not in known: sys.exit(f"--feature {name}: not defined. Run `features` to list them.")
        if name not in cfg["features"]["thesis"]:
            cfg["features"]["thesis"] = cfg["features"]["thesis"] + [name]
        said.append(f"+{name}")
    for name in args.no_feature or []:
        if name in cfg["features"] and name != "thesis":
            sys.exit(f"--no-feature {name}: that is a feature group; use --set features.{name}=false")
        if name not in cfg["features"]["thesis"]: sys.exit(f"--no-feature {name}: it is not on. Run `features` to see what is.")
        cfg["features"]["thesis"] = [f for f in cfg["features"]["thesis"] if f != name]
        said.append(f"-{name}")
    for item in args.set or []:
        if "=" not in item: sys.exit(f"--set {item}: write it as PATH=VALUE, e.g. model.depth=5")
        path, value = item.split("=", 1)
        set_path(cfg, path, parse_value(value)); said.append(f"{path}={value}")
    if args.preset != "submit":
        said.insert(0, f"preset {args.preset}")
    return cfg, ", ".join(said)


def _tiny_frames():
    tr, te = synthetic(20, 5)
    both = pd.concat([tr.drop(columns="target"), te], ignore_index=True)
    return tr, both


def list_features(cfg):
    on = set(cfg["features"]["thesis"])
    print("FEATURES (add with --feature NAME, remove with --no-feature NAME)")
    for name in thesis_features(*_tiny_frames()):
        print(f"  [{'on ' if name in on else 'off'}] {name}")
    print("\nFEATURE GROUPS (switch with --set features.NAME=true/false)")
    for k, v in cfg["features"].items():
        if k != "thesis": print(f"  features.{k} = {json.dumps(v)}")
    print("\nMODELS IN THE AVERAGE (CatBoost always; --with / --without the others)")
    for m in HELPERS: print(f"  [{'on ' if cfg['ensemble'][m] else 'off'}] {m}")
    print("\nSETTINGS (--set PATH=VALUE; model.* takes any CatBoost setting, e.g. model.l2_leaf_reg=5)")
    for sec in ("model", "post", "cv"):
        for k, v in cfg[sec].items(): print(f"  {sec}.{k} = {json.dumps(v)}")
    print(f"\nPRESETS (--preset NAME): {', '.join(PRESETS)}")


# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["smoke", "cv", "compare", "predict", "check", "diagnose", "features"])
    ap.add_argument("--note", default="", help="what this run tests (goes in the log)")
    ap.add_argument("--quick", action="store_true", help="cv: one split instead of three")
    ap.add_argument("--file", help="check: path of a submission file to verify")
    ap.add_argument("--preset", default="submit", choices=list(PRESETS))
    ap.add_argument("--with", dest="with_", action="append", metavar="MODEL", help="switch a helper model on")
    ap.add_argument("--without", action="append", metavar="MODEL", help="switch a helper model off")
    ap.add_argument("--feature", action="append", metavar="NAME", help="add a feature")
    ap.add_argument("--no-feature", action="append", metavar="NAME", help="remove a feature")
    ap.add_argument("--set", action="append", metavar="PATH=VALUE", help="change any CONFIG value")
    ap.add_argument("--team", help="predict: team number, if CONFIG still says X")
    ap.add_argument("--train", default=str(HERE / "data" / "train.xlsx"))
    ap.add_argument("--test", default=str(HERE / "data" / "test.xlsx"))
    args = ap.parse_args()

    if args.command == "check":
        problems = check_submission(args.file or HERE / "output" / f"Team_{CONFIG['team_number']}.xlsx")
        print("Format check: " + ("PASS" if not problems else "FAIL: " + "; ".join(problems)))
        sys.exit(1 if problems else 0)

    cfg, said = apply_changes(CONFIG, args)
    if args.command == "features":
        return list_features(cfg)
    if said:
        print(f"Changes to CONFIG for this run: {said}")
    print(f"Models in the average: {', '.join(models_on(cfg))}")
    train, test = load_data(args.train, args.test)

    if args.command == "smoke":
        sys.exit(0 if smoke(train, test, cfg) else 1)

    if args.command == "compare":
        if not said or said.startswith("preset") and "," not in said:
            sys.exit("Say what to compare: e.g. compare --without rf, or compare --feature atypical_vs_decade")
        base, _ = apply_changes(CONFIG, argparse.Namespace(preset=args.preset, with_=None, without=None,
                                                           feature=None, no_feature=None, set=None))
        if any(item.split("=")[0].startswith(("cv.", "seeds")) for item in args.set or []):
            sys.exit("compare: cv.* and seeds change how the test is run, not the model. Use them with "
                     "--preset or in CONFIG so both sides get them.")
        if base == cfg:
            sys.exit("compare: those flags change nothing (already the current setup). Run `features` to see what is on.")
        compare(train, test, base, cfg, args.note or said)
        return

    if args.command == "cv":
        if not args.note:
            sys.exit('Give the run a note: --note "what I changed"')
        res = cross_validate(train, test, cfg, repeats=1 if args.quick else None)
        log_result(args.note + (f" [{said}]" if said else "") + (" [quick]" if args.quick else ""), res, cfg)
        print(f"\n{args.note}")
        print(f"  accuracy        {res['accuracy']:.4f}  (spread across splits ±{res['spread']:.4f})")
        print(f"  seen artists    {res['seen_artists']:.4f}")
        print(f"  unseen artists  {res['unseen_artists']:.4f}")
        print(f"  each model alone: " + ", ".join(f"{m} {a:.4f}" for m, a in res["alone"].items()))
        print(f"  profit on 5,000 about {round((2 * res['accuracy'] - 1) * 5000)} EUR")
        print("  To judge a change, use `compare` with its flags: it tests it on two sets of splits.")
        return

    if args.command == "diagnose":
        return diagnose(train, test, cfg)

    if args.command == "predict":
        cut = cfg["post"].get("threshold", 0.5)
        tr, te, cols, cats = prepare(train, test, cfg)
        which = models_on(cfg)
        P = fit_models(tr, tr.target.values, te, cols, cats, cfg, cfg["seeds"], which)
        p = smooth(blend(P, which, cfg), te, cfg["post"]["artist_smooth"])
        pred = (p > cut).astype(int)
        outdir = HERE / "output"; outdir.mkdir(exist_ok=True)
        team = args.team or cfg["team_number"]
        versions = [int(m.group(1)) for f in outdir.glob(f"Team_{team}_v*.xlsx")
                    if (m := re.fullmatch(rf"Team_{re.escape(str(team))}_v(\d+)\.xlsx", f.name))]
        v = max(versions, default=0) + 1
        out = outdir / f"Team_{team}_v{v}.xlsx"
        problems = write_submission(pred, HERE / "data" / "Team_1_template.xlsx", out)
        cv = cross_validate(train, test, cfg, quiet=True, cache_only=True)
        record = {"version": v, "written": datetime.datetime.now().isoformat(timespec="seconds"),
                  "changes": said or "none (CONFIG as written)", "models": which,
                  "cv_accuracy": round(cv["accuracy"], 4) if cv else "not run for this setup (run cv first)",
                  "rows": int(len(pred)), "predicted_hits": round(float(pred.mean()), 4),
                  "borderline_0.4_0.6": int(((p > 0.4) & (p < 0.6)).sum()),
                  "data": data_signature(train, test, train.target.values), "format_problems": problems,
                  "config": {k: cfg.get(k) for k in ("features", "ensemble", "model", "post", "seeds")}}
        (outdir / f"Team_{team}_v{v}.json").write_text(json.dumps(record, indent=1, default=str))
        pd.DataFrame({"id": test.id, "artist": test.artist, "p_hit": p.round(4), "prediction": pred,
                      **{f"p_{m}": P[m].round(4) for m in which}}).to_csv(outdir / f"Team_{team}_v{v}_detail.csv", index=False)
        print(f"Wrote {out.name} (+ .json record, _detail.csv): {len(pred)} rows, {pred.mean():.1%} predicted hits "
              f"(train has {train.target.mean():.1%})")
        print(f"Cross-validated accuracy of this setup: {record['cv_accuracy']}")
        print(f"Borderline songs (probability 0.4-0.6): {record['borderline_0.4_0.6']}")
        print("Format check: " + ("PASS" if not problems else "FAIL: " + "; ".join(problems)))
        if problems:
            print("NOT copied to the upload file: fix the format problems first.")
        elif str(team) == "X":
            print("NOT copied to an upload file: no team number yet. Rerun with --team N (or set team_number in CONFIG).")
        elif args.preset == "fast":
            print("NOT copied to the upload file: the fast preset is for checks, not submissions.")
        else:
            upload = outdir / f"Team_{team}.xlsx"
            shutil.copyfile(out, upload)
            print(f"UPLOAD FILE {upload.name} is now version {v} ({said or 'CONFIG as written'}).")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
