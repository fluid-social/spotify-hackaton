# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "openpyxl", "scikit-learn", "catboost"]
# ///
"""HitPredict pipeline (IESE Business Analytics hackathon, Session 8).

Run from this folder with uv (it installs what is needed on first use):

    uv run hitpredict.py smoke                      # three self-checks, ~2 min
    uv run hitpredict.py cv --note "what I changed" # scoreboard, logged to experiments_log.csv
    uv run hitpredict.py cv --quick --note "..."    # one split instead of three, for a first look
    uv run hitpredict.py predict                    # fit on all of train, write output/Team_<n>.xlsx
    uv run hitpredict.py diagnose                   # what drives the model, calibration, overfitting gap

To test an idea: change ONE thing in CONFIG below (or add a feature in `thesis_features`
and switch it on), run `cv` with a note, and compare with the baseline line it prints.
Rule: keep a change only if it gains more than ~0.5 points over the baseline. Smaller
differences are noise on 10,000 songs.
"""
import argparse, csv, datetime, json, re, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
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
    },
    # Tier 2: model settings (CatBoost gradient boosting)
    "model": {"iterations": 1500, "learning_rate": 0.03, "depth": 6},
    # Tier 3: after the model. Blend each song's probability with the average for
    # the same artist and decade among the songs being scored. 0 = off, 1 = full average.
    "post": {"artist_smooth": 1.0},
    # Tier 4: seeds. Not something to tune: CV uses the first one, `predict` averages all.
    "seeds": [1, 2, 3],
    # Scoreboard: 5-fold cross-validation, repeated with different splits
    "cv": {"folds": 5, "repeats": 3},
}

AUDIO = ["decade", "danceability", "energy", "key", "loudness", "mode", "speechiness",
         "acousticness", "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
         "time_signature", "chorus_hit", "sections"]
COLLAB = r"feat|&|,| x | with "
SOUND = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "chorus_hit", "sections"]
MEMBER_SPLIT = r"\s+(?:featuring|feat\.?|ft\.?|with|x|and)\s+|\s*&\s*|\s*,\s*"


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
    return {
        "atypical_vs_decade": pd.Series(np.sqrt((z ** 2).sum(axis=1)), index=df.index),
        # Sachin's three (02_models.ipynb): alternate-version marker, log length, 4/4 flag
        "title_bracket": title.str.contains(r"[\(\[]| - ").astype(int),
        "log_duration": np.log(df.duration_ms),
        "ts_4": (df.time_signature == 4).astype(int),
        # title characters that survive the * masking: accented/non-English letters, digits, apostrophes
        "title_nonascii": title.map(lambda s: int(any(ord(c) > 127 for c in s))),
        "title_digit": title.str.contains(r"\d").astype(int),
        "title_apostrophe": title.str.contains("'").astype(int),
        # song length relative to what was normal in its decade
        "dur_vs_decade": df.duration_ms / df.decade.map(by_decade.duration_ms.median()),
        # loudness relative to its decade (records got louder over time)
        "loud_vs_decade": df.loudness - df.decade.map(by_decade.loudness.median()),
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


# ----------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------
def prepare(train, test, cfg):
    """Add feature columns to both files. Returns (train, test, columns, categorical columns)."""
    f = cfg["features"]
    train, test = train.copy(), test.copy()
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
    if f["artist_cat"]: cols.append("artist"); cats.append("artist")
    if f["artist_decade_cat"]: cols.append("artist_decade"); cats.append("artist_decade")
    return train, test, cols, cats


# ----------------------------------------------------------------------------------
# Model and post-processing
# ----------------------------------------------------------------------------------
def fit_predict(A, yA, B, cols, cats, cfg, seeds):
    """Train on A, return hit probabilities for B, averaged over the seeds given."""
    if cfg["features"].get("collab_members"):
        A, B = member_features(A, yA, A), member_features(A, yA, B)
    out = []
    for seed in seeds:
        model = CatBoostClassifier(**cfg["model"], random_seed=seed, cat_features=cats,
                                   verbose=0, allow_writing_files=False)
        model.fit(A[cols], yA)
        out.append(model.predict_proba(B[cols])[:, 1])
    return np.mean(out, axis=0)


def smooth(p, B, weight):
    """Blend each probability with the mean for the same artist and decade within B."""
    if not weight:
        return p
    group_mean = pd.Series(p, index=B.index).groupby(B["artist_decade"]).transform("mean").values
    return (1 - weight) * p + weight * group_mean


# ----------------------------------------------------------------------------------
# Scoreboard
# ----------------------------------------------------------------------------------
def cross_validate(train, test, cfg, y=None, repeats=None, quiet=False):
    """Repeated stratified k-fold on train. Returns a dict of accuracies."""
    train, test, cols, cats = prepare(train, test, cfg)
    y = train.target.values if y is None else y
    repeats = repeats or cfg["cv"]["repeats"]
    per_repeat, seen_acc, unseen_acc = [], [], []
    for r in range(repeats):
        folds = StratifiedKFold(cfg["cv"]["folds"], shuffle=True, random_state=123 + r)
        correct = np.zeros(len(train), dtype=bool)
        seen = np.zeros(len(train), dtype=bool)
        for k, (a, b) in enumerate(folds.split(train, y)):
            A, B = train.iloc[a], train.iloc[b]
            p = smooth(fit_predict(A, y[a], B, cols, cats, cfg, cfg["seeds"][:1]), B,
                       cfg["post"]["artist_smooth"])
            correct[b] = (p > 0.5).astype(int) == y[b]
            seen[b] = B.artist.isin(A.artist).values
            if not quiet:
                print(f"  split {r + 1}/{repeats}, fold {k + 1}/{cfg['cv']['folds']}: "
                      f"{correct[b].mean():.4f}", flush=True)
        per_repeat.append(correct.mean())
        seen_acc.append(correct[seen].mean() if seen.any() else float("nan"))
        unseen_acc.append(correct[~seen].mean() if (~seen).any() else float("nan"))
    return {"accuracy": float(np.mean(per_repeat)), "spread": float(np.std(per_repeat)),
            "seen_artists": float(np.mean(seen_acc)), "unseen_artists": float(np.mean(unseen_acc)),
            "repeats": repeats, "n_features": len(cols)}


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
        if cfg["features"].get("collab_members"):
            A, B = member_features(A, y[a], A), member_features(A, y[a], B)
        model = CatBoostClassifier(**cfg["model"], random_seed=cfg["seeds"][0], cat_features=cats,
                                   verbose=0, allow_writing_files=False).fit(A[cols], y[a])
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
           "config": json.dumps({k: cfg[k] for k in ("features", "model", "post")})}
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

    print("1. Shuffled labels on the real data (pipeline must NOT find a signal)")
    y = np.random.default_rng(0).permutation(train.target.values)
    acc = cross_validate(train, test, fast, y=y, repeats=1, quiet=True)["accuracy"]
    passed = acc < 0.57
    ok &= passed
    print(f"   accuracy {acc:.3f}; expected about 0.50-0.54 -> {'PASS' if passed else 'FAIL: the pipeline leaks the answer'}")

    print("2. Planted rule in fake data (pipeline MUST find it)")
    s_train, s_test = synthetic()
    acc = cross_validate(s_train, s_test, fast, repeats=1, quiet=True)["accuracy"]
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
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["smoke", "cv", "predict", "check", "diagnose"])
    ap.add_argument("--note", default="", help="what this run tests (goes in the log)")
    ap.add_argument("--quick", action="store_true", help="cv: one split instead of three")
    ap.add_argument("--file", help="check: path of a submission file to verify")
    args = ap.parse_args()

    train = pd.read_excel(HERE / "data" / "train.xlsx")
    test = pd.read_excel(HERE / "data" / "test.xlsx")
    cfg = CONFIG

    if args.command == "smoke":
        sys.exit(0 if smoke(train, test, cfg) else 1)

    if args.command == "cv":
        if not args.note:
            sys.exit('Give the run a note: --note "what I changed"')
        res = cross_validate(train, test, cfg, repeats=1 if args.quick else None)
        previous = log_result(args.note + (" [quick]" if args.quick else ""), res, cfg)
        print(f"\n{args.note}")
        print(f"  accuracy        {res['accuracy']:.4f}  (spread across splits ±{res['spread']:.4f})")
        print(f"  seen artists    {res['seen_artists']:.4f}")
        print(f"  unseen artists  {res['unseen_artists']:.4f}")
        print(f"  profit on 5,000 about {round((2 * res['accuracy'] - 1) * 5000)} EUR")
        if previous:
            base = float(previous[0]["accuracy"])
            diff = (res["accuracy"] - base) * 100
            verdict = "KEEP (clears 0.5)" if diff > 0.5 else "worse" if diff < -0.5 else "noise, do not keep on this alone"
            print(f"  vs baseline '{previous[0]['note']}' ({base:.4f}): {diff:+.2f} points -> {verdict}")
        return

    if args.command == "diagnose":
        return diagnose(train, test, cfg)

    if args.command == "predict":
        tr, te, cols, cats = prepare(train, test, cfg)
        p = smooth(fit_predict(tr, tr.target.values, te, cols, cats, cfg, cfg["seeds"]), te,
                   cfg["post"]["artist_smooth"])
        pred = (p > 0.5).astype(int)
        out = HERE / "output" / f"Team_{cfg['team_number']}.xlsx"
        problems = write_submission(pred, HERE / "data" / "Team_1_template.xlsx", out)
        pd.DataFrame({"id": test.id, "artist": test.artist, "p_hit": p.round(4), "prediction": pred}).to_csv(
            HERE / "output" / "predictions_detail.csv", index=False)
        print(f"Wrote {out.name}: {len(pred)} rows, {pred.mean():.1%} predicted hits (train has {train.target.mean():.1%})")
        print(f"Borderline songs (probability 0.4-0.6): {((p > 0.4) & (p < 0.6)).sum()}")
        print("Format check: " + ("PASS" if not problems else "FAIL: " + "; ".join(problems)))
        sys.exit(1 if problems else 0)

    if args.command == "check":
        problems = check_submission(args.file or HERE / "output" / f"Team_{cfg['team_number']}.xlsx")
        print("Format check: " + ("PASS" if not problems else "FAIL: " + "; ".join(problems)))
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
