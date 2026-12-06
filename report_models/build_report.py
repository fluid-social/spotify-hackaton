"""Build the model-training slide report: report_models/report.html -> PDF via report_models/render.js.
Inputs: report_models/figs/m01..m23.png (notebook 02 figures) and report_models/numbers.json (notebook results)."""
import json

d = json.load(open("report_models/numbers.json"))
R, CV, B, T, CM = d["RESULTS"], d["cv"], d["best"], d["test"], d["cm"]
f3 = lambda v: f"{v:.3f}"
pc = lambda v: f"{v:.1%}"


def hist_at(h, x):
    H = d[h]; i = H["x"].index(x); return {k: v[i] for k, v in H.items()}


def best_of(h, key="val_auc"):
    H = d[h]; i = max(range(len(H[key])), key=lambda j: H[key][j]); return {k: v[i] for k, v in H.items()}


def cm_note(name):
    (tn, fp), (fn, tp) = CM[name]
    return (f"Of 2,000 validation songs, {tp} hits and {tn} non-hits are classified correctly. "
            f"{fp} non-hits are wrongly flagged as hits and {fn} hits are missed.")


def val_note(name):
    r = R[name]
    return (f"Validation AUC <b>{f3(r['AUC'])}</b>, accuracy <b>{pc(r['Accuracy'])}</b>, RMSE {f3(r['RMSE'])}, "
            f"log loss {f3(r['LogLoss'])}. Precision {pc(r['Precision'])}, recall {pc(r['Recall'])}.")


def gap_note(name):
    r = R[name]; g = r["Train AUC"] - r["AUC"]
    if g > 0.05: return f"Train AUC {f3(r['Train AUC'])} vs validation {f3(r['AUC'])}: a gap of {g:+.3f}, a clear sign of overfitting."
    return f"Train AUC {f3(r['Train AUC'])} vs validation {f3(r['AUC'])} (gap {g:+.3f}): no harmful overfitting."


def top_imp(k, n=4):
    items = sorted(d[k].items(), key=lambda t: -t[1])[:n]
    return ", ".join(f"{f} ({v:.3f})" for f, v in items)


lr_last, lr_first = hist_at("hist_lr", 60), hist_at("hist_lr", 1)
rf10, rf200, rf500 = hist_at("hist_rf", 10), hist_at("hist_rf", 200), hist_at("hist_rf", 500)
gb_best = best_of("hist_gb"); gb_last = {k: v[-1] for k, v in d["hist_gb"].items()}
mlp_best = best_of("hist_mlp"); mlp_last = {k: v[-1] for k, v in d["hist_mlp"].items()}
leaf = d["hist_leaf"]; alpha = d["hist_alpha"]; hc = d["hist_c"]
cv_order = sorted(CV, key=lambda m: -CV[m]["AUC_mean"])

S = []
S.append(dict(kind="title"))
S.append(dict(kind="exec"))
S.append(dict(kind="setup"))

# ---------------- Logistic regression
S.append(dict(kind="wide", sec="1 · Logistic Regression", fig="m01",
              title="Logistic regression learns fast and then plateaus, with no sign of overfitting",
              notes=[("What the chart shows", "The model trained by stochastic gradient descent, one pass over the 8,000 training songs per epoch. Blue = training data, orange = validation data."),
                     ("AUC", f"Validation AUC climbs from {f3(lr_first['val_auc'])} after epoch 1 to {f3(lr_last['val_auc'])} after 60 epochs; almost all of the gain comes in the first 20."),
                     ("RMSE and log loss", f"Both fall smoothly and flatten (validation RMSE {f3(lr_first['val_rmse'])} → {f3(lr_last['val_rmse'])}). The curves never turn back up, so more training does no harm."),
                     ("Validation above train", "The artist hit rate is computed out-of-fold on training rows, which makes them deliberately noisier. Validation rows look easier, for every model.")],
              take="A simple linear model converges quickly but hits its ceiling early."))
S.append(dict(kind="wide", sec="1 · Logistic Regression", fig="m02",
              title="Regularisation barely matters once it is not extreme",
              notes=[("What the chart shows", "AUC and RMSE for 13 values of C, the inverse penalty strength (small C = strong shrinkage of coefficients)."),
                     ("Strong penalty hurts", f"At C = 0.0001 validation AUC is only {f3(hc['val_auc'][0])}: the coefficients are squeezed too close to zero."),
                     ("Plateau", f"From C ≈ 0.03 upward AUC is flat at about {f3(max(hc['val_auc']))}. The chosen C = {B['C']:.2f} sits on this plateau.")],
              take="With 21 features and 8,000 songs there is little overfitting for the penalty to prevent."))
S.append(dict(kind="dash", sec="1 · Logistic Regression", fig="m03", name="Logistic Regression",
              title=f"Logistic regression: validation AUC {f3(R['Logistic Regression']['AUC'])}, accuracy {pc(R['Logistic Regression']['Accuracy'])}"))
S.append(dict(kind="side", sec="1 · Logistic Regression", fig="m04",
              title="The artist's track record dominates; instrumental and older songs are penalised",
              notes=[("What the chart shows", "Coefficients on standardised features: the change in log-odds of a hit for a one-standard-deviation increase. Green raises the odds, red lowers them."),
                     ("Largest effect", "artist_rate (+1.41): one SD higher multiplies the odds of a hit by about 4.1."),
                     ("Negative drivers", "instrumentalness (−0.70), decade (−0.67, later decades have lower hit rates), acousticness (−0.41), energy (−0.39), sections, alternate-version titles."),
                     ("Positive drivers", "collab (+0.55), loudness (+0.53), danceability (+0.47)."),
                     ("Caveat", "A linear model can only give energy one direction; the EDA showed it actually has a middle sweet spot.")],
              take="Coefficients agree with the EDA and give an easily explained story for each feature."))

# ---------------- Random forest
S.append(dict(kind="wide", sec="2 · Random Forest", fig="m05",
              title="Adding trees helps up to about 200; the forest memorises its training data",
              notes=[("What the chart shows", "Metrics as the forest grows from 10 to 500 trees (min_samples_leaf = 3)."),
                     ("Validation", f"AUC rises from {f3(rf10['val_auc'])} with 10 trees to {f3(rf200['val_auc'])} at 200 and {f3(rf500['val_auc'])} at 500: almost flat after 200."),
                     ("Training", f"Training AUC is {f3(rf500['train_auc'])} and accuracy {pc(rf500['train_acc'])}. Each tree fits its bootstrap sample almost perfectly."),
                     ("RMSE", f"Validation RMSE settles at {f3(rf500['val_rmse'])}; more trees mainly make predictions smoother.")],
              take="Judge a forest on validation or out-of-bag scores; its training scores are meaninglessly optimistic."))
S.append(dict(kind="side", sec="2 · Random Forest", fig="m06", ratio="wide2",
              title="Out-of-bag scores track validation, confirming the forest's free internal check",
              notes=[("What the chart shows", "Validation AUC vs out-of-bag (OOB) AUC, where each training song is scored only by trees that never saw it."),
                     ("Reading", f"OOB AUC rises from {f3(d['oob'][0])} to {f3(d['oob'][-1])} and flattens in step with validation AUC."),
                     ("Why OOB is lower", "OOB uses the noisier out-of-fold artist rate on training rows and only about a third of the trees per song, so it sits slightly below validation."),
                     ("Use", "OOB gives a reliable estimate without holding out data, useful when every song counts.")],
              take="Both checks agree that around 200–500 trees is enough."))
S.append(dict(kind="wide", sec="2 · Random Forest", fig="m07",
              title="Small leaves overfit the training data but still validate best",
              notes=[("What the chart shows", "AUC and RMSE as the minimum number of songs allowed in a leaf grows from 1 to 50."),
                     ("Overfitting", f"With 1-song leaves training AUC is {f3(leaf['train_auc'][0])}; at 50 it drops to {f3(leaf['train_auc'][-1])}, closing the gap."),
                     ("Validation", f"Validation AUC peaks at {f3(max(leaf['val_auc']))} with leaves of {B['leaf']} songs and slowly declines to {f3(leaf['val_auc'][-1])} at 50.")],
              take=f"min_samples_leaf = {B['leaf']} is chosen. Averaging hundreds of trees tolerates deep individual trees."))
S.append(dict(kind="dash", sec="2 · Random Forest", fig="m08", name="Random Forest",
              title=f"Random forest: the best validation AUC ({f3(R['Random Forest']['AUC'])}), but the most overfit model"))
S.append(dict(kind="side", sec="2 · Random Forest", fig="m09",
              title="The forest leans on artist history, then instrumentalness and decade",
              notes=[("What the chart shows", "Permutation importance: how much validation AUC drops when one feature's values are shuffled. Error bars = spread over 5 shuffles."),
                     ("Top features", top_imp("imp_rf")),
                     ("Reading", "Shuffling artist_rate costs about 0.19 AUC, roughly eight times more than any other feature."),
                     ("Low importance", "Features with near-zero bars (bracket, sections, liveness) can be shuffled without hurting the forest, partly because correlated features cover for them.")],
              take="Without artist history the forest would lose most of its edge over the audio-only baseline."))

# ---------------- Gradient boosting
S.append(dict(kind="wide", sec="3 · Gradient Boosting", fig="m10",
              title=f"Gradient boosting peaks after about {B['iter']} rounds, then starts to overfit",
              notes=[("What the chart shows", "Metrics after every boosting round up to 1,000 (learning rate 0.05). The dashed line marks the round with the lowest validation log loss."),
                     ("Training", f"Training AUC keeps rising to {f3(gb_last['train_auc'])} and training log loss keeps falling: the model eventually memorises the data."),
                     ("Validation", f"Validation AUC peaks at {f3(gb_best['val_auc'])} near round {gb_best['x']}, then drifts down to {f3(gb_last['val_auc'])}; validation log loss rises from its minimum."),
                     ("Early stopping", f"The final model stops at round {B['iter']}, before the curves diverge.")],
              take="This is the textbook case for early stopping: same model, better generalisation, ten times less training."))
S.append(dict(kind="wide", sec="3 · Gradient Boosting", fig="m11",
              title="Smaller learning rates learn slower but reach the same peak",
              notes=[("What the chart shows", "Validation AUC and log loss over 800 rounds for learning rates 0.02, 0.05, 0.1 and 0.2."),
                     ("Speed", "Higher learning rates reach their best score in fewer rounds, but then overfit sooner and faster (log loss climbs steeply)."),
                     ("Peak", "All four reach a similar best AUC; 0.02 and 0.05 hold that level over a much wider range of rounds, which makes them safer.")],
              take="A learning rate of 0.05 with early stopping is a good balance of speed and stability."))
S.append(dict(kind="dash", sec="3 · Gradient Boosting", fig="m12", name="Gradient Boosting",
              title=f"Gradient boosting: AUC {f3(R['Gradient Boosting']['AUC'])}, the lowest RMSE and log loss of all four models"))
S.append(dict(kind="side", sec="3 · Gradient Boosting", fig="m13",
              title="Boosting also uses whether the artist is known at all",
              notes=[("What the chart shows", "Permutation importance on the validation set (drop in AUC when the feature is shuffled)."),
                     ("Top features", top_imp("imp_gb")),
                     ("Difference from the forest", "artist_seen ranks third here: the model treats 'new artist' as information in itself, not just a missing rate."),
                     ("Audio features", "instrumentalness, acousticness and danceability are the most useful audio features.")],
              take="Same story as the forest, with a cleaner use of the artist features."))

# ---------------- MLP
S.append(dict(kind="wide", sec="4 · MLP (neural network)", fig="m14",
              title=f"The neural network peaks after {B['mlp_epoch']} epochs and then overfits steadily",
              notes=[("What the chart shows", "Metrics after each epoch for a 64–32 unit network trained with Adam (weight decay 0.001). Dashed line = best validation AUC."),
                     ("Peak", f"Validation AUC is best at epoch {mlp_best['x']} ({f3(mlp_best['val_auc'])}), validation RMSE {f3(mlp_best['val_rmse'])}."),
                     ("Overfitting", f"By epoch 120 training AUC reaches {f3(mlp_last['train_auc'])} while validation AUC falls to {f3(mlp_last['val_auc'])} and validation log loss rises sharply."),
                     ("Implication", "With 8,000 songs the network memorises quickly; early stopping and stronger weight decay are essential.")],
              take="Classic overfitting signature: the training curves keep improving long after validation has peaked."))
S.append(dict(kind="wide", sec="4 · MLP (neural network)", fig="m15",
              title="Much stronger weight decay makes the network generalise better",
              notes=[("What the chart shows", "AUC and RMSE across weight-decay strengths (alpha) from 0.00001 to 10, each with built-in early stopping."),
                     ("Best value", f"Validation AUC peaks at {f3(max(alpha['val_auc']))} with alpha = {B['alpha']:g}, inside the tested range. Above that the model underfits (AUC {f3(alpha['val_auc'][-1])} at 10)."),
                     ("Overfitting closes", f"At alpha = 1 training AUC ({f3(alpha['train_auc'][alpha['x'].index(1.0)])}) drops below validation, so the network no longer memorises.")],
              take=f"The final MLP uses {B['mlp_cfg']}."))
S.append(dict(kind="dash", sec="4 · MLP (neural network)", fig="m16", name="MLP",
              title=f"MLP: the highest accuracy and recall on validation, AUC {f3(R['MLP']['AUC'])}"))
S.append(dict(kind="side", sec="4 · MLP (neural network)", fig="m17",
              title="The network relies on artist history, decade and collaborations",
              notes=[("What the chart shows", "Permutation importance on the validation set."),
                     ("Top features", top_imp("imp_mlp")),
                     ("Difference", "Decade matters more for the MLP than for the trees, and loudness appears in its top six."),
                     ("Interpretability", "Unlike the linear model, the network gives no coefficients, so permutation importance is the main way to explain it.")],
              take="All three non-linear models agree on the same few drivers."))

# ---------------- Comparison
r = R
S.append(dict(kind="wide", sec="5 · Model comparison", fig="m18",
              title="On the single validation split the three non-linear models are almost tied",
              notes=[("AUC", f"Random forest {f3(r['Random Forest']['AUC'])}, gradient boosting {f3(r['Gradient Boosting']['AUC'])}, MLP {f3(r['MLP']['AUC'])}, logistic regression {f3(r['Logistic Regression']['AUC'])}."),
                     ("Accuracy", f"MLP {pc(r['MLP']['Accuracy'])}, gradient boosting {pc(r['Gradient Boosting']['Accuracy'])}, random forest {pc(r['Random Forest']['Accuracy'])}, logistic regression {pc(r['Logistic Regression']['Accuracy'])}."),
                     ("RMSE", f"Gradient boosting has the lowest error ({f3(r['Gradient Boosting']['RMSE'])}), i.e. the most accurate probabilities; logistic regression the highest ({f3(r['Logistic Regression']['RMSE'])})."),
                     ("Fit time", "All train in under 2 seconds; logistic regression in a fraction of a second.")],
              take="Differences of 0.003 AUC on 2,000 songs are within noise; cross-validation decides (two slides on)."))
S.append(dict(kind="wide", sec="5 · Model comparison", fig="m19",
              title="ROC curves overlap almost completely; calibration is reasonable for all four",
              notes=[("ROC curves", "The three non-linear models are indistinguishable; logistic regression sits slightly lower between 10% and 40% false-positive rate."),
                     ("Calibration", "All models roughly follow the diagonal. Between about 0.4 and 0.7 predicted probability, songs are hits a little more often than predicted."),
                     ("Implication", "Predicted probabilities are usable as approximate probabilities, and the ranking (AUC) is strong for every model.")],
              take="Model choice matters less than features here: all four separate hits from non-hits well."))
S.append(dict(kind="wide", sec="5 · Model comparison", fig="m20",
              title="Each model's validation curve tells a different overfitting story",
              notes=[("What the chart shows", "Validation AUC and RMSE over each model's training run (epochs, trees or boosting rounds), rescaled to 0–100%."),
                     ("Stable", "Logistic regression and the random forest improve and then stay flat: more training never hurts."),
                     ("Peak and decline", "Gradient boosting and especially the MLP peak early and then get worse, so they need early stopping.")],
              take="Early stopping is built into the final gradient boosting and MLP models."))
S.append(dict(kind="side", sec="5 · Model comparison", fig="m21", ratio="sq2",
              title="All four models agree: artist history first, then decade, instrumentalness and collaborations",
              notes=[("What the chart shows", "Permutation importance (drop in validation AUC) for the top 12 features, plus logistic regression's absolute coefficients scaled to the same range."),
                     ("Consensus", "artist_rate is the top feature in every column. Decade, instrumentalness and collab follow."),
                     ("Differences", "Only gradient boosting makes real use of artist_seen; logistic regression spreads weight more evenly across audio features."),
                     ("Weak features", "Valence and the title bracket flag add little once artist history is known.")],
              take="Building the artist feature mattered more than choosing the model."))
cvs = "; ".join(f"{m} {CV[m]['AUC_mean']:.3f} ± {CV[m]['AUC_std']:.3f}" for m in cv_order)
S.append(dict(kind="wide", sec="5 · Model comparison", fig="m22",
              title="Five-fold cross-validation confirms gradient boosting as the most reliable choice",
              notes=[("What the chart shows", "Each model refit on 5 different train/validation splits of all 10,000 songs (artist features rebuilt inside each fold). Dots = individual folds."),
                     ("Mean AUC ± std", cvs + "."),
                     ("Accuracy and RMSE", f"Gradient boosting: accuracy {pc(CV['Gradient Boosting']['Accuracy_mean'])}, RMSE {f3(CV['Gradient Boosting']['RMSE_mean'])} (lowest). Logistic regression trails at {pc(CV['Logistic Regression']['Accuracy_mean'])}."),
                     ("Spread", "Fold-to-fold differences (about ±0.005 AUC) are as large as the gaps between the top three models.")],
              take="Gradient boosting wins on mean AUC, accuracy and RMSE, and is fast and early-stoppable: it becomes the final model."))
S.append(dict(kind="wide", sec="6 · Testing", fig="m23",
              title="Final predictions: about half of the 5,000 test songs are predicted hits",
              notes=[("What the chart shows", "Left: predicted hit probabilities for the test set from gradient boosting refit on all 10,000 training songs. Right: mean probability for songs by known vs new artists."),
                     ("Distribution", f"Probabilities pile up near 0 and near 0.8–0.9: the model is confident for most songs. {pc(T['hit_share'])} are predicted hits (training rate 46.2%)."),
                     ("Known vs new artists", f"{T['seen_n']:,} test songs ({pc(T['seen_n'] / T['n'])}) have an artist seen in training; their mean probability is {T['seen_mean']:.2f} vs {T['new_mean']:.2f} for new artists."),
                     ("Output", "predictions_test.csv: one row per test song with id, hit_probability and predicted_target (0/1).")],
              take="The slightly higher predicted hit share than in training is worth a check if the competition scores accuracy at a fixed threshold."))
S.append(dict(kind="concl"))

# ------------------------------------------------------------------ html
CSS = open("report/style.css").read() + """
.notes.cols4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-top: 12px; }
.notes.cols4 .note p { font-size: 13.2px; }
.f-side { flex: 0 0 600px; }
.f-side.wide2 { flex: 0 0 640px; }
.f-side.sq2 { flex: 0 0 640px; }
.exec table, .setup table { border-collapse: collapse; width: 100%; font-size: 16px; }
.exec th, .setup th { text-align: left; font-size: 12.5px; letter-spacing: .06em; text-transform: uppercase; color: #5B6472; padding: 8px 12px; border-bottom: 2px solid #191414; }
.exec td, .setup td { padding: 9px 12px; border-bottom: 1px solid #E3E6EB; }
.exec tr.win td { background: #F2FBF5; font-weight: 650; }
.two { display: grid; grid-template-columns: 1.15fr 1fr; gap: 36px; margin-top: 22px; flex: 1; }
.two ul { list-style: none; display: flex; flex-direction: column; gap: 12px; }
.two li { font-size: 15.5px; line-height: 1.45; padding-left: 18px; position: relative; color: #2B2F36; }
.two li::before { content: ""; position: absolute; left: 0; top: 8px; width: 8px; height: 8px; border-radius: 50%; background: #1DB954; }
.sec-tag { font-size: 12.5px; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 0.88em; background: #F0F2F5; padding: 0 4px; border-radius: 3px; }
.f-side.grid { flex: 0 0 760px; }
.f-side.dashg { flex: 0 0 790px; }
.notes.side .note p { font-size: 14px; line-height: 1.42; }
"""


def notes_html(notes, cls):
    return f'<div class="notes {cls}">' + "".join(
        f'<div class="note"><div class="nh"><span class="badge">{i}</span>{h}</div><p>{t}</p></div>'
        for i, (h, t) in enumerate(notes, 1)) + "</div>"


pages = []
for num, s in enumerate(S, 1):
    foot = f'<div class="footer"><span>Spotify hit prediction · Model training report</span><span>{num}</span></div>'
    k = s["kind"]
    if k == "title":
        pages.append('''<section class="slide dark"><div class="kicker">Business Analytics Hackathon · Notebook 02</div>
<h1>Predicting hits: model training, validation and testing</h1>
<p class="sub">Four models (logistic regression, random forest, gradient boosting and a neural network) trained on 10,000 songs, compared on validation and 5-fold cross-validation, and used to predict 5,000 test songs.</p>
<div class="footer"><span>IESE MBA · Business Analytics</span><span>December 2026</span></div></section>''')
    elif k == "exec":
        rows = "".join(
            f'<tr class="{"win" if i == 0 else ""}"><td>{m}</td><td>{CV[m]["AUC_mean"]:.3f} ± {CV[m]["AUC_std"]:.3f}</td>'
            f'<td>{pc(CV[m]["Accuracy_mean"])}</td><td>{CV[m]["RMSE_mean"]:.3f}</td><td>{CV[m]["LogLoss_mean"]:.3f}</td>'
            f'<td>{R[m]["Train AUC"] - R[m]["AUC"]:+.3f}</td></tr>' for i, m in enumerate(cv_order))
        pages.append(f'''<section class="slide exec"><div class="kicker">Executive summary</div>
<h1>Gradient boosting is the recommended model: 0.91 AUC and 85% accuracy</h1>
<div class="two"><div>
<table><tr><th>Model (5-fold CV)</th><th>AUC</th><th>Accuracy</th><th>RMSE</th><th>Log loss</th><th>Overfit gap*</th></tr>{rows}</table>
<p style="font-size:12.5px;color:#5B6472;margin-top:8px">*Train AUC minus validation AUC on the single 80/20 split. Lower is better.</p>
</div><ul>
<li><b>The three non-linear models are nearly tied</b> (within 0.003 AUC); logistic regression trails by about 0.014 AUC and 2 points of accuracy.</li>
<li><b>Gradient boosting wins</b> on mean AUC, accuracy, RMSE and log loss, trains in under a second and supports early stopping.</li>
<li><b>Random forest overfits most</b> (training AUC 0.997) and the <b>MLP overfits fastest</b> (peak at epoch {B['mlp_epoch']}); both are kept in check by tuning.</li>
<li><b>The artist's track record is the dominant feature</b> for every model, followed by decade, instrumentalness and collaborations.</li>
<li><b>Test predictions</b> for all 5,000 songs are saved in predictions_test.csv.</li>
</ul></div>{foot}</section>''')
    elif k == "setup":
        pages.append(f'''<section class="slide setup"><div class="kicker">Approach</div>
<h1>How the models were trained, validated and tested</h1>
<div class="two" style="grid-template-columns:1fr 1fr"><div>
<table><tr><th>Step</th><th>Data</th><th>Purpose</th></tr>
<tr><td><b>Train</b></td><td>80% of train.xlsx (8,000 songs)</td><td>Fit each model</td></tr>
<tr><td><b>Validate</b></td><td>20% of train.xlsx (2,000, stratified)</td><td>Track progress, tune, compare</td></tr>
<tr><td><b>Cross-validate</b></td><td>All 10,000 songs, 5 folds</td><td>Robust final comparison</td></tr>
<tr><td><b>Test</b></td><td>test.xlsx (5,000, unlabelled)</td><td>Predictions from the best model</td></tr></table>
<h2 style="margin-top:22px">Metrics</h2>
<ul><li><b>ROC AUC</b>: how well hits are ranked above non-hits (0.5 random, 1 perfect). Main metric.</li>
<li><b>Accuracy</b> at a 0.5 threshold, <b>F1</b>, precision and recall.</li>
<li><b>RMSE</b> between predicted probability and the 0/1 outcome, and <b>log loss</b> (lower is better).</li></ul>
</div><div><h2>21 features</h2><ul>
<li><b>14 audio and structure fields</b> plus log duration and a 4/4 time flag. The row id is dropped (it is a decade proxy).</li>
<li><b>Text features that survive test masking</b>: <code>collab</code> (several artists credited), <code>title_len</code>, <code>bracket</code> (alternate-version title).</li>
<li><b>Artist history</b> (engineered, not a column in the Excel files): <code>artist_rate</code> = (artist's hits + 10 × 46%) ÷ (artist's songs + 10), the artist's hit rate in the training data pulled toward the 46% average, and <code>artist_seen</code> = 1 if the artist appears in training. For training rows both are computed <b>out-of-fold</b>, so no song ever sees its own label.</li>
<li>{pc(0.525)} of validation songs and {pc(0.523)} of test songs have an artist that appears in the training split.</li>
</ul></div></div>{foot}</section>''')
    elif k == "concl":
        pages.append(f'''<section class="slide"><div class="kicker">Conclusions and next steps</div>
<h1>What we learned from training the models</h1>
<div class="sumgrid">
<div class="card"><h2>Model choice</h2><p>Gradient boosting: best mean CV AUC ({CV['Gradient Boosting']['AUC_mean']:.3f}), accuracy ({pc(CV['Gradient Boosting']['Accuracy_mean'])}) and probability error, fast and stable across folds.</p></div>
<div class="card"><h2>Features over models</h2><p>Artist history adds far more than switching models: without it the best AUC is about 0.85, with it about 0.91.</p></div>
<div class="card"><h2>Overfitting</h2><p>The forest memorises its training data; boosting and the MLP overfit with too much training. Early stopping and weight decay fix it.</p></div>
<div class="card"><h2>Neural networks</h2><p>The MLP matches the trees only with heavy regularisation (alpha = 1). On 10,000 rows of tabular data it brings no advantage.</p></div>
<div class="card"><h2>Calibration</h2><p>Probabilities are roughly calibrated, slightly under-predicting hits between 0.4 and 0.7. Usable as a ranking score and an approximate probability.</p></div>
<div class="card"><h2>Next steps</h2><p>Tune boosting further (e.g. Optuna), try LightGBM or CatBoost, and test an average of gradient boosting and MLP predictions.</p></div>
</div>{foot}</section>''')
    else:
        head = f'<div class="kicker">{s["sec"]}</div><h1>{s["title"]}</h1>'
        img = f'<img src="figs/{s["fig"]}.png">'
        take = f'<div class="take"><span>Takeaway</span>{s["take"]}</div>' if s.get("take") else ""
        GRID = {"m01", "m05", "m10", "m14"}
        if k == "wide" and s["fig"] in GRID:
            body = f'<div class="row"><div class="fig f-side grid"><img src="figs/{s["fig"]}g.png"></div>{notes_html(s["notes"], "side")}</div>'
        elif k == "wide":
            cls = "cols4" if len(s["notes"]) == 4 else "cols3"
            body = f'<div class="fig f-wide">{img}</div>{notes_html(s["notes"], cls)}'
        elif k == "dash":
            n = s["name"]
            notes = [("Scores", val_note(n)), ("Confusion matrix", cm_note(n)), ("Overfitting check", gap_note(n)),
                     ("How to read", "Panels: ROC and precision-recall (further from the dashed line is better), confusion matrix, calibration (closer to the diagonal is better), and predicted probabilities (less overlap between hits and non-hits is better).")]
            body = f'<div class="row"><div class="fig f-side dashg"><img src="figs/{s["fig"]}g.png"></div>{notes_html(notes, "side")}</div>'
            take = ""
        elif k == "side":
            body = f'<div class="row"><div class="fig f-side {s.get("ratio", "")}">{img}</div>{notes_html(s["notes"], "side wide")}</div>'
        pages.append(f'<section class="slide">{head}{body}{take}{foot}</section>')

html = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Model Training Report</title><style>{CSS}</style></head><body>{"".join(pages)}</body></html>'
open("report_models/report.html", "w").write(html)
print(len(pages), "slides")
