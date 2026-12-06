# HitPredict diagnostics

Written 2026-12-06 21:03 by `hitpredict.py diagnose`: one 5-fold split, 31 inputs.

## 1. Train vs held-out accuracy

- Songs the model trained on: 98.0%
- Held-out songs: 86.3% (before artist-decade averaging), 86.4% (after)

| Held-out songs | Accuracy | AUC | Precision | RMSE |
|---|---|---|---|---|
| Model alone | 86.3% | 0.9180 | 81.9% | 0.3223 |
| After artist-decade averaging (what we submit) | 86.4% | 0.9187 | 81.9% | 0.3210 |

AUC: how often a random hit is scored above a random flop. Precision: share of our hit calls
that are hits. RMSE: typical gap between the probability and the 0/1 answer (lower is better).

## 2. Importance: accuracy lost when the input is shuffled (points, mean over 5 folds)

| Input | Points lost | Lowest fold | Highest fold |
|---|---|---|---|
| GROUP everything about the artist | 19.09 | 17.40 | 22.00 |
| artist | 13.13 | 12.30 | 14.55 |
| GROUP sound (16 Spotify columns incl. decade) | 11.76 | 10.55 | 13.55 |
| decade | 4.28 | 3.55 | 4.95 |
| GROUP sound relative to decade | 2.23 | 1.65 | 2.70 |
| instrumentalness | 2.21 | 1.95 | 2.45 |
| GROUP title | 1.65 | 1.30 | 2.20 |
| acousticness | 1.54 | 1.05 | 2.20 |
| title_nonascii | 1.40 | 1.00 | 1.85 |
| GROUP collaboration members | 1.30 | 0.55 | 2.05 |
| danceability | 1.29 | 1.00 | 1.55 |
| GROUP artist name shape | 1.14 | 0.85 | 1.40 |
| loud_vs_decade | 0.75 | 0.30 | 1.75 |
| artist_nonascii | 0.70 | 0.40 | 1.15 |
| dur_vs_decade | 0.70 | 0.10 | 1.50 |
| member_rate | 0.56 | -0.25 | 0.90 |
| title_len | 0.47 | -0.10 | 1.05 |
| valence | 0.40 | 0.00 | 0.70 |
| artist_n | 0.39 | -0.10 | 0.90 |
| speechiness | 0.37 | 0.05 | 0.55 |
| member_n | 0.33 | 0.15 | 0.45 |
| energy | 0.25 | -0.35 | 0.70 |
| tempo | 0.20 | 0.00 | 0.50 |
| artist_len | 0.19 | -0.30 | 0.85 |
| liveness | 0.19 | 0.00 | 0.35 |
| artist_collab | 0.17 | 0.05 | 0.25 |
| loudness | 0.16 | -0.20 | 0.50 |
| sections | 0.09 | -0.15 | 0.40 |
| title_apostrophe | 0.05 | -0.30 | 0.30 |
| key | 0.04 | -0.05 | 0.20 |
| title_words | 0.04 | -0.05 | 0.25 |
| mode | 0.01 | -0.25 | 0.25 |
| title_digit | 0.01 | -0.15 | 0.20 |
| time_signature | 0.00 | -0.10 | 0.10 |
| duration_ms | -0.01 | -0.55 | 0.35 |
| chorus_share | -0.05 | -0.30 | 0.20 |
| chorus_hit | -0.17 | -0.45 | 0.15 |

## 3. Calibration: predicted probability against what happened (held-out songs)

| Predicted | Songs | Mean predicted | Actual hit rate | Our call right |
|---|---|---|---|---|
| 0.0-0.1 | 3575 | 0.019 | 0.013 | 98.7% |
| 0.1-0.2 | 442 | 0.144 | 0.129 | 87.1% |
| 0.2-0.3 | 299 | 0.247 | 0.264 | 73.6% |
| 0.3-0.4 | 264 | 0.350 | 0.333 | 66.7% |
| 0.4-0.5 | 309 | 0.452 | 0.534 | 46.6% |
| 0.5-0.6 | 352 | 0.551 | 0.622 | 62.2% |
| 0.6-0.7 | 491 | 0.654 | 0.705 | 70.5% |
| 0.7-0.8 | 753 | 0.756 | 0.798 | 79.8% |
| 0.8-0.9 | 1714 | 0.855 | 0.844 | 84.4% |
| 0.9-1.0 | 1801 | 0.942 | 0.875 | 87.5% |
