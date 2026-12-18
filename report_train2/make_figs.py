"""Make report_train2/figs/fig01-27.png for the new train2 EDA report. Run from repo root.
Needs data/train2_new_2026-12-18.xlsx (the new sample), data/test2_raw.xlsx (test2 raw columns) and
data/train2.xlsx (previous sample, for fig27). Re-runs the code cells of notebooks/build_01_eda.py on the new data."""
import base64, subprocess, tempfile, os
import nbformat, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import ks_2samp

root = os.getcwd(); out = os.path.join(root, "report_train2/figs"); os.makedirs(out, exist_ok=True)
tmp = tempfile.mkdtemp()
src = open("notebooks/build_01_eda.py").read().replace('nbf.write(nb, "notebooks/01_eda.ipynb")', f'nbf.write(nb, "{tmp}/eda.ipynb")')
exec(src)
nb = nbformat.read(f"{tmp}/eda.ipynb", 4)
nb.cells = [c for c in nb.cells if c.cell_type == "code"]  # markdown observations describe the old data
for c in nb.cells:
    c.source = (c.source.replace('"../data/train.xlsx"', f'"{root}/data/train2_new_2026-12-18.xlsx"')
                        .replace('"../data/test.xlsx"', f'"{root}/data/test2_raw.xlsx"'))
nbformat.write(nb, f"{tmp}/eda.ipynb")
subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", f"{tmp}/eda.ipynb", "--output", "run.ipynb",
                "--ExecutePreprocessor.timeout=600"], check=True)
i = 0
for c in nbformat.read(f"{tmp}/run.ipynb", 4).cells:
    for o in c.get("outputs", []):
        if "data" in o and "image/png" in o["data"]:
            i += 1; open(f"{out}/fig{i:02d}.png", "wb").write(base64.b64decode(o["data"]["image/png"]))
print(i, "notebook figures")

# fig27: new sample vs previous train sample
sns.set_theme(style="whitegrid", context="notebook"); plt.rcParams["figure.dpi"] = 110
new = pd.read_excel("data/train2_new_2026-12-18.xlsx"); old = pd.read_excel("data/train2.xlsx")
cols = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness", "liveness", "valence",
        "tempo", "duration_ms", "chorus_hit", "sections"]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
ho, hn = old.groupby("decade").target.mean(), new.groupby("decade").target.mean(); x = np.arange(6); w = .4
ax[0].bar(x - w/2, ho.values, w, color="#9AA5B1", label=f"previous train ({old.target.mean():.1%} hits)")
ax[0].bar(x + w/2, hn.values, w, color="#1DB954", label=f"new train2 ({new.target.mean():.1%} hits)")
ax[0].set_xticks(x); ax[0].set_xticklabels(ho.index.astype(str)); ax[0].set_ylim(0, 1); ax[0].set_ylabel("share of hits")
ax[0].set_title("Hit rate by decade: previous vs new sample"); ax[0].legend()
ks = pd.Series({c: ks_2samp(old[c], new[c]).statistic for c in cols}).sort_values()
p = pd.Series({c: ks_2samp(old[c], new[c]).pvalue for c in cols})
ax[1].barh(ks.index, ks.values, color=["#DD8452" if p[c] < 0.01 else "#4C72B0" for c in ks.index])
ax[1].axvline(.05, ls="--", color="grey", label="KS = 0.05"); ax[1].set_xlim(0, .1); ax[1].legend()
ax[1].set_title("Feature distributions: KS previous vs new")
co = old[cols + ["target"]].corr().target.drop("target"); cn = new[cols + ["target"]].corr().target.drop("target")
o = cn.abs().sort_values().index; y = np.arange(len(o))
ax[2].barh(y - .2, co[o], .4, color="#9AA5B1", label="previous"); ax[2].barh(y + .2, cn[o], .4, color="#1DB954", label="new")
ax[2].set_yticks(y); ax[2].set_yticklabels(o); ax[2].axvline(0, color="black", lw=.8); ax[2].legend()
ax[2].set_title("Correlation with target: previous vs new")
plt.tight_layout(); plt.savefig(f"{out}/fig27.png", dpi=110)
