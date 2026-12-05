"""Build notebooks/03_random_forest.ipynb from sections 0, 1 and 3 of 02_models.ipynb (run from repo root)."""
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
        c.source = c.source.replace("### 3.", "### 2.").replace("section 6.5", "the model comparison notebook (02_models.ipynb)")
        keep.append(c)

intro = nbf.v4.new_markdown_cell("""# Spotify Hit Prediction: Random Forest

Training, validating and evaluating a **Random Forest** for predicting whether a song reaches the top chart (`target = 1`).
This notebook contains the setup, feature engineering and Random Forest sections of `02_models.ipynb`.

| Step | Data | Purpose |
|---|---|---|
| Train | 80% of `train.xlsx` (8,000 songs) | Fit the model |
| Validate | 20% of `train.xlsx` (2,000 songs, stratified) | Track training progress, tune, evaluate |

**Metrics:** ROC AUC (main), accuracy, RMSE (square root of the Brier score), log loss, F1, precision and recall.""")
nb = nbf.v4.new_notebook()
nb.cells = [intro] + keep
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/03_random_forest.ipynb")
print(len(nb.cells), "cells")
for c in nb.cells:
    if c.cell_type == "markdown" and c.source.lstrip().startswith("#"): print("  ", c.source.splitlines()[0])
