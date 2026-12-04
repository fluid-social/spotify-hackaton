# spotify-hackaton
Hackathon

## Exploratory data analysis

`notebooks/01_eda.ipynb` explores `data/train.xlsx` and `data/test.xlsx` column by column (distributions,
missing values, outliers, relationship with the target, train vs test drift) and ends with modelling takeaways.
It is saved with outputs, so it can be read on GitHub without running it.

To re-run it, put `train.xlsx` and `test.xlsx` in `data/` (not committed), then:

```bash
pip install pandas openpyxl matplotlib seaborn scipy scikit-learn jupyter
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb
```

`notebooks/build_01_eda.py` regenerates the notebook source.
