# spotify-hackaton
Hackathon

## Exploratory data analysis

`notebooks/01_eda.ipynb` explores `data/train.xlsx` and `data/test.xlsx` column by column (distributions,
missing values, outliers, relationship with the target, train vs test drift) and ends with modelling takeaways.
It is saved with outputs, so it can be read on GitHub without running it.

To re-run it, put `train.xlsx` and `test.xlsx` in `data/` (not committed), then:

```bash
pip install -r requirements.txt
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb
```

`notebooks/build_01_eda.py` regenerates the notebook source.

## Models

`notebooks/02_models.ipynb` trains, validates and compares Logistic Regression, Random Forest, Gradient Boosting and an
MLP (one section each, with training-progress curves for AUC, RMSE, log loss and accuracy), runs 5-fold cross-validation,
and writes test-set predictions to `predictions_test.csv` (not committed). `notebooks/build_02_models.py` regenerates it.
