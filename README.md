# Machine Learning Notes

A step-by-step workflow for tabular machine learning in Python, from a raw dataset to a saved model. Every step comes with code you can copy.

## Contents

1. [Data cleaning](notes/01-data-cleaning.md): duplicates, missing values, invalid labels, train/test split
2. [Feature engineering and preprocessing](notes/02-preprocessing.md): imputation, outliers, scaling, encoding
3. [Regression](notes/03-regression.md): 11 models compared, plus XGBoost
4. [Classification](notes/04-classification.md): 10 models compared, plus XGBoost
5. [Validation and saving](notes/05-validation-and-saving.md): cross-validation, saving and loading a model

## Which path do I need?

| Your label is | Problem type | Start at |
| --- | --- | --- |
| A number, such as a price or a salary | Regression | [Regression](notes/03-regression.md) |
| A category, such as yes/no or spam/not spam | Classification | [Classification](notes/04-classification.md) |

## Setup

```bash
pip install pandas numpy scikit-learn joblib
pip install xgboost   # optional
```

The code is meant to be run in order, for example in a Jupyter notebook. Replace the placeholders at the top of the first note (`DATASET_PATH`, `LABEL` and so on) with your own values.

## Changes

See [CHANGELOG.md](CHANGELOG.md) for what changed and why.

## License

[MIT](LICENSE)
