# 1. Data cleaning

[Back to overview](../README.md) · Next: [Preprocessing](02-preprocessing.md)

Names in `UPPER_CASE` are placeholders. Set them once at the top and the rest of the code works unchanged.

## Import the libraries

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
```

## Set the placeholders

```python
DATASET_PATH = "data.csv"
LABEL = "label"
IRRELEVANT_COLUMNS = ["student_id"]
MISSING_SYMBOL = "?"
TEXT_FEATURE = "city"
NUMERIC_FEATURE = "bedrooms"
```

## Load and inspect

```python
df = pd.read_csv(DATASET_PATH)

print(df.head())
print(df.shape)
print(df.columns)
df.info()
```

Work on a copy so the original dataframe is never changed:

```python
data = df.copy()
```

## Remove duplicates and irrelevant columns

```python
print(data.duplicated().sum())
data = data.drop_duplicates()

data = data.drop(columns=IRRELEVANT_COLUMNS)
```

`data.drop([...], axis=1)` does the same thing.

## Find and mark missing values

```python
data = data.replace(MISSING_SYMBOL, np.nan)  # symbols such as "?" become NaN
print(data.count())
print(data.isnull().sum())
```

## Format text

```python
data[TEXT_FEATURE] = data[TEXT_FEATURE].str.title()
```

## Turn impossible values into NaN

```python
data[NUMERIC_FEATURE] = pd.to_numeric(data[NUMERIC_FEATURE])
data.loc[data[NUMERIC_FEATURE] < 0, NUMERIC_FEATURE] = np.nan
```

## Remove rows with an invalid label

If the label is NaN the whole row is dropped.

```python
data = data.dropna(subset=[LABEL])
```

To keep only the rows that meet a condition, use `data = data.query("age > 0")`.

## Separate features and label

```python
X = data.drop(LABEL, axis=1)
y = data[LABEL]
```

## Split into training and test sets

The usual ratio is 80/20.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

- `stratify=y` keeps the class proportions equal in both sets. Use it for **classification** only, and leave it out for regression.
- `stratify` needs shuffling, so it cannot be combined with `shuffle=False`.
- For time series, use `shuffle=False` without `stratify`.
