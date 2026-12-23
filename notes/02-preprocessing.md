# 2. Feature engineering and preprocessing

Back: [Data cleaning](01-data-cleaning.md) · Next: [Regression](03-regression.md) or [Classification](04-classification.md)

## Feature engineering comes first

Do it **before** preprocessing:

Feature generation → feature transformation → feature selection → feature elimination

There is no fixed recipe. Choose the steps that suit your data and give you a better model.

## Copy the splits

This keeps the original splits untouched.

```python
X_train_prep = X_train.copy()
X_test_prep = X_test.copy()
```

## Missing values: mean imputation

Calculate the mean from the **training** set only and use it for both sets, so nothing leaks from the test set.

```python
print(X_train_prep.isnull().sum())
print(X_test_prep.isnull().sum())

feature_mean = X_train_prep[NUMERIC_FEATURE].mean()
X_train_prep[NUMERIC_FEATURE] = X_train_prep[NUMERIC_FEATURE].fillna(feature_mean)
X_test_prep[NUMERIC_FEATURE] = X_test_prep[NUMERIC_FEATURE].fillna(feature_mean)
```

For text features use mode imputation, with `.mode()[0]` in place of `.mean()`.

```python
feature_mode = X_train_prep[TEXT_FEATURE].mode()[0]
X_train_prep[TEXT_FEATURE] = X_train_prep[TEXT_FEATURE].fillna(feature_mode)
X_test_prep[TEXT_FEATURE] = X_test_prep[TEXT_FEATURE].fillna(feature_mode)
```

## Outliers

| Choice | When to use it |
| --- | --- |
| **Keep** | The value is real or genuine |
| **Cap** | You know a sensible highest value, so larger values are lowered to it |
| **Remove** | The value is clearly invalid |

Look at the numeric columns:

```python
numeric_columns = X_train_prep.select_dtypes(include=["int", "float"]).columns.to_list()
print(numeric_columns)
print(X_train_prep[numeric_columns].max())
```

**Cap** at the 95th percentile of the training set:

```python
upper_limits = X_train_prep[numeric_columns].quantile(0.95)
print(upper_limits)

X_train_prep[numeric_columns] = X_train_prep[numeric_columns].clip(upper=upper_limits, axis=1)
X_test_prep[numeric_columns] = X_test_prep[numeric_columns].clip(upper=upper_limits, axis=1)
```

**Remove** instead of capping. The label rows must be removed too, or `X` and `y` no longer match:

```python
keep = X_train_prep[NUMERIC_FEATURE] <= upper_limits[NUMERIC_FEATURE]
X_train_prep = X_train_prep[keep]
y_train = y_train[keep]
```

## Scaling

`fit_transform` on the training set, only `transform` on the test set.

```python
scaler = StandardScaler()
X_train_prep[numeric_columns] = scaler.fit_transform(X_train_prep[numeric_columns])
X_test_prep[numeric_columns] = scaler.transform(X_test_prep[numeric_columns])
```

## Categorical encoding

Binary encoding for yes/no answers:

```python
BINARY_FEATURE = "has_garden"
yes_no = {"Yes": 1, "No": 0}
X_train_prep[BINARY_FEATURE] = X_train_prep[BINARY_FEATURE].map(yes_no)
X_test_prep[BINARY_FEATURE] = X_test_prep[BINARY_FEATURE].map(yes_no)
```

One-hot encoding for the remaining text features:

```python
text_columns = X_train_prep.select_dtypes(exclude=["number"]).columns.to_list()
print(text_columns)

X_train_prep = pd.get_dummies(X_train_prep, columns=text_columns, dtype=int)
X_test_prep = pd.get_dummies(X_test_prep, columns=text_columns, dtype=int)
X_train_prep, X_test_prep = X_train_prep.align(X_test_prep, join="left", axis=1, fill_value=0)
```

The `align` step matters: a category that appears in only one of the two sets would otherwise give them different columns.
