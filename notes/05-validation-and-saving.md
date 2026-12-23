# 5. Validation and saving

Back: [Classification](04-classification.md) · [Overview](../README.md)

## Cross-validation

More reliable than a single split, because every row is used for testing once.

```python
from sklearn.model_selection import cross_val_score
```

Regression:

```python
scores = cross_val_score(reg_models["Random Forest"], X_train_prep, y_train, cv=5, scoring="r2")
print(scores.mean(), scores.std())
```

Classification:

```python
scores = cross_val_score(clf_models["Random Forest"], X_train_prep, y_train, cv=5, scoring="f1_weighted")
print(scores.mean(), scores.std())
```

## Save the best model

Save the **scaler** as well. Without it, new data cannot be scaled the same way.

```python
import joblib

model = clf_models["Random Forest"]  # choose the model that scored best
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
```

## Load it and predict

New data must go through the same steps as the training data: the same scaler, the same encoding and the same columns.

```python
model = joblib.load("model.pkl")
sample_data = X_test_prep.head(1)
print(model.predict(sample_data))
```

Only load `.pkl` files you trust, because loading one can run code.
