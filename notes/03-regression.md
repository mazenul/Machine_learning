# 3. Regression

Back: [Preprocessing](02-preprocessing.md) · Next: [Classification](04-classification.md)

Use regression when the label is a **number**, such as a price or a salary. Train on the preprocessed data (`X_train_prep`, `X_test_prep`), never on the raw splits.

## Import the models

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
```

## Put every model in one dictionary

```python
reg_models = {
    "Linear Regression"      : LinearRegression(),
    "Ridge Regression"       : Ridge(alpha=1.0),
    "Lasso Regression"       : Lasso(alpha=0.1),
    "ElasticNet"             : ElasticNet(alpha=0.1, l1_ratio=0.5),
    "KNN Regressor"          : KNeighborsRegressor(n_neighbors=5),
    "Decision Tree"          : DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest"          : RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting"      : GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42),
    "AdaBoost"               : AdaBoostRegressor(n_estimators=100, random_state=42),
    "Support Vector (SVR)"   : SVR(kernel="rbf", C=1.0),
    "Neural Network (MLP)"   : MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}
```

## Train and compare in one loop

```python
reg_results = []

for name, model in reg_models.items():
    model.fit(X_train_prep, y_train)

    y_tr_pre = model.predict(X_train_prep)
    y_te_pre = model.predict(X_test_prep)

    reg_results.append({
        "Model"      : name,
        "R2 Train"   : r2_score(y_train, y_tr_pre),
        "R2 Test"    : r2_score(y_test, y_te_pre),
        "MSE Test"   : mean_squared_error(y_test, y_te_pre),
        "RMSE Test"  : np.sqrt(mean_squared_error(y_test, y_te_pre)),
        "MAE Test"   : mean_absolute_error(y_test, y_te_pre),
    })

reg_results = pd.DataFrame(reg_results).sort_values("R2 Test", ascending=False)
print(reg_results)
```

### How to read the result

| R2 train | R2 test | Meaning |
| --- | --- | --- |
| High | Low | Overfitting |
| Low | Low | Underfitting |
| Good | Close to train | Good model |

## Optional: XGBoost

Install it with `pip install xgboost`.

```python
from xgboost import XGBRegressor

xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42)
xgb.fit(X_train_prep, y_train)
print(r2_score(y_test, xgb.predict(X_test_prep)))
```
