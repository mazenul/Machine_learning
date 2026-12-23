# 4. Classification

Back: [Regression](03-regression.md) · Next: [Validation and saving](05-validation-and-saving.md)

Use classification when the label is a **category**, such as yes/no or spam/not spam. Train on the preprocessed data (`X_train_prep`, `X_test_prep`), never on the raw splits.

## Import the models

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
```

## Put every model in one dictionary

```python
clf_models = {
    "Logistic Regression"    : LogisticRegression(max_iter=1000),
    "KNN Classifier"         : KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes"            : GaussianNB(),
    "Decision Tree"          : DecisionTreeClassifier(max_depth=10, random_state=42),
    "Random Forest"          : RandomForestClassifier(n_estimators=200, random_state=42),
    "Extra Trees"            : ExtraTreesClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting"      : GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42),
    "AdaBoost"               : AdaBoostClassifier(n_estimators=100, random_state=42),
    "Support Vector (SVC)"   : SVC(kernel="rbf", C=1.0),
    "Neural Network (MLP)"   : MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}
```

## Train and compare in one loop

```python
clf_results = []

for name, model in clf_models.items():
    model.fit(X_train_prep, y_train)

    y_tr_pre = model.predict(X_train_prep)
    y_te_pre = model.predict(X_test_prep)

    clf_results.append({
        "Model"           : name,
        "Accuracy Train"  : accuracy_score(y_train, y_tr_pre),
        "Accuracy Test"   : accuracy_score(y_test, y_te_pre),
        "Precision Test"  : precision_score(y_test, y_te_pre, average="weighted", zero_division=0),
        "Recall Test"     : recall_score(y_test, y_te_pre, average="weighted", zero_division=0),
        "F1 Test"         : f1_score(y_test, y_te_pre, average="weighted", zero_division=0),
    })

clf_results = pd.DataFrame(clf_results).sort_values("F1 Test", ascending=False)
print(clf_results)
```

## Detailed report for one model

A confusion matrix plus scores per class:

```python
best_model = clf_models["Random Forest"]
y_te_pre = best_model.predict(X_test_prep)
print(confusion_matrix(y_test, y_te_pre))
print(classification_report(y_test, y_te_pre))
```

## Optional: XGBoost

Install it with `pip install xgboost`. XGBoost needs labels as 0, 1, 2 and so on, so encode text labels first.

```python
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42)
xgb.fit(X_train_prep, y_train_encoded)
print(accuracy_score(y_test_encoded, xgb.predict(X_test_prep)))
```
