# Train and evaluate a classification model

Use the offline digits dataset to identify handwritten nines. Each row has 64 pixel values from an 8 × 8 image. A nine is positive. This gives a realistic reason to compare precision and recall because most images are other digits.

```mermaid
flowchart LR
    D[Digits] --> T[Training folds]
    D --> H[Held-out test]
    T --> S[Scale and train inside each fold]
    S --> M[Choose model by validation F1]
    M --> E[Final evaluation]
    H --> E
```

## Run the experiment

Install scikit-learn and joblib. Save this as train.py and run **python train.py**. The script writes a local model artifact.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib

X, digits = load_digits(return_X_y=True)
y = (digits == 9).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
search = GridSearchCV(pipe, {"logisticregression__C": [0.1, 1, 10]},
                      scoring="f1", cv=5)
search.fit(X_train, y_train)
print(search.best_params_, search.best_score_)
pred = search.predict(X_test)
print("Baseline F1", f1_score(y_test, baseline.predict(X_test)))
print(confusion_matrix(y_test, pred, labels=[0, 1]))
print(classification_report(y_test, pred))
joblib.dump(search.best_estimator_, "digits.joblib")
assert len(pred) == 360
```

## Read each decision

1. Stratification keeps the class proportions close in both partitions. For customer data, group related rows by customer. For forecasting, train on past events and test on later ones.
2. The majority baseline always predicts another digit. It gets about 90% accuracy while missing every nine. Its positive-class F1 is zero.
3. The pipeline fits scaling within each training fold. Fitting a scaler on all rows would let validation statistics influence training.
4. Logistic regression estimates a class probability. Smaller C means stronger regularization. Five folds and three settings give 15 validation fits followed by refitting the selected pipeline.
5. The held-out set estimates performance after selection. If you repeatedly tune using those results, use a fresh test set for the final estimate.
6. Save preprocessing and model together. Load only trusted joblib artifacts with compatible dependencies.

## Understand the confusion matrix

Rows are actual classes and columns are predictions. The following small example is for hand calculation.

| Actual | Predicted other | Predicted nine |
|---|---:|---:|
| Other | 88 | 2 |
| Nine | 3 | 7 |

- Precision asks how many flagged cases were correct. Here 7 / 9 = 77.8%.
- Recall asks how many real nines were found. Here 7 / 10 = 70%.
- F1 balances the two through their harmonic mean. Here 14 / 19 = 73.7%.
- Accuracy counts all correct decisions. Here 95 / 100 = 95%.

If missing a case is costly, evaluate lower decision thresholds on validation predictions. Check the increase in false alarms. For continuous predictions such as delay minutes, use MAE for average absolute error or RMSE to give larger misses more weight.

## Diagnose the experiment

| Observation | Next investigation |
|---|---|
| Training and validation both poor | Check labels and features, then try a more expressive model |
| Excellent training and weak validation | Inspect overfitting, repeated groups and distribution differences |
| Excellent offline and weak live performance | Compare serving schema, units and preprocessing with training |

**Exercise.** Change the target to digit eight in a new experiment. Record the split seed, class counts, best C and false negatives. Review several missed images before proposing a change.

[Scikit-learn guidance on leakage](https://scikit-learn.org/stable/common_pitfalls.html)
