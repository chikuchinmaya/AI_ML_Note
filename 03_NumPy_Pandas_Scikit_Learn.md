# NumPy, pandas and scikit-learn

Investigate slow API requests. Run the Python blocks in order in one script. Install dependencies with **python -m pip install numpy pandas scikit-learn**.

## NumPy works with arrays

Rows represent requests. Columns represent database and model time in milliseconds.

```python
import numpy as np

times = np.array([[10, 90], [20, 380], [40, 760]], dtype=float)
assert times.shape == (3, 2)
total = times.sum(axis=1)
assert total.tolist() == [100, 400, 800]
print(times.mean(axis=0))  # Average for each component
print(total[total >= 400])  # [400. 800.]
seconds = times / 1000
share = times / total[:, None]
assert np.allclose(share.sum(axis=1), 1)
```

Axis 1 combines columns within a row. Axis 0 combines rows for each column. Adding a dimension turns three totals into a 3 × 1 column. Broadcasting then divides each measurement by its own row total. For zero-duration rows, decide how to represent undefined shares before dividing.

A slice may share memory with its original array. Call copy() before changing a slice when the original must stay untouched.

## pandas adds labels and grouping

```python
import pandas as pd

logs = pd.DataFrame({
    "id": [1, 2, 3, 3, 4],
    "route": ["search", "ask", "ask", "ask", "search"],
    "ms": ["100", "400", "800", "800", "unknown"]
})
logs["ms"] = pd.to_numeric(logs["ms"], errors="coerce")
logs = logs.drop_duplicates()
assert logs["id"].is_unique
print(logs.isna().sum())
valid = logs.dropna(subset=["ms"]).copy()
valid["slow"] = valid["ms"] >= 500
report = valid.groupby("route").agg(
    requests=("id", "size"), average_ms=("ms", "mean"), slow_rate=("slow", "mean"))
print(report)
assert report.loc["ask", "average_ms"] == 600
assert report.loc["ask", "slow_rate"] == 0.5
```

The repeated record is identical, so removing it is reasonable. If the same ID has different durations, investigate which event is authoritative. A missing time means unknown. Replacing it with zero would make the service appear faster. Report one missing duration among four unique requests.

```python
owners = pd.DataFrame({"route": ["ask", "search"], "team": ["AI", "Backend"]})
joined = valid.merge(owners, how="left", on="route", validate="many_to_one")
assert len(joined) == 3
assert joined["team"].notna().all()
```

A left join keeps requests even when the lookup fails. The validation catches duplicate route keys that could accidentally multiply rows.

## scikit-learn transforms features

Suppose you want to predict slow responses **before** a request finishes. You can use route and incoming payload size. Using the final duration would give away the answer.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

train = pd.DataFrame({"route": ["ask", "search", "ask"], "kb": [5, 2, 8]})
future = pd.DataFrame({"route": ["reports"], "kb": [6]})
prep = ColumnTransformer([
    ("size", StandardScaler(), ["kb"]),
    ("route", OneHotEncoder(handle_unknown="ignore"), ["route"])
])
matrix = prep.fit_transform(train)
new = prep.transform(future)
print(prep.get_feature_names_out())
assert matrix.shape == (3, 3)
assert new.shape == (1, 3)
```

The scaler learns a mean and scale. The encoder learns two routes. An unknown route produces zeros in the category columns. Track unknown categories because a sudden increase can signal changing traffic. In a real experiment, put these operations inside a training pipeline for each fold.

## Practice

- Replace the input with pd.read_csv("requests.csv") using the same column names. Check units, nulls and duplicate IDs before calculating statistics.
- Add a 95th percentile per route with groupby and quantile(0.95). Three samples are too few for a reliable tail estimate.
- Add a second owner for ask. The join should raise a merge error. Explain why a dashboard could otherwise show an inflated request count.
