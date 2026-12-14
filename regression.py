"""Task 3. Run with python regression.py from the project folder."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

root = Path(__file__).resolve().parent
raw = pd.read_csv(root / "Housing.csv")
data = raw.drop_duplicates().dropna()
print("Rows before and after cleaning:", len(raw), len(data))
train, test = train_test_split(data, test_size=0.2, random_state=42)
print("Training and test counts:", len(train), len(test))

# Learn category names from training rows only. Drop one reference per field.
categories = data.select_dtypes(exclude="number").columns.tolist()
encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoder.fit(train[categories])
print("Reference values:", dict(zip(categories, [v[0] for v in encoder.categories_])))

def features(rows):
    numeric = rows.drop(columns=["price"] + categories)
    flags = pd.DataFrame(encoder.transform(rows[categories]), index=rows.index,
                         columns=encoder.get_feature_names_out())
    return numeric.join(flags)

X_train, X_test = features(train), features(test)
actual = test["price"]
predictions = test[["area", "price"]].copy()
scores, weights = [], []
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
for name, columns in [("Simple", ["area"]), ("Multiple", X_train.columns)]:
    model = LinearRegression().fit(X_train[columns], train["price"])
    pred = model.predict(X_test[columns])
    predictions[name] = pred
    scores.append(dict(model=name, MAE=mean_absolute_error(actual, pred),
                       MSE=mean_squared_error(actual, pred), R2=r2_score(actual, pred)))
    weights.append([name, "intercept", model.intercept_])
    weights.extend([name, col, value] for col, value in zip(columns, model.coef_))

# Divide by one million for chart readability only.
a, b = axes
a.scatter(test.area, actual / 1e6, alpha=.65, color="#087c80")
ordered = predictions.sort_values("area")
a.plot(ordered.area, ordered.Simple / 1e6, color="#c34c25", label="Regression line")
a.set(title="Simple regression  /  Area only", xlabel="Area (dataset units)", ylabel="Actual price (millions)")
b.scatter(actual / 1e6, predictions.Multiple / 1e6, alpha=.65, color="#087c80")
limit = max(actual.max(), predictions.Multiple.max()) / 1e6 + .3
b.plot([0, limit], [0, limit], "--", color="#c34c25", label="Perfect prediction")
b.set(title="Multiple regression  /  All 12 inputs", xlabel="Actual price (millions)", ylabel="Predicted price (millions)")
for ax in axes:
    ax.grid(alpha=.15)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"House prices  |  {len(test)} test homes", fontsize=16)
fig.savefig(root / "comparison.png", dpi=160)
scores = pd.DataFrame(scores)
print(scores)
scores.to_csv(root / "metrics.csv", index=False)
predictions.to_csv(root / "predictions.csv", index_label="row_id")
pd.DataFrame(weights, columns=["model", "term", "coefficient"]).to_csv(root / "coefficients.csv", index=False)
