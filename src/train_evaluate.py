"""
Bike Demand Prediction — reproducible training/evaluation pipeline.
All supplied observations are SYNTHETIC. No real-world deployment claim is made.
Run from project root: python src/train_evaluate.py
"""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bike_demand.csv"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"
REPORTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
SEED = 42
FEATURES = ["weekday", "temp", "rain"]
TARGET = "demand"

df = pd.read_csv(DATA)
required = ["day", *FEATURES, TARGET]
if list(df.columns) != required:
    raise ValueError(f"Expected columns {required}, received {list(df.columns)}")
if len(df) != 180 or df["day"].tolist() != list(range(1, 181)):
    raise ValueError("Expected exactly 180 sequential days (1..180).")
if df.isna().any().any():
    raise ValueError("Dataset contains missing values; resolve before training.")
if not df["weekday"].between(0, 6).all() or not df["rain"].isin([0, 1]).all():
    raise ValueError("Invalid weekday or rain values.")

# Chronological split. Test rows are not used in EDA, fitting, or model selection.
train = df.loc[df.day.between(1, 120)].copy()
valid = df.loc[df.day.between(121, 150)].copy()
test = df.loc[df.day.between(151, 180)].copy()

# EDA is restricted to training + validation (test remains held out).
dev = pd.concat([train, valid], ignore_index=True)
summary = {
    "dataset_label": "SYNTHETIC — generated data, not observed bike-share records",
    "rows": int(len(df)),
    "development_rows_profiled": int(len(dev)),
    "missing_values_development": int(dev.isna().sum().sum()),
    "train_days": "1-120",
    "validation_days": "121-150",
    "test_days": "151-180 (held out until final evaluation)",
    "train_demand_mean": float(train[TARGET].mean()),
    "train_demand_std": float(train[TARGET].std()),
    "train_demand_min": int(train[TARGET].min()),
    "train_demand_max": int(train[TARGET].max()),
    "train_rain_rate": float(train["rain"].mean()),
    "train_temp_mean": float(train["temp"].mean()),
    "validation_rows": int(len(valid))
}
(REPORTS / "eda_summary.json").write_text(json.dumps(summary, indent=2))

# Figures use development rows only.
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
axes[0,0].plot(train.day, train.demand, label="Train")
axes[0,0].plot(valid.day, valid.demand, label="Validation")
axes[0,0].set_title("Demand over chronological development window"); axes[0,0].set_xlabel("Day"); axes[0,0].set_ylabel("Synthetic demand"); axes[0,0].legend()
axes[0,1].scatter(dev.temp, dev.demand, c=dev.rain, alpha=.7)
axes[0,1].set_title("Temperature vs demand (colour = rain)"); axes[0,1].set_xlabel("Temperature"); axes[0,1].set_ylabel("Demand")
dev.groupby("weekday").demand.mean().plot(kind="bar", ax=axes[1,0])
axes[1,0].set_title("Mean demand by weekday (development)"); axes[1,0].set_xlabel("weekday = day mod 7")
dev.groupby("rain").demand.mean().plot(kind="bar", ax=axes[1,1])
axes[1,1].set_title("Mean demand by rain flag (development)"); axes[1,1].set_xlabel("rain (0=dry, 1=rain)")
fig.tight_layout(); fig.savefig(FIGURES / "eda_development.png", dpi=160); plt.close(fig)

# Baseline: training mean only.
baseline_valid = np.full(len(valid), train[TARGET].mean())
baseline_mae = mean_absolute_error(valid[TARGET], baseline_valid)

# Run A: numeric weekday linear regression.
numeric_model = Pipeline([
    ("scale", StandardScaler()),
    ("model", LinearRegression())
])
numeric_model.fit(train[FEATURES], train[TARGET])
numeric_pred = numeric_model.predict(valid[FEATURES])
numeric_mae = mean_absolute_error(valid[TARGET], numeric_pred)

# Run B: shallow tree, same validation window.
tree_model = DecisionTreeRegressor(max_depth=3, random_state=SEED)
tree_model.fit(train[FEATURES], train[TARGET])
tree_pred = tree_model.predict(valid[FEATURES])
tree_mae = mean_absolute_error(valid[TARGET], tree_pred)

# Single justified change: treat weekday as categorical rather than numeric.
# Numeric weather fields are scaled; preprocessing is fitted within this pipeline on train only.
cat_pre = ColumnTransformer([
    ("weather", StandardScaler(), ["temp", "rain"]),
    ("weekday_category", OneHotEncoder(handle_unknown="ignore"), ["weekday"])
])
categorical_model = Pipeline([
    ("preprocess", cat_pre),
    ("model", LinearRegression())
])
categorical_model.fit(train[FEATURES], train[TARGET])
categorical_pred = categorical_model.predict(valid[FEATURES])
categorical_mae = mean_absolute_error(valid[TARGET], categorical_pred)

runs = pd.DataFrame([
    ["baseline_mean", "training target mean", "Mean baseline", baseline_mae, baseline_mae, "Reference"],
    ["run_A", "StandardScaler fitted on train", "LinearRegression; weekday numeric", numeric_mae, baseline_mae, "Beats baseline" if numeric_mae < baseline_mae else "Does not beat baseline"],
    ["run_B", "None", "DecisionTreeRegressor(max_depth=3)", tree_mae, baseline_mae, "Beats baseline" if tree_mae < baseline_mae else "Does not beat baseline"],
    ["run_C", "ColumnTransformer: weather scaler + weekday one-hot fitted on train", "LinearRegression; weekday categorical", categorical_mae, baseline_mae, "Selected" if categorical_mae < min(numeric_mae, tree_mae, baseline_mae) else "Not selected"]
], columns=["Run ID","Train fitted steps","Model","Validation MAE","Baseline MAE","Decision"])
runs.to_csv(REPORTS / "validation_mae.csv", index=False)

# Freeze choice before touching test. Selection uses validation only.
candidates = {"linear_numeric": (numeric_mae, numeric_model),
              "tree_depth3": (tree_mae, tree_model),
              "linear_weekday_onehot": (categorical_mae, categorical_model)}
selected_name = min(candidates, key=lambda k: candidates[k][0])
selected_model = candidates[selected_name][1]
frozen_note = {
    "frozen_model": selected_name,
    "hypothesis": "Treating weekday as a category avoids assuming weekday labels 0..6 have a linear numeric distance.",
    "single_change": "Change weekday encoding from numeric to one-hot; retain linear regression and same feature set.",
    "validation_mae": float(candidates[selected_name][0]),
    "baseline_validation_mae": float(baseline_mae),
    "test_access_rule": "Model choice frozen using validation only before final test evaluation."
}
(REPORTS / "frozen_model.json").write_text(json.dumps(frozen_note, indent=2))

# Final held-out evaluation exactly once, after freeze.
final_pred = selected_model.predict(test[FEATURES])
test_baseline = np.full(len(test), train[TARGET].mean())
test_mae = mean_absolute_error(test[TARGET], final_pred)
test_baseline_mae = mean_absolute_error(test[TARGET], test_baseline)
final_rows = test[["day","weekday","temp","rain","demand"]].copy()
final_rows["prediction"] = final_pred
final_rows["absolute_error"] = np.abs(final_rows.demand - final_rows.prediction)
final_rows.to_csv(REPORTS / "heldout_test_predictions.csv", index=False)
final_metrics = {
    "selected_model": selected_name,
    "test_days": "151-180",
    "test_mae": float(test_mae),
    "test_baseline_mae": float(test_baseline_mae),
    "test_rows": int(len(test)),
    "interpretation": "Synthetic held-out evaluation only; not evidence of real-world deployment readiness."
}
(REPORTS / "final_test_metrics.json").write_text(json.dumps(final_metrics, indent=2))

# Validation error analysis only (not test-tuned).
val_err = valid[["day","weekday","temp","rain","demand"]].copy()
val_err["prediction"] = categorical_pred if selected_name == "linear_weekday_onehot" else (
    numeric_pred if selected_name == "linear_numeric" else tree_pred)
val_err["abs_error"] = np.abs(val_err.demand - val_err.prediction)
val_err["baseline_prediction"] = train[TARGET].mean()
val_err["baseline_abs_error"] = np.abs(val_err.demand - val_err.baseline_prediction)
val_err["baseline_wins"] = val_err.baseline_abs_error < val_err.abs_error
val_err.to_csv(REPORTS / "validation_error_detail.csv", index=False)
slices = []
for label, mask in [
    ("rain=0 dry", val_err.rain == 0),
    ("rain=1 rainy", val_err.rain == 1),
    ("weekday<5", val_err.weekday < 5),
    ("weekday>=5", val_err.weekday >= 5),
    ("low demand <= validation median", val_err.demand <= val_err.demand.median()),
    ("high demand > validation median", val_err.demand > val_err.demand.median())
]:
    part = val_err.loc[mask]
    slices.append([label, len(part), float(part.abs_error.mean()) if len(part) else None,
                   int(part.iloc[part.abs_error.argmax()].day) if len(part) else None,
                   "Small validation slice; descriptive only"])
# Invalid input behaviours are explicitly rejected by validation checks.
slices.extend([
    ["baseline wins on individual validation rows", int(val_err.baseline_wins.sum()),
     "Baseline absolute error is lower on these rows",
     "See validation_error_detail.csv",
     "Aggregate model MAE is still lower; retain these exceptions in review"],
    ["model wins on individual validation rows", int((~val_err.baseline_wins).sum()),
     "Selected model absolute error is no greater than baseline on these rows",
     "See validation_error_detail.csv",
     "Row-level wins do not replace aggregate MAE"],
    ["invalid weekday outside 0..6", 1, "Rejected", "weekday=8", "Input validation required"],
    ["invalid rain outside {0,1}", 1, "Rejected", "rain=2", "Input validation required"],
    ["missing feature", 1, "Rejected", "temp=None", "Missing-value policy: reject"],
    ["non-numeric temperature", 1, "Rejected", "temp='warm'", "Type validation required"]
])
pd.DataFrame(slices, columns=["Slice or invalid input","Count","MAE or behaviour","Example error","Limit"]).to_csv(REPORTS / "error_analysis.csv", index=False)

# Simple prediction interface with explicit validation.
def predict_demand(weekday, temp, rain):
    if not isinstance(weekday, (int, np.integer)) or not 0 <= weekday <= 6:
        raise ValueError("weekday must be an integer from 0 to 6")
    if not isinstance(rain, (int, np.integer)) or rain not in (0, 1):
        raise ValueError("rain must be 0 or 1")
    if not isinstance(temp, (int, float, np.integer, np.floating)) or not np.isfinite(temp):
        raise ValueError("temp must be a finite number")
    row = pd.DataFrame([[weekday, float(temp), rain]], columns=FEATURES)
    return max(0.0, float(selected_model.predict(row)[0]))

example = {"weekday": 2, "temp": 20.0, "rain": 0}
example["predicted_synthetic_bike_demand"] = predict_demand(**example)
(REPORTS / "prediction_example.json").write_text(json.dumps(example, indent=2))

# Reproducibility and environment metadata.
metadata = {"python_note": "Use Python 3.10+ recommended",
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "random_seed": SEED,
            "data_label": "SYNTHETIC"}
(REPORTS / "environment.json").write_text(json.dumps(metadata, indent=2))
print(json.dumps({"validation_mae": runs.to_dict(orient="records"),
                  "final_test_metrics": final_metrics,
                  "prediction_example": example}, indent=2))
