"""
train_model.py

Baseline + improved Remaining Useful Life (RUL) regression on the FD001
turbofan dataset, evaluated with both RMSE and the asymmetric scoring
function from the original NASA/PHM08 prognostics challenge.

Why the NASA score matters: RMSE penalizes early and late RUL predictions
equally. In a real predictive-maintenance setting, predicting failure LATER
than it actually happens is far more costly (unplanned downtime, safety
risk) than predicting it too early (a bit of wasted maintenance capacity).
The NASA scoring function reflects that by penalizing late predictions
exponentially harder than early ones.
"""

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from data_prep import load_train, load_test, COLUMNS, RUL_CAP

FLAT_SENSORS = ["sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]
SENSOR_COLS = [c for c in COLUMNS if c.startswith("sensor_") and c not in FLAT_SENSORS]
FEATURE_COLS = SENSOR_COLS  # single operating condition in FD001, so op settings add no signal


def nasa_score(y_true, y_pred):
    """Official PHM08 / C-MAPSS scoring function.
    Negative error (prediction < actual, i.e. early) -> mild exponential penalty.
    Positive error (prediction > actual, i.e. late)   -> steep exponential penalty.
    Lower is better. Reported in the same units as the challenge leaderboard.
    """
    d = y_pred - y_true
    score = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(np.sum(score))


def add_rolling_features(df, window=5):
    """Feature engineering: rolling mean + degradation slope per sensor,
    computed within each engine's own history (no leakage across engines)."""
    df = df.sort_values(["unit", "cycle"]).copy()
    for col in SENSOR_COLS:
        df[f"{col}_rollmean"] = (
            df.groupby("unit")[col].transform(lambda s: s.rolling(window, min_periods=1).mean())
        )
        df[f"{col}_slope"] = df.groupby("unit")[col].transform(
            lambda s: s.diff().rolling(window, min_periods=1).mean()
        ).fillna(0)
    return df


def evaluate(name, y_true, y_pred, results):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    score = nasa_score(y_true, y_pred)
    print(f"{name:>28s}  |  RMSE: {rmse:6.2f}  |  NASA score: {score:9.1f}")
    results[name] = {"rmse": rmse, "nasa_score": score}


def main():
    train = load_train("data/train_FD001.txt")
    _, test_last = load_test("data/test_FD001.txt", "data/RUL_FD001.txt")

    results = {}

    # ---------- Baseline: sensor readings only ----------
    # Train on every recorded cycle (each row already has its own RUL label).
    # Test on the LAST row of each test engine, since test trajectories are
    # already truncated before failure — that's the C-MAPSS evaluation protocol.
    X_train_base = train[FEATURE_COLS]
    y_train_base = train["RUL"]
    X_test_base = test_last[FEATURE_COLS]
    y_test_base = test_last["RUL"]

    scaler = StandardScaler().fit(X_train_base)
    lr = LinearRegression().fit(scaler.transform(X_train_base), y_train_base)
    pred_lr = np.clip(lr.predict(scaler.transform(X_test_base)), 0, None)
    evaluate("Baseline: Linear Regression", y_test_base, pred_lr, results)

    rf_base = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    rf_base.fit(X_train_base, y_train_base)
    pred_rf_base = rf_base.predict(X_test_base)
    evaluate("Baseline: Random Forest", y_test_base, pred_rf_base, results)

    # ---------- Improved: rolling mean + slope features ----------
    train_feat = add_rolling_features(train)

    full_test_raw = pd.read_csv("data/test_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    test_feat = add_rolling_features(full_test_raw)
    test_feat_last = test_feat.groupby("unit").tail(1).reset_index(drop=True)
    true_rul = pd.read_csv("data/RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])
    true_rul["unit"] = true_rul.index + 1
    test_feat_last = test_feat_last.merge(true_rul, on="unit")
    test_feat_last["RUL"] = test_feat_last["RUL"].clip(upper=RUL_CAP)

    engineered_cols = FEATURE_COLS + [f"{c}_rollmean" for c in SENSOR_COLS] + [f"{c}_slope" for c in SENSOR_COLS]

    X_train_eng = train_feat[engineered_cols]
    y_train_eng = train_feat["RUL"]
    X_test_eng = test_feat_last[engineered_cols]
    y_test_eng = test_feat_last["RUL"]

    rf_eng = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
    rf_eng.fit(X_train_eng, y_train_eng)
    pred_rf_eng = rf_eng.predict(X_test_eng)
    evaluate("Improved: RF + rolling/slope feats", y_test_eng, pred_rf_eng, results)

    # ---------- Save predictions for the results plot ----------
    out = test_feat_last[["unit", "RUL"]].copy()
    out["pred_linear"] = pred_lr
    out["pred_rf_baseline"] = pred_rf_base
    out["pred_rf_improved"] = pred_rf_eng
    out.to_csv("results/predictions.csv", index=False)

    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # Feature importance from the best model, for the writeup
    importances = pd.Series(rf_eng.feature_importances_, index=engineered_cols).sort_values(ascending=False)
    importances.head(10).to_csv("results/top_features.csv")
    print("\nTop 10 features (improved model):")
    print(importances.head(10))


if __name__ == "__main__":
    main()
