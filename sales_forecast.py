"""Predictive analytics: forecast future values from historical data.

Run:  python sales_forecast.py                 (built-in synthetic sample data)
      python sales_forecast.py mydata.csv      (CSV with columns: date,value)
Needs: pip install pandas numpy scikit-learn matplotlib
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TEST_MONTHS, FUTURE_MONTHS = 12, 12


def sample_data():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2018-01-01", periods=96, freq="MS")
    t = np.arange(96)
    values = 200 + 2.5 * t + 30 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 10, 96)
    values[[10, 45]] = np.nan          # missing values to clean
    values[60] *= 2.5                  # outlier to clean
    return pd.DataFrame({"date": dates, "value": values})


def clean(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    s = (df.dropna(subset=["date"]).set_index("date")["value"]
           .resample("MS").mean()      # monthly, merges duplicates
           .interpolate())
    # Replace spikes far from the local median
    med = s.rolling(5, center=True, min_periods=1).median()
    dev = (s - med).abs()
    s = s.mask(dev > 6 * dev.median(), med)
    return s.dropna()


def features(dates, start):
    t = (dates.year - start.year) * 12 + (dates.month - start.month)
    angle = 2 * np.pi * dates.month / 12
    return np.column_stack([t, np.sin(angle), np.cos(angle)])


def main():
    raw = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else sample_data()
    s = clean(raw)
    if len(s) < TEST_MONTHS + 24:
        sys.exit("Need at least 36 months of data.")

    train, test = s[:-TEST_MONTHS], s[-TEST_MONTHS:]   # keep time order
    start = s.index[0]
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }
    preds = {"Seasonal Naive (baseline)": s.shift(12)[-TEST_MONTHS:].values}
    for name, model in models.items():
        model.fit(features(train.index, start), train)
        preds[name] = model.predict(features(test.index, start))

    rows = []
    for name, p in preds.items():
        rows.append([name,
                     mean_absolute_error(test, p),
                     np.sqrt(mean_squared_error(test, p)),
                     r2_score(test, p)])
    results = pd.DataFrame(rows, columns=["Model", "MAE", "RMSE", "R2"])
    print(results.round(3).to_string(index=False))

    # Refit the better trained model on all data, then forecast
    best = results[results.Model.isin(models)].sort_values("RMSE").Model.iloc[0]
    model = models[best].fit(features(s.index, start), s)
    future = pd.date_range(s.index[-1], periods=FUTURE_MONTHS + 1, freq="MS")[1:]
    forecast = pd.Series(model.predict(features(future, start)), index=future)
    print(f"\nBest model: {best}\n\nForecast:\n{forecast.round(1).to_string()}")
    forecast.rename("forecast").to_csv("forecast.csv", index_label="date")

    plt.figure(figsize=(12, 5))
    plt.plot(s, label="Historical (cleaned)")
    plt.plot(test.index, preds[best], "--", label="Test prediction")
    plt.plot(forecast, label="Future forecast")
    plt.title(f"Forecast using {best}")
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig("forecast.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
