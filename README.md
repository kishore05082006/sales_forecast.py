# Predictive Analytics Using Historical Data

Forecasts the next 12 months of a time series (such as sales) from historical data.

## Features
- Cleans data: handles missing values, duplicate dates and outliers
- Compares Linear Regression and Random Forest against a seasonal naive baseline
- Evaluates using MAE, RMSE and R²
- Plots history, test predictions and the future forecast

## Requirements
Python 3 with these libraries:

```bash
pip install pandas numpy scikit-learn matplotlib
```

## Usage
```bash
python sales_forecast.py              # built-in synthetic sample data
python sales_forecast.py mydata.csv   # your own data
```

CSV format (at least 36 months of data):

```csv
date,value
2022-01-01,205
2022-02-01,218
```

Multiple rows in the same month are averaged. For monthly totals, change `.mean()` to `.sum()` in `clean()` and use complete months only.

## How It Works
1. **Preprocessing:** resample to monthly, interpolate gaps and replace spikes with the local median.
2. **Features:** month index (trend) and sine/cosine of the month (seasonality).
3. **Split:** the last 12 months are held out for testing, keeping time order.
4. **Forecast:** the trained model with the lower RMSE is refitted on all data.

## Results (synthetic sample data)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 8.43 | 10.49 | 0.73 |
| Seasonal Naive (baseline) | 27.65 | 28.43 | -0.96 |
| Random Forest | 34.11 | 37.44 | -2.40 |

Linear Regression performs best here. Random Forest cannot extrapolate beyond the values seen in training, so it struggles with an upward trend.

## Output
- Metrics and forecast printed to the console
- `forecast.csv`: forecast values
- `forecast.png`: chart

## Limitations
- The sample data is synthetic, so these scores do not reflect real-world accuracy.
- The model assumes a roughly linear trend and yearly seasonality.
- Outliers are detected using neighbouring months on both sides, including across the train/test split, so test scores may be slightly optimistic.
- The same test set is used to pick the model and report its score.

## Future Improvements
- Try ARIMA/SARIMA or Prophet
- Use rolling time-series cross-validation
