import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from neuralprophet import NeuralProphet
from sklearn.metrics import mean_absolute_error, mean_squared_error

np.random.seed(42)

dates = pd.date_range(start="2021-01-01", periods=800, freq="D")

trend = np.linspace(10, 50, len(dates))
yearly_seasonality = 5 * np.sin(2 * np.pi * dates.dayofyear / 365)
weekly_seasonality = 2 * np.sin(2 * np.pi * dates.dayofweek / 7)

marketing_spend = 20 + 5 * np.sin(2 * np.pi * dates.dayofyear / 30) + np.random.normal(0, 2, len(dates))

series_1 = trend + yearly_seasonality + weekly_seasonality + 0.5 * marketing_spend + np.random.normal(0, 2, len(dates))
series_2 = trend * 0.8 + yearly_seasonality * 0.6 + np.random.normal(0, 2, len(dates))
series_3 = trend * 1.2 + yearly_seasonality * 1.1 + np.random.normal(0, 2, len(dates))

holiday_event = ((dates.month == 12) & (dates.day >= 20)).astype(int)

df_full = pd.DataFrame({
    "ds": dates,
    "y": series_1,
    "series_2": series_2,
    "series_3": series_3,
    "marketing_spend": marketing_spend,
    "holiday_event": holiday_event
})

print("Full multivariate dataset head:")
print(df_full.head())

print("\nCorrelation Matrix:")
print(df_full[["y", "series_2", "series_3"]].corr())

df_model = df_full[["ds", "y", "marketing_spend", "holiday_event"]]

train_df = df_model.iloc[:-90]
test_df = df_model.iloc[-90:]

baseline_model = NeuralProphet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    epochs=100
)

baseline_model.fit(train_df[["ds", "y"]], freq="D")

future_base = baseline_model.make_future_dataframe(train_df[["ds", "y"]], periods=90)
forecast_base = baseline_model.predict(future_base)

y_true = test_df["y"].values
y_pred_base = forecast_base.tail(90)["yhat1"].values

mae_base = mean_absolute_error(y_true, y_pred_base)
rmse_base = np.sqrt(mean_squared_error(y_true, y_pred_base))
mape_base = np.mean(np.abs((y_true - y_pred_base) / y_true)) * 100

print("\nBaseline Model Performance:")
print(f"MAE  : {mae_base:.3f}")
print(f"RMSE : {rmse_base:.3f}")
print(f"MAPE : {mape_base:.2f}%")

model = NeuralProphet(
    n_changepoints=30,
    learning_rate=0.005,
    epochs=150,
    yearly_seasonality=True,
    weekly_seasonality=True,
    seasonality_mode="additive"
)

model = model.add_future_regressor("marketing_spend")
model = model.add_future_regressor("holiday_event")

model.fit(train_df, freq="D")

future = model.make_future_dataframe(train_df, periods=90)
future["marketing_spend"] = df_model["marketing_spend"].values
future["holiday_event"] = df_model["holiday_event"].values

forecast = model.predict(future)

y_pred = forecast.tail(90)["yhat1"].values

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

print("\nTuned NeuralProphet Model Performance:")
print(f"MAE  : {mae:.3f}")
print(f"RMSE : {rmse:.3f}")
print(f"MAPE : {mape:.2f}%")

plt.figure()
plt.plot(test_df["ds"], y_true, label="Actual")
plt.plot(test_df["ds"], y_pred, label="Forecast")
plt.title("Actual vs Forecast")
plt.xlabel("Date")
plt.ylabel("Target")
plt.legend()
plt.show()

print("\nModel Components:")
model.plot_components(forecast)

print("\nFeature Importance:")
feature_importance = model.get_feature_importance()
print(feature_importance)

print("\nProject completed successfully.")
