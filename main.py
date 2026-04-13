# ============================================================
# FUTURE INTERNS - MACHINE LEARNING
# Task 1: Sales & Demand Forecasting
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Fix for IntelliJ rendering issue
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# -----------------------------------------------
# STEP 1: Generate Sample Sales Data
# -----------------------------------------------
print("=" * 50)
print("STEP 1: Loading Data...")
print("=" * 50)

np.random.seed(42)
dates = pd.date_range(start='2021-01-01', periods=36, freq='MS')
trend = np.linspace(100, 300, 36)
seasonality = 30 * np.sin(np.linspace(0, 3 * np.pi, 36))
noise = np.random.normal(0, 15, 36)
sales = trend + seasonality + noise

df = pd.DataFrame({'Date': dates, 'Sales': sales})
df.set_index('Date', inplace=True)

print(f"Dataset Shape: {df.shape}")
print(df.head(10))

# -----------------------------------------------
# STEP 2: Feature Engineering
# -----------------------------------------------
print("\n" + "=" * 50)
print("STEP 2: Feature Engineering...")
print("=" * 50)

df['Month'] = df.index.month
df['Year'] = df.index.year
df['MonthIndex'] = range(len(df))
df['Lag1'] = df['Sales'].shift(1)
df['Lag2'] = df['Sales'].shift(2)
df['RollingMean3'] = df['Sales'].rolling(window=3).mean()
df.dropna(inplace=True)

print("Missing values:", df.isnull().sum().sum())
print(df.head())

# -----------------------------------------------
# STEP 3: Train/Test Split
# -----------------------------------------------
print("\n" + "=" * 50)
print("STEP 3: Splitting Data...")
print("=" * 50)

features = ['MonthIndex', 'Month', 'Year', 'Lag1', 'Lag2', 'RollingMean3']
X = df[features]
y = df['Sales']

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

# -----------------------------------------------
# STEP 4: Model Training
# -----------------------------------------------
print("\n" + "=" * 50)
print("STEP 4: Training Model...")
print("=" * 50)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print("=== Model Evaluation ===")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"MAPE : {mape:.2f}%")

# -----------------------------------------------
# STEP 5: Visualization (FIXED)
# -----------------------------------------------
print("\n" + "=" * 50)
print("STEP 5: Generating Charts...")
print("=" * 50)

plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams['figure.dpi'] = 100

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Sales & Demand Forecasting Dashboard', fontsize=14, fontweight='bold')

# 1. Sales Trend
axes[0, 0].plot(df.index, df['Sales'], linewidth=2)
axes[0, 0].set_title('Historical Sales Trend')
axes[0, 0].set_ylabel('Sales')
axes[0, 0].grid(True, alpha=0.3)

# 2. Actual vs Predicted
axes[0, 1].plot(y_test.index, y_test.values, label='Actual', marker='o')
axes[0, 1].plot(y_test.index, y_pred, label='Predicted', linestyle='--', marker='x')
axes[0, 1].set_title('Actual vs Predicted')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Residuals
residuals = y_test.values - y_pred
axes[1, 0].bar(range(len(residuals)), residuals, alpha=0.7)
axes[1, 0].axhline(0)
axes[1, 0].set_title('Residual Error Analysis')
axes[1, 0].grid(True, alpha=0.3)

# 4. Metrics
metrics = ['MAE', 'RMSE', 'MAPE(%)']
values  = [mae, rmse, mape]
bars = axes[1, 1].bar(metrics, values)
axes[1, 1].set_title('Model Evaluation Metrics')

for bar, val in zip(bars, values):
    axes[1, 1].text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.3,
                    f'{val:.2f}', ha='center')

# IMPORTANT FIX HERE
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('sales_forecast.png', dpi=100)
print("Chart saved as sales_forecast.png")
plt.close()

# -----------------------------------------------
# STEP 6: Future 6-Month Forecast
# -----------------------------------------------
print("\n" + "=" * 50)
print("STEP 6: Future Forecast...")
print("=" * 50)

lag1 = df['Sales'].iloc[-1]
lag2 = df['Sales'].iloc[-2]
rolling = df['Sales'].iloc[-3:].mean()
last_idx = df['MonthIndex'].iloc[-1]
last_date = df.index[-1]

future_preds = []

for i in range(1, 7):
    future_date = last_date + pd.DateOffset(months=i)

    row = {
        'MonthIndex': last_idx + i,
        'Month': future_date.month,
        'Year': future_date.year,
        'Lag1': lag1,
        'Lag2': lag2,
        'RollingMean3': rolling
    }

    pred = model.predict(pd.DataFrame([row]))[0]

    future_preds.append({
        'Date': future_date,
        'Forecasted_Sales': round(pred, 2)
    })

    lag2 = lag1
    lag1 = pred
    rolling = (rolling * 2 + pred) / 3

forecast_df = pd.DataFrame(future_preds)

print("=== 6-Month Sales Forecast ===")
print(forecast_df.to_string(index=False))

print("\nTask 1 Complete!")