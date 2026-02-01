import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pickle
import warnings
import datetime

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# ============================================================
# 1. LOAD & PREPARE DATA
# ============================================================
print("Loading data...")
df = pd.read_csv("synthetic_soybean_demand_weekly.csv", parse_dates=["Date"])
df = df.set_index("Date")
df.index.freq = 'W-FRI'

target_col = "Weekly_Sales_Tons"
exog_cols = ["Price_Corn", "Price_Soy", "Price_Chick", "Price_Meat"]

# ============================================================
# 2. ROLLING CROSS-VALIDATION (BACKTESTING)
# ============================================================
print("\n" + "="*50)
print("STARTING ROLLING CROSS-VALIDATION (BACKTESTING)")
print("="*50)

splits = [0.70, 0.80, 0.90] 
metrics = []

for i, split_pct in enumerate(splits):
    # Split
    split_idx = int(len(df) * split_pct)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:split_idx+12] 
    
    if len(test_df) < 1: break 

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[exog_cols])
    X_test = scaler.transform(test_df[exog_cols])
    
    y_train = train_df[target_col]
    y_test = test_df[target_col]

    # Train
    model = SARIMAX(
        y_train,
        exog=X_train,
        order=(1, 0, 1),              
        seasonal_order=(1, 0, 0, 52), 
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    results = model.fit(disp=False)

    # Forecast
    forecast = results.get_forecast(steps=len(test_df), exog=X_test)
    preds = forecast.predicted_mean

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mape = np.mean(np.abs((y_test - preds) / y_test)) * 100
    accuracy = 100 - mape

    metrics.append({
        "Run": f"Test {i+1} (End: {train_df.index[-1].date()})",
        "RMSE": round(rmse, 0),
        "Accuracy": round(accuracy, 2)
    })
    
    print(f"Run {i+1}: Accuracy {accuracy:.2f}%")

# Calculate Averages for Report
metrics_df = pd.DataFrame(metrics)
avg_acc = np.mean([m['Accuracy'] for m in metrics])
avg_rmse = np.mean([m['RMSE'] for m in metrics])

# ============================================================
# 3. FINAL PRODUCTION TRAINING (ALL DATA)
# ============================================================
print("\n" + "="*50)
print("TRAINING FINAL PRODUCTION MODEL (ALL DATA)")
print("="*50)

final_scaler = StandardScaler()
X_full_scaled = final_scaler.fit_transform(df[exog_cols])
y_full = df[target_col]

final_model = SARIMAX(
    y_full,
    exog=X_full_scaled,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 0, 52),
    enforce_stationarity=False,
    enforce_invertibility=False
)
final_results = final_model.fit(disp=False)

print("Final model trained.")

# ============================================================
# 4. LOGGING TO TEXT FILE (FULL RESULTS)
# ============================================================
log_filename = "model_training_log.txt"
timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Convert the full SARIMAX table to a string
full_summary = final_results.summary().as_text()

log_entry = f"""
================================================================================
TRAINING SESSION: {timestamp}
================================================================================

--- PART 1: CROSS-VALIDATION REPORT (STABILITY CHECK) ---
{metrics_df.to_string(index=False)}

AVERAGE ACCURACY:   {avg_acc:.2f}%
AVERAGE RMSE:       {avg_rmse:,.0f} Tons
STATUS:             {'✅ PASSED' if avg_acc > 85 else '⚠️ WARNING'}

--- PART 2: FINAL MODEL PARAMETERS (FULL SUMMARY) ---
{full_summary}

================================================================================
"""

# Append to file with UTF-8 encoding
with open(log_filename, "a", encoding="utf-8") as f:
    f.write(log_entry)

print(f"\n[INFO] Full results appended to {log_filename}")

# ============================================================
# 5. SAVE ARTIFACTS
# ============================================================
print("Saving model and scaler...")
with open("sarimax_model.pkl", "wb") as f:
    pickle.dump(final_results, f)

with open("exog_scaler.pkl", "wb") as f:
    pickle.dump(final_scaler, f)

print("✅ DONE! System ready.")