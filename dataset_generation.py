import pandas as pd
import numpy as np
import datetime
import random

# ============================================================
# CONFIGURATION
# ============================================================
start_date = datetime.date(2020, 9, 1)
end_date   = datetime.date(2026, 1, 30) # Ends exactly on Jan 30, 2026

np.random.seed(42) # For reproducibility

# ============================================================
# 1. DATE GENERATION
# ============================================================
dates = pd.date_range(start=start_date, end=end_date, freq="W-FRI")
df = pd.DataFrame({"Date": dates})
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"] = df["Date"].dt.isocalendar().week.astype(int)

# ============================================================
# 2. SEASONALITY (Winter Low, Summer Stable)
# ============================================================

# Ramadan Dates (approximate start)
ramadan_starts = {
    2020: datetime.date(2020, 4, 23),
    2021: datetime.date(2021, 4, 13),
    2022: datetime.date(2022, 4, 2),
    2023: datetime.date(2023, 3, 23),
    2024: datetime.date(2024, 3, 11),
    2025: datetime.date(2025, 2, 28),
    2026: datetime.date(2026, 2, 17)
}

def get_seasonality_factor(row):
    date = row["Date"].date()
    year = row["Year"]
    month = row["Month"]
    
    # A. Base Cycle: High in Summer (Safe), Low in Winter (Disease Risk)
    # Peak in July/Aug, Trough in Jan/Feb
    # Sine wave shifted so lowest point is around Week 5-8
    base_cycle = 1.0 + 0.08 * np.sin(2 * np.pi * (row["Week"] - 30) / 52)
    
    # B. Ramadan Rush (The "Feast" Pull)
    # Even with disease, farmers TRY to stock up 4 weeks before Ramadan
    r_start = ramadan_starts.get(year)
    ramadan_factor = 1.0
    
    if r_start:
        days_diff = (r_start - date).days
        # Rush starts 35 days before, peaks 14 days before
        if 0 < days_diff <= 35:
            # Strong linear pull (1.20x demand)
            ramadan_factor = 1.20 + (0.05 * (1 - abs(days_diff - 14)/21))
    
    return base_cycle * ramadan_factor

df["Seasonality"] = df.apply(get_seasonality_factor, axis=1)

# ============================================================
# 3. WINTER DISEASE FACTOR (The "Crash")
# ============================================================
# Logic: In Jan/Feb, outbreaks are common.
# This factor multiplies demand by < 1.0 when "Outbreak" happens.

df["Disease_Impact"] = 1.0

for i in range(len(df)):
    month = df.loc[i, "Month"]
    
    # Higher probability of outbreak in Dec (12), Jan (1), Feb (2)
    if month in [12, 1, 2]:
        # 30% chance of a "bad week" in winter
        if random.random() < 0.30:
            df.loc[i, "Disease_Impact"] = 0.80  # Demand drops 20% due to mortality
        else:
            df.loc[i, "Disease_Impact"] = 0.92  # General winter sluggishness (8% drop)
    else:
        # Recovery in Spring/Summer
        df.loc[i, "Disease_Impact"] = 1.0 + (random.random() * 0.05) # Normal fluctuations

# ============================================================
# 4. PRICE TRENDS (Exogenous Features)
# ============================================================
trend = np.linspace(0, 1, len(df))

# Prices rising over time (Inflation)
df["Price_Corn"] = 7500 + (11500 * trend) + np.random.normal(0, 800, len(df))
df["Price_Soy"] = df["Price_Corn"] * 1.8 + np.random.normal(0, 1200, len(df))
df["Price_Chick"] = 12 + (28 * trend) + np.random.normal(0, 3, len(df))
df["Price_Meat"] = 30 + (50 * trend) + np.random.normal(0, 4, len(df))

# ============================================================
# 5. FINAL DEMAND CALCULATION
# ============================================================
base_volume = 62000 # Base tons per week

# Price Elasticity: High Corn Price = Slightly Lower Demand
elasticity = 1 - (trend * 0.10)

df["Weekly_Sales_Tons"] = (
    base_volume 
    * df["Seasonality"] 
    * df["Disease_Impact"]
    * elasticity
)

# Add Operational Noise
df["Weekly_Sales_Tons"] += np.random.normal(0, 2500, len(df))
df["Weekly_Sales_Tons"] = df["Weekly_Sales_Tons"].astype(int)

# ============================================================
# 6. EXPORT
# ============================================================
output_cols = ["Date", "Weekly_Sales_Tons", "Price_Corn", "Price_Soy", "Price_Chick", "Price_Meat"]
df[output_cols].to_csv("synthetic_soybean_demand_weekly.csv", index=False)

print(f"✅ Data Generated. Ends on: {df['Date'].iloc[-1].strftime('%Y-%m-%d')}")
print("Winter months (Dec-Feb) now show lower average demand.")