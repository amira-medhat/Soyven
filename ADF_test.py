import pandas as pd
from statsmodels.tsa.stattools import adfuller

# Load data
df = pd.read_csv("synthetic_soybean_demand_weekly.csv", parse_dates=["Date"])
df.set_index("Date", inplace=True)

series = df["Weekly_Sales_Tons"]

# Run ADF test
adf_result = adfuller(series)

print("ADF Statistic:", adf_result[0])
print("p-value:", adf_result[1])
print("Critical Values:")
for key, value in adf_result[4].items():
    print(f"  {key}: {value}")
