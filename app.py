import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import zipfile

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Soybean Meal Demand Forecast",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. FORCE LIGHT THEME & CLEAN UI (CSS)
# ============================================================
st.markdown("""
    <style>
    /* FORCE LIGHT MODE: Backgrounds */
    .stApp {
        background-color: #ffffff;
    }
    .block-container {
        padding-top: 2rem;
        background-color: #ffffff;
    }
    
    /* CARD STYLING (Metrics) */
    div[data-testid="stMetric"] {
        background-color: #f8f9fa; /* Light Grey */
        border: 1px solid #e9ecef;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        color: #212529; /* Dark Text */
    }
    
    /* TEXT VISIBILITY FIXES */
    h1, h2, h3, h4, p, label, .stMarkdown {
        color: #212529 !important; /* Force Black/Dark Grey */
        font-family: 'Segoe UI', sans-serif;
    }
    
    /* SIDEBAR STYLING */
    section[data-testid="stSidebar"] {
        background-color: #f1f3f5;
        border-right: 1px solid #dee2e6;
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================
# 3. DATA LOADING
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_csv("synthetic_soybean_demand_weekly.csv", parse_dates=["Date"])
    df.set_index("Date", inplace=True)
    return df

@st.cache_resource
def load_models():
    # 1. Open the ZIP archive
    with zipfile.ZipFile("sarimax_model.zip", "r") as z:
        # 2. Open the specific PKL file inside the ZIP
        with z.open("sarimax_model.pkl") as f:
            model = pickle.load(f)

    # 1. Open the ZIP archive
    with zipfile.ZipFile("exog_scaler.zip", "r") as z:
        # 2. Open the specific PKL file inside the ZIP
        with z.open("exog_scaler.pkl") as f:
            scaler = pickle.load(f)         

        
    return model, scaler

try:
    df = load_data()
    model, scaler = load_models()
except FileNotFoundError:
    st.error("⚠️ Error: Model files not found. Please run the training pipeline first.")
    st.stop()

# ============================================================
# 4. SIDEBAR (SIMPLIFIED)
# ============================================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2622/2622416.png", width=50)
    st.title("Settings")
    
    st.markdown("### 📅 Time Horizon")
    weeks_ahead = st.slider("Weeks to Forecast", min_value=2, max_value=12, value=4)
    
    st.markdown("---")
    st.info("ℹ️ **Note:** Forecast assumes current market prices remain stable for the next 4 weeks.")

# ============================================================
# 5. FORECAST LOGIC (STATUS QUO)
# ============================================================
# Create Future Dates
future_dates = pd.date_range(start=df.index[-1], periods=weeks_ahead + 1, freq='W-FRI')[1:]

# Create Future Market Data (Extrapolate Last Known Prices)
future_exog = pd.DataFrame({
    "Price_Corn": [df["Price_Corn"].iloc[-1]] * weeks_ahead,
    "Price_Soy": [df["Price_Soy"].iloc[-1]] * weeks_ahead,
    "Price_Chick": [df["Price_Chick"].iloc[-1]] * weeks_ahead,
    "Price_Meat": [df["Price_Meat"].iloc[-1]] * weeks_ahead
}, index=future_dates)

# Scale
scaled_future_exog = pd.DataFrame(
    scaler.transform(future_exog),
    index=future_exog.index,
    columns=future_exog.columns
)

# Predict
forecast = model.get_forecast(steps=weeks_ahead, exog=scaled_future_exog)
forecast_mean = forecast.predicted_mean
conf_int = forecast.conf_int()

# ============================================================
# 6. MAIN DASHBOARD LAYOUT
# ============================================================
st.title("🌱 Weekly Soybean Meal Demand Forecast")
st.markdown(f"**Latest Data Point:** {df.index[-1].strftime('%d %B %Y')}")
st.markdown("---")

# --- SECTION A: KPI METRICS ---
col1, col2, col3 = st.columns(3)

# Calculate Deltas
avg_forecast = int(forecast_mean.mean())
last_actual = int(df["Weekly_Sales_Tons"].iloc[-1])
delta_val = avg_forecast - last_actual

# DYNAMIC LABELS
period_label = f"(Next {weeks_ahead} Weeks)"

with col1:
    st.metric(
        label=f"Avg. Weekly Demand {period_label}",
        value=f"{avg_forecast:,} Tons",
        delta=f"{delta_val:,} vs Last Week"
    )

with col2:
    st.metric(
        label="Conservative Estimate",
        value=f"{int(conf_int.iloc[:, 0].mean()):,} Tons",
        delta_color="off",
        help="If the market is bad, expect at least this much."
    )

with col3:
    st.metric(
        label="Optimistic Estimate",
        value=f"{int(conf_int.iloc[:, 1].mean()):,} Tons",
        delta_color="off",
        help="If the market is good, demand could reach this high."
    )

st.markdown("### ") # Spacer

# --- SECTION B: INTERACTIVE CHART (PLOTLY) ---
st.subheader("📈 Soybean Demand Trend")

# Prepare Data
history = df.tail(24) # Last 6 months

# Initialize Plotly Figure
fig = go.Figure()

# 1. Add Historical Data (Blue Line)
fig.add_trace(go.Scatter(
    x=history.index,
    y=history["Weekly_Sales_Tons"],
    mode='lines',
    name='Actual Sales',
    line=dict(color='#002b5c', width=3),
    hovertemplate='%{x|%d %b}: %{y:,.0f} Tons<extra></extra>'
))

# 2. Add Forecast Data (Orange Dashed Line)
fig.add_trace(go.Scatter(
    x=forecast_mean.index,
    y=forecast_mean,
    mode='lines+markers',
    name='AI Forecast',
    line=dict(color='#ff6b00', width=3, dash='dash'),
    marker=dict(size=6),
    hovertemplate='%{x|%d %b}: %{y:,.0f} Tons<extra></extra>'
))

# 3. Add Confidence Interval (The "Wide Area")
# Upper Bound (Invisible Line)
fig.add_trace(go.Scatter(
    x=forecast_mean.index,
    y=conf_int.iloc[:, 1],
    mode='lines',
    line=dict(width=0),
    showlegend=False,
    hoverinfo='skip'
))

# Lower Bound (Filled Area)
fig.add_trace(go.Scatter(
    x=forecast_mean.index,
    y=conf_int.iloc[:, 0],
    mode='lines',
    fill='tonexty', # Fills area between this trace and the one above it
    fillcolor='rgba(255, 107, 0, 0.15)', # Light Orange with transparency
    line=dict(width=0),
    name='Confidence Range (80%)',
    hoverinfo='skip'
))

# Layout Styling
fig.update_layout(
    xaxis_title="Week",
    yaxis_title="Volume (Tons)",
    template="plotly_white",
    hovermode="x unified", # Shows all values for a week in one tooltip
    margin=dict(l=0, r=0, t=0, b=0),
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, xanchor="left")
)

st.plotly_chart(fig, use_container_width=True)

# --- EXPLANATION FOOTER ---
st.info("""
**💡 Why is the shaded area wide?** The orange shaded area represents the **"Cone of Uncertainty."** * A **narrow** area means the AI is very confident (market conditions are stable).
* A **wide** area means there is higher volatility or risk. 
    
Even if the main forecast (dashed line) is slightly off, actual sales usually fall somewhere inside this shaded safety zone.
""")

# --- SECTION C: CLEAN DATA TABLE ---
st.markdown("### ")
st.subheader("📋 Soybean Forecast Data")

# Create simple table
table_df = pd.DataFrame({
    "Week Ending": forecast_mean.index.strftime('%Y-%m-%d'),
    "Forecast (Tons)": forecast_mean.values.astype(int),
    "Low Estimate": conf_int.iloc[:, 0].values.astype(int),
    "High Estimate": conf_int.iloc[:, 1].values.astype(int)
})

# Display using native Streamlit table (Cleanest option)
st.dataframe(
    table_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Forecast (Tons)": st.column_config.NumberColumn(format="%d Tons"),
        "Low Estimate": st.column_config.NumberColumn(format="%d Tons"),
        "High Estimate": st.column_config.NumberColumn(format="%d Tons"),
    }
)