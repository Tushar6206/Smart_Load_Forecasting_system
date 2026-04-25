# dashboard_app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib, os
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Smart Load Forecasting — Dashboard", layout="wide")

DATA_DIR = "."
os.makedirs(DATA_DIR, exist_ok=True)

LOAD_FILENAME = "delhi_load_data.csv"
WEATHER_FILENAME = "weather_data.csv"

LGB_MODEL = os.path.join(DATA_DIR, "lightgbm_model_quick.pkl")

st.title("Smart Load Forecasting — Implementation Dashboard (with upload)")

# ---------------- Sidebar ----------------
st.sidebar.header("Data Upload")

uploaded_load = st.sidebar.file_uploader("Upload Load CSV", type=["csv"])
uploaded_weather = st.sidebar.file_uploader("Upload Weather CSV", type=["csv"])

# ---------------- Load Data ----------------
load_df = None
weather_df = None

# Use uploaded files (fresh start)
if uploaded_load is not None and uploaded_weather is not None:
    load_df = pd.read_csv(uploaded_load)
    weather_df = pd.read_csv(uploaded_weather)

    if "timestamp" not in load_df.columns or "timestamp" not in weather_df.columns:
        st.error("Both CSV files must contain a 'timestamp' column.")
        st.stop()

    load_df["timestamp"] = pd.to_datetime(load_df["timestamp"])
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"])

# If nothing uploaded → show message
elif uploaded_load is None and uploaded_weather is None:
    st.info("Please upload both Load and Weather CSV files to start.")
    st.stop()

# If only one uploaded
else:
    st.warning("Please upload BOTH Load and Weather CSV files.")
    st.stop()

# Merge
df = pd.merge(load_df, weather_df, on="timestamp", how="left")
df = df.sort_values("timestamp").reset_index(drop=True)

# ---------------- Feature Engineering ----------------
def add_features(df):
    df = df.copy()
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['month'] = df['timestamp'].dt.month
    df['dayofweek'] = df['timestamp'].dt.dayofweek

    for s in (1, 24, 168):
        df[f'load_t-{s}'] = df['load'].shift(s)

    df['rolling_24'] = df['load'].rolling(24).mean()
    df['rolling_168'] = df['load'].rolling(168).mean()

    df = df.dropna().reset_index(drop=True)
    return df

df = add_features(df)

# ---------------- Date Filtering ----------------
min_date = df['timestamp'].min().date()
max_date = df['timestamp'].max().date()

start_date = st.sidebar.date_input("Start date", min_date, min_value=min_date, max_value=max_date)
end_date = st.sidebar.date_input("End date", max_date, min_value=min_date, max_value=max_date)

mask = (df['timestamp'].dt.date >= start_date) & (df['timestamp'].dt.date <= end_date)
df_filtered = df.loc[mask].reset_index(drop=True)

# ---------------- KPIs ----------------
st.subheader("Overview & KPIs")
c1, c2, c3, c4 = st.columns(4)

c1.metric("Records", len(df_filtered))
c2.metric("Start", str(df_filtered['timestamp'].min().date()))
c3.metric("End", str(df_filtered['timestamp'].max().date()))
c4.metric("Avg Load", f"{df_filtered['load'].mean():.1f}")

# ---------------- Time Series ----------------
st.subheader("Time-series: Load & Weather")

col1, col2 = st.columns([2,1])

with col1:
    fig = px.line(df_filtered, x='timestamp', y='load', title="Hourly Load")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    if 'temp' in df_filtered.columns:
        fig2 = px.line(df_filtered, x='timestamp', y=['temp','humidity'],
                       title="Weather (Temp & Humidity)")
        st.plotly_chart(fig2, use_container_width=True)

# ---------------- Model Prediction ----------------
st.subheader("Model Predictions")

LGB_MODEL = "lightgbm_model_quick.pkl"

def safe_load_model(path):
    if os.path.exists(path):
        return joblib.load(path)
    return None

lgb_model = safe_load_model(LGB_MODEL)

if lgb_model is None:
    st.warning("LightGBM model file not found. Make sure 'lightgbm_model_quick.pkl' is in the same folder as this app.")
else:
    feats = ['hour','day','month','dayofweek','temp','humidity',
             'load_t-1','load_t-24','load_t-168','rolling_24','rolling_168']

    Xp = df_filtered[feats]
    preds = lgb_model.predict(Xp)

    df_filtered['predicted_load'] = preds

    mae = mean_absolute_error(df_filtered['load'], preds)
    mse = mean_squared_error(df_filtered['load'], preds)
    rmse = np.sqrt(mse)

    st.write(f"MAE: {mae:.2f} | RMSE: {rmse:.2f}")

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df_filtered['timestamp'],
                              y=df_filtered['load'],
                              mode='lines', name='Actual'))
    fig3.add_trace(go.Scatter(x=df_filtered['timestamp'],
                              y=df_filtered['predicted_load'],
                              mode='lines', name='Predicted'))

    st.plotly_chart(fig3, use_container_width=True)

# ---------------- Correlation ----------------
st.subheader("Correlation Heatmap")

cor_cols = [c for c in df_filtered.columns if c not in ['timestamp']]
corr = df_filtered[cor_cols].corr()

st.plotly_chart(px.imshow(corr, text_auto=True), use_container_width=True)

# ---------------- Duck Curve ----------------
st.subheader("Duck Curve (Average Hourly Load Pattern)")

# Create hourly average profile
duck_df = df_filtered.copy()
duck_df['hour'] = duck_df['timestamp'].dt.hour

hourly_profile = duck_df.groupby('hour')['load'].mean().reset_index()

import plotly.express as px
fig_duck = px.line(hourly_profile,
                   x='hour',
                   y='load',
                   markers=True,
                   title="Average Load by Hour of Day")

st.plotly_chart(fig_duck, use_container_width=True)


# ---------------- Download ----------------
st.subheader("Download Filtered Dataset")
csv = df_filtered.to_csv(index=False)
st.download_button("Download CSV", csv, "filtered_data.csv", "text/csv")
