import pandas as pd
import joblib
from lightgbm import LGBMRegressor

# Load your CSV files
load_df = pd.read_csv("delhi_load_data.csv", parse_dates=["timestamp"])
weather_df = pd.read_csv("weather_data.csv", parse_dates=["timestamp"])

# Merge
df = pd.merge(load_df, weather_df, on="timestamp", how="left")
df = df.sort_values("timestamp")

# Feature Engineering
df['hour'] = df['timestamp'].dt.hour
df['day'] = df['timestamp'].dt.day
df['month'] = df['timestamp'].dt.month
df['dayofweek'] = df['timestamp'].dt.dayofweek

for s in (1, 24, 168):
    df[f'load_t-{s}'] = df['load'].shift(s)

df['rolling_24'] = df['load'].rolling(24).mean()
df['rolling_168'] = df['load'].rolling(168).mean()

df = df.dropna()

features = ['hour','day','month','dayofweek','temp','humidity',
            'load_t-1','load_t-24','load_t-168','rolling_24','rolling_168']

X = df[features]
y = df['load']

# Train model
model = LGBMRegressor(n_estimators=200)
model.fit(X, y)

# Save model
joblib.dump(model, "lightgbm_model_quick.pkl")

print("Model saved successfully!")
