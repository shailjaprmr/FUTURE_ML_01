import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import numpy as np
#phase 1
# 1. LOAD DATA
df = pd.read_csv('mock_kaggle.csv')

# 2. DATA CLEANING
# Convert 'data' column to datetime and rename columns for clarity
df['data'] = pd.to_datetime(df['data'])
df = df.rename(columns={
    'data': 'Date',
    'venda': 'Sales',
    'estoque': 'Stock',
    'preco': 'Price'
})

# Sort by date to ensure time continuity
df = df.sort_values('Date')

# 3. AGGREGATION & HANDLING NULLS
# Aggregate to daily level (in case there are multiple entries per day)
df_daily = df.groupby('Date').agg({
    'Sales': 'sum',
    'Stock': 'mean',
    'Price': 'mean'
}).reset_index()

# Create a complete date range to identify missing days in the record
all_dates = pd.date_range(start=df_daily['Date'].min(), end=df_daily['Date'].max(), freq='D')
df_daily = df_daily.set_index('Date').reindex(all_dates).reset_index().rename(columns={'index': 'Date'})

# Fill gaps:
# - Sales: 0 for days with no records
# - Price/Stock: Carry forward the last known value (forward fill)
df_daily['Sales'] = df_daily['Sales'].fillna(0)
df_daily['Price'] = df_daily['Price'].ffill().bfill()
df_daily['Stock'] = df_daily['Stock'].ffill().bfill()

# 4. FEATURE ENGINEERING
# Rolling Averages: Smooth out daily fluctuations
df_daily['Rolling_Mean_7'] = df_daily['Sales'].rolling(window=7, min_periods=1).mean()
df_daily['Rolling_Mean_30'] = df_daily['Sales'].rolling(window=30, min_periods=1).mean()


# Holiday Flags: Marking key retail events
def add_holiday_features(df):
    # Fixed Holidays
    df['Is_Christmas'] = ((df['Date'].dt.month == 12) & (df['Date'].dt.day == 25)).astype(int)
    df['Is_NewYear'] = ((df['Date'].dt.month == 1) & (df['Date'].dt.day == 1)).astype(int)

    # Dynamic Holiday: Black Friday (approximate: 4th Friday of Nov)
    def check_black_friday(dt):
        if dt.month == 11 and dt.weekday() == 4:  # 4 = Friday
            return 1 if 22 <= dt.day <= 28 else 0
        return 0

    df['Is_BlackFriday'] = df['Date'].apply(check_black_friday)
    return df


df_daily = add_holiday_features(df_daily)

# Basic Time Features
df_daily['DayOfWeek'] = df_daily['Date'].dt.dayofweek
df_daily['Month'] = df_daily['Date'].dt.month
df_daily['Year'] = df_daily['Date'].dt.year
df_daily['Is_Weekend'] = df_daily['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)

# 5. SAVE PROCESSED DATA
df_daily.to_csv('cleaned_retail_data.csv', index=False)

print(f"Dataset shape: {df_daily.shape}")
print(df_daily.head())

#phase 2

# 1. Load your cleaned data from Phase 1
df = pd.read_csv('cleaned_retail_data.csv')

# 2. Prepare Date Index
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
df = df.set_index('Date')

# Set the frequency explicitly to 'D' (Daily)
df = df.asfreq('D')

# 3. Train the Model (Holt-Winters)
# We use seasonal_periods=7 because retail sales usually repeat weekly
model = ExponentialSmoothing(df['Sales'],
                             trend='add',
                             seasonal='add',
                             seasonal_periods=7).fit()

# 4. Forecast the next 90 days
forecast_steps = 90
forecast_values = model.forecast(forecast_steps)

# 5. Create a DataFrame for the output
future_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=forecast_steps)
forecast_df = pd.DataFrame({
    'ds': future_dates,
    'yhat': forecast_values.values
})

# 6. Create Confidence Intervals (+/- 15% margin)
forecast_df['yhat_lower'] = forecast_df['yhat'] * 0.85
forecast_df['yhat_upper'] = forecast_df['yhat'] * 1.15

# 7. Save
forecast_df.to_csv('sales_forecast_output.csv', index=False)

print("sales_forecast_output.csv' created.")