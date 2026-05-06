import pandas as pd
import pickle
from xgboost import XGBRegressor

df = pd.read_excel("Forecasting Case- Study.xlsx")
df.columns = ['state', 'date', 'sales', 'category']

df['date'] = pd.to_datetime(df['date'])

models = {}

for state in df['state'].unique():
    data = df[df['state'] == state].copy()

    data = data.set_index('date').asfreq('D')
    data['sales'] = data['sales'].ffill()

    data['lag_1'] = data['sales'].shift(1)
    data['lag_7'] = data['sales'].shift(7)
    data['rolling_mean'] = data['sales'].rolling(7).mean()
    data['day_of_week'] = data.index.dayofweek

    data = data.dropna()

    X = data[['lag_1','lag_7','rolling_mean','day_of_week']]
    y = data['sales']

    model = XGBRegressor()
    model.fit(X, y)

    models[state] = model

with open("models/models.pkl", "wb") as f:
    pickle.dump(models, f)

print("Models saved successfully!")
