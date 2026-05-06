from fastapi import FastAPI, HTTPException
import pickle
import numpy as np

app = FastAPI(title="Sales Forecast API")

with open("models/models.pkl", "rb") as f:
    models = pickle.load(f)

@app.get("/")
def home():
    return {"message": "Forecast API is running"}

@app.get("/predict/{state}")
def predict_state(state: str):

    if state not in models:
        raise HTTPException(status_code=404, detail="State not found")

    model = models[state]

    last_values = np.array([[200, 180, 190, 3]])

    forecast = []

    for _ in range(56):
        pred = model.predict(last_values)[0]
        forecast.append(float(pred))

        last_values = np.roll(last_values, -1)
        last_values[0][-1] = pred

    return {"state": state, "forecast": forecast}
