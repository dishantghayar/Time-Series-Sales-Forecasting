from fastapi import FastAPI
import pickle

app = FastAPI()

model = pickle.load(open("models/model.pkl", "rb"))

@app.get("/")
def home():
    return {"message": "Sales Forecast API Running"}

@app.get("/forecast")
def forecast(steps: int = 7):
    prediction = model.forecast(steps=steps)
    return {"forecast": prediction.tolist()}