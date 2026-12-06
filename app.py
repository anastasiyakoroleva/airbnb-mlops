import os
import pickle

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

#загружаю модель один раз при запуске
model_path = os.getenv("MODEL_PATH", "model.pkl")
with open(model_path, "rb") as file:
    model = pickle.load(file)


class Listing(BaseModel):
    accommodates: int
    bedrooms: float
    room_type: str


@app.post("/predict")
def predict(listing: Listing):
    #собираю одну строку с теми же колонками, что при обучении
    row = pd.DataFrame([listing.model_dump()])
    price = model.predict(row)[0]
    return {"predicted_price": round(float(price), 2)}