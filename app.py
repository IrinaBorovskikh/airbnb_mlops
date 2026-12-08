import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


MODEL_PATH = Path("/artifacts/model.pkl")


@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(lifespan=lifespan)


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.post("/predict")
def predict(listing: Listing):
    features = pd.DataFrame([listing.model_dump()])
    price = app.state.model.predict(features)[0]
    return {"predicted_price": float(price)}
