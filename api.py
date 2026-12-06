from contextlib import asynccontextmanager
import logging
import os
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from train import BASE_COLUMNS, CAT_COLUMNS


class Listing(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, str_strip_whitespace=True,
    )
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: int | None = Field(default=None, ge=0)
    beds: int | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


@asynccontextmanager
async def lifespan(app):
    model_path = Path(os.getenv("MODEL_DIR", "/dir_for_docker_volume_1")) / "model.pkl"
    with model_path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    expected_steps = {"fill_missing", "add_features", "preprocessing", "model"}
    if not isinstance(app.state.pipeline, Pipeline) or not expected_steps.issubset(app.state.pipeline.named_steps):
        raise RuntimeError("model.pkl должен содержать полный Pipeline; выполните train.py или 02_pipeline.ipynb")
    logging.getLogger("uvicorn.error").info("Pipeline загружен из %s", model_path)
    yield


app = FastAPI(title="Airbnb Price API", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing, request: Request) -> dict[str, float]:
    data = pd.DataFrame([listing.model_dump()])
    # превращаем null в числовые nan перед предобработкой
    numeric_columns = [column for column in BASE_COLUMNS if column not in CAT_COLUMNS]
    data[numeric_columns] = data[numeric_columns].astype("float64")
    prediction = request.app.state.pipeline.predict(data)[0]
    return {"prediction": float(prediction)}
