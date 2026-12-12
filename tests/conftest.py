import pickle
import socket

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
import train


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch, tmp_path):
    for name in [
        "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
        "S3_BUCKET", "S3_KEY", "S3_ENDPOINT_URL", "LOCAL_DATA_PATH",
    ]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MLOPS_USE_LOCAL_COPY", "0")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "model"))

    def blocked(*args, **kwargs):
        raise AssertionError("Тест попытался обратиться к внешнему сервису")

    monkeypatch.setattr(train.boto3, "client", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


@pytest.fixture
def features():
    rows = []
    bathrooms = [1, 1, 1, 2, np.nan, 1, 2, 2, 3, 2, np.nan, 2]
    for i in range(12):
        first_group = i < 6
        rows.append({
            "latitude": 51.5074 + i * 0.001,
            "longitude": -0.1278 - i * 0.001,
            "accommodates": 2 if first_group else 4,
            "bathrooms": bathrooms[i],
            "bedrooms": 1 if first_group else 2,
            "beds": 1 if first_group else 3,
            "minimum_nights": 1 + i % 3,
            "neighbourhood_cleansed": "Westminster" if first_group else "Camden",
            "property_type": "Entire rental unit" if first_group else "Entire home",
            "room_type": "Entire home/apt" if first_group else "Private room",
        })
    frame = pd.DataFrame(rows)
    frame.loc[4, "beds"] = np.nan
    frame.loc[9, "bedrooms"] = np.nan
    frame.loc[10, "minimum_nights"] = np.nan
    return frame


@pytest.fixture
def target(features):
    return pd.Series(80 + np.arange(len(features)) * 10, name="price")


@pytest.fixture
def raw_data(features, target):
    frame = features.copy()
    frame["price"] = target
    frame["listing_id"] = [f"{i:03d}" for i in range(len(frame))]
    frame["snapshot_date"] = [
        "2026-03-21", "2026-06-19", "2026-09-17",
    ] * 4
    return frame


@pytest.fixture
def fitted_pipeline(features, target):
    pipeline = train.make_pipeline().set_params(
        model__n_estimators=5, model__max_depth=2,
        model__min_samples_leaf=1, model__max_features=1.0,
        model__random_state=train.SEED, model__n_jobs=1,
    )
    return pipeline.fit(features, target)


@pytest.fixture
def payload(features):
    return features.iloc[0].to_dict()


@pytest.fixture
def client(tmp_path, monkeypatch, fitted_pipeline):
    with (tmp_path / "model.pkl").open("wb") as file:
        pickle.dump(fitted_pipeline, file)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with TestClient(app) as test_client:
        yield test_client
