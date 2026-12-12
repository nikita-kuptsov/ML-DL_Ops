import math
import pickle
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

import api
from train import BASE_COLUMNS, CAT_COLUMNS


def as_frame(payload):
    frame = pd.DataFrame([payload])
    numeric = [column for column in BASE_COLUMNS if column not in CAT_COLUMNS]
    frame[numeric] = frame[numeric].astype("float64")
    return frame


def test_predict_matches_pipeline(client, payload, fitted_pipeline):
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"prediction"}
    assert math.isfinite(result["prediction"])
    expected = fitted_pipeline.predict(as_frame(payload))[0]
    assert result["prediction"] == pytest.approx(expected)


def test_predict_fills_null_and_omitted_numbers(client, payload, fitted_pipeline):
    optional = ["bathrooms", "bedrooms", "beds", "minimum_nights"]
    with_nulls = dict(payload, **{column: None for column in optional})
    omitted = {key: value for key, value in payload.items() if key not in optional}

    null_response = client.post("/predict", json=with_nulls)
    omitted_response = client.post("/predict", json=omitted)

    assert null_response.status_code == omitted_response.status_code == 200
    assert null_response.json() == omitted_response.json()
    expected = fitted_pipeline.predict(as_frame(with_nulls))[0]
    assert null_response.json()["prediction"] == pytest.approx(expected)


def test_predict_accepts_unseen_category(client, payload, fitted_pipeline):
    payload = dict(payload, room_type="new room type")
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    expected = fitted_pipeline.predict(as_frame(payload))[0]
    assert response.json()["prediction"] == pytest.approx(expected)


@pytest.mark.parametrize("changes", [
    {"accommodates": 0},
    {"latitude": 91},
    {"longitude": -181},
    {"bathrooms": -1},
    {"beds": 1.5},
    {"minimum_nights": 0},
    {"room_type": "   "},
    {"latitude": "NaN"},
    {"group": "test"},
])
def test_predict_rejects_invalid_values(client, payload, changes):
    response = client.post("/predict", json=dict(payload, **changes))

    assert response.status_code == 422
    assert response.json()["detail"]


def test_predict_requires_category(client, payload):
    payload = {key: value for key, value in payload.items() if key != "room_type"}
    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"]


def test_startup_loads_once_without_training(tmp_path, monkeypatch, fitted_pipeline, payload):
    with (tmp_path / "model.pkl").open("wb") as file:
        pickle.dump(fitted_pipeline, file)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    load = Mock(wraps=api.pickle.load)
    monkeypatch.setattr(api.pickle, "load", load)

    def forbid_fit(*args, **kwargs):
        raise AssertionError("API не должен запускать обучение")

    monkeypatch.setattr(Pipeline, "fit", forbid_fit)
    monkeypatch.setattr(RandomForestRegressor, "fit", forbid_fit)

    with TestClient(api.app) as client:
        first = client.post("/predict", json=payload)
        second = client.post("/predict", json=payload)

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert load.call_count == 1


def test_startup_requires_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError):
        with TestClient(api.app):
            pass


@pytest.mark.parametrize("artifact", [
    {"not": "a pipeline"},
    Pipeline([("model", RandomForestRegressor(n_estimators=1))]),
])
def test_startup_rejects_incomplete_artifact(tmp_path, monkeypatch, artifact):
    with (tmp_path / "model.pkl").open("wb") as file:
        pickle.dump(artifact, file)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))

    with pytest.raises(RuntimeError, match="model.pkl должен содержать полный Pipeline"):
        with TestClient(api.app):
            pass
