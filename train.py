"""Подготовка новых снимков Airbnb, полный Pipeline и контейнерное обучение."""

import logging
import os
import pickle
import sys
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

SEED = 42
DEFAULT_S3_BUCKET = "mlops26-course-bucket"
DEFAULT_S3_KEY = "prepared/listings.csv"
DEFAULT_S3_ENDPOINT = "https://storage.yandexcloud.net"
DATE_TO_GROUP = {
    "2026-09-17": "train",
    "2026-06-19": "valid",
    "2026-03-21": "test",
}
CAT_COLUMNS = ["neighbourhood_cleansed", "property_type", "room_type"]
BASE_COLUMNS = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
] + CAT_COLUMNS
NUM_COLUMNS = [column for column in BASE_COLUMNS if column not in CAT_COLUMNS] + [
    "distance_to_center_km", "bathrooms_per_guest", "bedrooms_per_guest",
    "beds_per_guest", "is_studio", "is_entire_home", "log_minimum_nights",
]
FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_leaf": 8,
    "max_features": 0.7,
    "random_state": SEED,
    "n_jobs": 1,
}


def load_data():
    """По умолчанию читаем S3; локальная копия включается явно."""
    if os.getenv("MLOPS_USE_LOCAL_COPY", "0") == "1":
        path = Path(os.getenv("LOCAL_DATA_PATH", "data/train.csv"))
        logging.info("источник данных: локальная копия %s", path)
        return pd.read_csv(path, dtype={"listing_id": "string"})

    if not os.getenv("AWS_ACCESS_KEY_ID") or not os.getenv("AWS_SECRET_ACCESS_KEY"):
        raise RuntimeError("Задайте AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY в окружении")
    bucket = os.getenv("S3_BUCKET", DEFAULT_S3_BUCKET)
    key = os.getenv("S3_KEY", DEFAULT_S3_KEY)
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", DEFAULT_S3_ENDPOINT),
        region_name="ru-central1",
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def prepare_data(frame):
    """Повторяет выбор строк из новой версии 01_training.ipynb."""
    required = BASE_COLUMNS + ["price", "listing_id", "snapshot_date"]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"В исходной таблице нет колонок: {missing}")
    data = frame[required].copy()
    if data[["listing_id", "snapshot_date"]].isna().any().any():
        raise ValueError("listing_id и snapshot_date должны быть заполнены")
    dates = pd.to_datetime(data["snapshot_date"], format="%Y-%m-%d", errors="raise")
    if not data["snapshot_date"].eq(dates.dt.strftime("%Y-%m-%d")).all():
        raise ValueError("snapshot_date должен иметь формат YYYY-MM-DD")

    data = data.drop_duplicates().reset_index(drop=True)
    if data.duplicated(["listing_id", "snapshot_date"]).any():
        raise ValueError("У одной пары listing_id + snapshot_date различаются значения полей")
    data = data.sort_values("snapshot_date").drop_duplicates("listing_id", keep="last").reset_index(drop=True)
    data["group"] = data["snapshot_date"].map(DATE_TO_GROUP)
    if data["group"].isna().any():
        unknown = sorted(data.loc[data["group"].isna(), "snapshot_date"].unique())
        raise ValueError(f"Для дат снимков не задана группа: {unknown}")

    # Как в исследовательском ноутбуке, после удаления ID/даты убираем
    # совпадения всех оставшихся полей, включая price и group.
    data = data[BASE_COLUMNS + ["price", "group"]].drop_duplicates().reset_index(drop=True)
    data = data.astype({"bedrooms": "Int64", "beds": "Int64"})
    if not np.isfinite(data["price"]).all() or data["price"].le(0).any():
        raise ValueError("Цена должна быть положительным конечным числом")
    if data["accommodates"].isna().any() or data["accommodates"].le(0).any():
        raise ValueError("accommodates должен быть положительным")
    return data


def split_data(data):
    """Группа нужна только для разбиения и не передаётся модели."""
    parts = tuple(
        data.loc[data["group"].eq(group)].drop(columns="group").copy()
        for group in ["train", "valid", "test"]
    )
    if any(part.empty for part in parts):
        raise ValueError("Пустой train/valid/test: проверьте источник listings.csv и даты снимков")
    return parts


class GroupModeImputer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.group_columns_ = ["accommodates"] + CAT_COLUMNS
        self.group_modes_ = {}
        self.global_modes_ = {}
        for column in ["bathrooms", "bedrooms", "beds", "minimum_nights"]:
            known = X.dropna(subset=[column])
            if known.empty:
                raise ValueError(f"В train полностью отсутствует колонка {column!r}")
            self.group_modes_[column] = (
                known.groupby(self.group_columns_, observed=True, dropna=False)[column]
                .agg(lambda values: values.mode().iloc[0])
            )
            self.global_modes_[column] = known[column].mode().iloc[0]
        return self

    def transform(self, X):
        check_is_fitted(self, "group_modes_")
        result = X.copy()
        groups = pd.MultiIndex.from_frame(result[self.group_columns_])
        for column, modes in self.group_modes_.items():
            replacements = pd.Series(modes.reindex(groups).to_numpy(), index=result.index)
            result[column] = result[column].fillna(replacements).fillna(self.global_modes_[column])
        return result


class AddFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.copy()
        center_lat, center_lon = np.radians([51.5074, -0.1278])
        lat = np.radians(result["latitude"])
        lon = np.radians(result["longitude"])
        a = (
            np.sin((lat - center_lat) / 2) ** 2
            + np.cos(lat) * np.cos(center_lat) * np.sin((lon - center_lon) / 2) ** 2
        )
        result["distance_to_center_km"] = 2 * 6371 * np.arcsin(np.sqrt(a.clip(0, 1)))
        for column in ["bathrooms", "bedrooms", "beds"]:
            result[f"{column}_per_guest"] = result[column] / result["accommodates"]
        result["is_studio"] = result["bedrooms"].eq(0).astype("Int64")
        result["is_entire_home"] = result["room_type"].eq("Entire home/apt").astype("Int64")
        result["log_minimum_nights"] = np.log1p(result["minimum_nights"])
        return result


def make_pipeline():
    preprocessing = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLUMNS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLUMNS),
    ])
    return Pipeline([
        ("fill_missing", GroupModeImputer()),
        ("add_features", AddFeatures()),
        ("preprocessing", preprocessing),
        ("model", RandomForestRegressor(**FOREST_PARAMS)),
    ])


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    raw_data = load_data()
    logging.info("датасет прочитан: %s строк, %s колонок", *raw_data.shape)
    data = prepare_data(raw_data)
    train, valid, test = split_data(data)
    X_train, y_train = train[BASE_COLUMNS], train["price"]
    X_valid, y_valid = valid[BASE_COLUMNS], valid["price"]
    X_test, y_test = test[BASE_COLUMNS], test["price"]

    pipeline = make_pipeline()
    prepared_train = pipeline[:-1].fit_transform(X_train, y_train)
    logging.info(
        "данные предобработаны: train=%s, valid=%s, test=%s, признаков после кодирования=%s",
        len(train), len(valid), len(test), prepared_train.shape[1],
    )
    model = pipeline.named_steps["model"]
    model_name = type(model).__name__
    logging.info("старт обучения: %s", model_name)
    model.fit(prepared_train, y_train)
    valid_rmse = root_mean_squared_error(y_valid, pipeline.predict(X_valid))
    test_rmse = root_mean_squared_error(y_test, pipeline.predict(X_test))
    logging.info("качество %s: RMSE valid=%.6f, RMSE test=%.6f", model_name, valid_rmse, test_rmse)

    model_dir = Path(os.getenv("MODEL_DIR", "/dir_for_docker_volume_1"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)
    logging.info("сохранена модель %s: каталог=%s, файл=%s", model_name, model_dir, model_path.name)


if __name__ == "__main__":
    # Стабильное имя train нужно для загрузки пользовательских классов из pickle.
    from train import main

    main()
