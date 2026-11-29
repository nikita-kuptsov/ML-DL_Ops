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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

SEED = 42
CAT_COLUMNS = ["neighbourhood_cleansed", "property_type", "room_type"]
BASE_COLUMNS = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
] + CAT_COLUMNS
NUM_COLUMNS = [column for column in BASE_COLUMNS if column not in CAT_COLUMNS] + [
    "distance_to_center_km", "bathrooms_per_guest", "bedrooms_per_guest",
    "beds_per_guest", "is_studio", "is_entire_home", "log_minimum_nights",
]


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
        ("model", RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=1,
            max_features=1.0, random_state=SEED, n_jobs=1,
        )),
    ])


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(message)s",
        datefmt="%H:%M:%S", stream=sys.stdout,
    )
    np.random.seed(SEED)
    if not os.getenv("AWS_ACCESS_KEY_ID") or not os.getenv("AWS_SECRET_ACCESS_KEY"):
        raise RuntimeError("Заполните AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY в .env")

    # читаем исходный csv из s3
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name="ru-central1",
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    )
    response = s3.get_object(
        Bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=os.getenv("S3_KEY", "prepared/train.csv"),
    )
    with response["Body"] as body:
        data = pd.read_csv(body, dtype={"listing_id": "string"})
    logging.info("датасет прочитан: %s строк, %s колонок", *data.shape)

    # сохраняем подготовку и разбиение из ноутбука
    data = data.drop_duplicates(subset=BASE_COLUMNS + ["price"]).reset_index(drop=True)
    train, remaining = train_test_split(data, test_size=0.4, random_state=SEED)
    valid, test = train_test_split(remaining, test_size=0.5, random_state=SEED)
    X_train, y_train = train.drop(columns="price"), train["price"]
    X_valid, y_valid = valid.drop(columns="price"), valid["price"]
    X_test, y_test = test.drop(columns="price"), test["price"]

    # сначала обучаем предобработку только на train
    pipeline = make_pipeline()
    prepared_train = pipeline[:-1].fit_transform(X_train, y_train)
    logging.info(
        "данные предобработаны: train=%s, valid=%s, test=%s, признаков после кодирования=%s",
        len(train), len(valid), len(test), prepared_train.shape[1],
    )

    # обучаем выбранный лес
    model = pipeline.named_steps["model"]
    model_name = type(model).__name__
    logging.info("старт обучения: %s", model_name)
    model.fit(prepared_train, y_train)
    valid_rmse = root_mean_squared_error(y_valid, pipeline.predict(X_valid))
    test_rmse = root_mean_squared_error(y_test, pipeline.predict(X_test))
    logging.info("качество %s: RMSE valid=%.2f, RMSE test=%.2f", model_name, valid_rmse, test_rmse)

    # сохраняем весь pipeline в подключённую папку
    model_dir = Path(os.getenv("MODEL_DIR", "/dir_for_docker_volume_1"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)
    logging.info("сохранена модель %s: каталог=%s, файл=%s", model_name, model_dir, model_path.name)


if __name__ == "__main__":
    # имя модуля train нужно для загрузки pickle в другом процессе
    from train import main

    main()
