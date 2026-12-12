from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from botocore.response import StreamingBody

import train


def make_rows(raw_data, *updates):
    template = raw_data.iloc[0].to_dict()
    return pd.DataFrame([dict(template, **values) for values in updates])


def test_load_data_reads_mocked_s3(monkeypatch, raw_data):
    expected = raw_data.head(2).copy()
    expected["listing_id"] = ["0007", "0008"]
    content = expected.to_csv(index=False).encode()
    s3 = Mock()
    s3.get_object.return_value = {
        "Body": StreamingBody(BytesIO(content), len(content)),
    }
    client = Mock(return_value=s3)
    monkeypatch.setattr(train.boto3, "client", client)
    for name, value in {
        "MLOPS_USE_LOCAL_COPY": "0",
        "AWS_ACCESS_KEY_ID": "test-id",
        "AWS_SECRET_ACCESS_KEY": "test-secret",
        "S3_ENDPOINT_URL": "https://s3.invalid",
        "S3_BUCKET": "test-bucket",
        "S3_KEY": "prepared/small.csv",
    }.items():
        monkeypatch.setenv(name, value)

    result = train.load_data()

    client.assert_called_once_with(
        "s3", endpoint_url="https://s3.invalid", region_name="ru-central1",
        aws_access_key_id="test-id", aws_secret_access_key="test-secret",
    )
    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/small.csv")
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
    assert result["listing_id"].tolist() == ["0007", "0008"]


def test_load_data_reads_explicit_local_copy(monkeypatch, tmp_path, raw_data):
    path = tmp_path / "small.csv"
    raw_data.to_csv(path, index=False)
    monkeypatch.setenv("MLOPS_USE_LOCAL_COPY", "1")
    monkeypatch.setenv("LOCAL_DATA_PATH", str(path))
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    client = Mock(side_effect=AssertionError("S3 не должен вызываться"))
    monkeypatch.setattr(train.boto3, "client", client)

    result = train.load_data()

    pd.testing.assert_frame_equal(result, raw_data, check_dtype=False)
    client.assert_not_called()


def test_load_data_requires_credentials(monkeypatch):
    monkeypatch.setenv("MLOPS_USE_LOCAL_COPY", "0")
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    client = Mock()
    monkeypatch.setattr(train.boto3, "client", client)

    with pytest.raises(RuntimeError, match="AWS_ACCESS_KEY_ID"):
        train.load_data()

    client.assert_not_called()


def test_prepare_data_keeps_latest_snapshot_and_removes_duplicates(raw_data):
    data = make_rows(
        raw_data,
        {"listing_id": "same", "snapshot_date": "2026-03-21", "price": 80.0},
        {"listing_id": "same", "snapshot_date": "2026-09-17", "price": 120.0},
        {"listing_id": "same", "snapshot_date": "2026-09-17", "price": 120.0},
        {"listing_id": "valid", "snapshot_date": "2026-06-19", "price": 150.0},
        {"listing_id": "test", "snapshot_date": "2026-03-21", "price": 170.0},
    )
    original = data.copy(deep=True)

    result = train.prepare_data(data)

    assert len(result) == 3
    assert result.set_index("group")["price"].to_dict() == {
        "train": 120.0, "valid": 150.0, "test": 170.0,
    }
    assert "listing_id" not in result.columns
    assert "snapshot_date" not in result.columns
    pd.testing.assert_frame_equal(data, original)


def test_prepare_data_preserves_equal_features_with_different_prices(raw_data):
    data = make_rows(
        raw_data,
        {"listing_id": "a", "snapshot_date": "2026-09-17", "price": 100.0},
        {"listing_id": "b", "snapshot_date": "2026-09-17", "price": 200.0},
    )

    result = train.prepare_data(data)

    assert len(result) == 2
    assert set(result["price"]) == {100.0, 200.0}


def test_prepare_data_rejects_conflicting_id_and_snapshot(raw_data):
    data = make_rows(
        raw_data,
        {"listing_id": "same", "snapshot_date": "2026-09-17", "price": 100.0},
        {"listing_id": "same", "snapshot_date": "2026-09-17", "price": 200.0},
    )

    with pytest.raises(ValueError, match="одной пары"):
        train.prepare_data(data)


def test_prepare_data_rejects_missing_column(raw_data):
    with pytest.raises(ValueError, match="latitude"):
        train.prepare_data(raw_data.drop(columns="latitude"))


def test_prepare_data_rejects_unknown_snapshot(raw_data):
    data = make_rows(raw_data, {"snapshot_date": "2026-01-01"})

    with pytest.raises(ValueError, match="Для дат снимков"):
        train.prepare_data(data)


@pytest.mark.parametrize("price", [0.0, np.nan, np.inf])
def test_prepare_data_rejects_invalid_price(raw_data, price):
    data = make_rows(raw_data, {"price": price})

    with pytest.raises(ValueError, match="Цена"):
        train.prepare_data(data)


def test_split_data_returns_expected_groups_without_group_feature(raw_data):
    data = train.prepare_data(make_rows(
        raw_data,
        {"listing_id": "t", "snapshot_date": "2026-09-17", "price": 300.0},
        {"listing_id": "v", "snapshot_date": "2026-06-19", "price": 200.0},
        {"listing_id": "s", "snapshot_date": "2026-03-21", "price": 100.0},
    ))

    training, valid, test = train.split_data(data)

    assert training["price"].tolist() == [300.0]
    assert valid["price"].tolist() == [200.0]
    assert test["price"].tolist() == [100.0]
    assert all("group" not in part.columns for part in (training, valid, test))
    assert "group" in data.columns


def test_split_data_rejects_missing_group(raw_data):
    data = train.prepare_data(make_rows(
        raw_data,
        {"listing_id": "t", "snapshot_date": "2026-09-17", "price": 300.0},
        {"listing_id": "v", "snapshot_date": "2026-06-19", "price": 200.0},
    ))

    with pytest.raises(ValueError, match="Пустой train/valid/test"):
        train.split_data(data)
