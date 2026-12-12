import copy

import numpy as np
import pandas as pd
import pytest

from train import AddFeatures, GroupModeImputer


def test_imputer_uses_train_group_and_global_modes(features):
    imputer = GroupModeImputer().fit(features)
    saved_modes = copy.deepcopy(imputer.group_modes_)
    other = features.iloc[:3].copy()
    other["bathrooms"] = [np.nan, 9.0, np.nan]
    other.loc[other.index[2], "neighbourhood_cleansed"] = "new district"
    before = other.copy(deep=True)

    result = imputer.transform(other)

    assert result["bathrooms"].tolist() == [1.0, 9.0, 2.0]
    pd.testing.assert_frame_equal(other, before)
    for column in saved_modes:
        pd.testing.assert_series_equal(imputer.group_modes_[column], saved_modes[column])


def test_generated_features_have_expected_meaning(features):
    sample = features.iloc[:1].copy()
    before = sample.copy(deep=True)

    result = AddFeatures().fit_transform(sample)

    assert result.iloc[0]["distance_to_center_km"] == pytest.approx(0)
    assert result.iloc[0]["bathrooms_per_guest"] == pytest.approx(0.5)
    assert result.iloc[0]["bedrooms_per_guest"] == pytest.approx(0.5)
    assert result.iloc[0]["beds_per_guest"] == pytest.approx(0.5)
    assert result.iloc[0]["log_minimum_nights"] == pytest.approx(np.log1p(1))
    assert result.iloc[0]["is_studio"] == 0
    assert result.iloc[0]["is_entire_home"] == 1
    pd.testing.assert_frame_equal(sample, before)


def test_studio_and_private_room_flags(features):
    sample = features.iloc[:1].copy()
    sample["bedrooms"] = 0
    sample["room_type"] = "Private room"

    result = AddFeatures().fit_transform(sample)

    assert result.iloc[0]["is_studio"] == 1
    assert result.iloc[0]["is_entire_home"] == 0


def test_pipeline_handles_missing_values_and_new_categories(features, fitted_pipeline):
    other = features.iloc[:3].copy()
    other["bathrooms"] = np.nan
    other.loc[other.index[1], "minimum_nights"] = np.nan
    other.loc[other.index[2], "room_type"] = "unknown room type"
    before = other.copy(deep=True)

    transformed = fitted_pipeline[:-1].transform(other)
    predictions = fitted_pipeline.predict(other)

    assert transformed.shape[0] == len(other)
    assert np.isfinite(transformed).all()
    assert predictions.shape == (len(other),)
    assert np.isfinite(predictions).all()
    pd.testing.assert_frame_equal(other, before)
