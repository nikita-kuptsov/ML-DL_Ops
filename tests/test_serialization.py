import pickle

import numpy as np
from sklearn.pipeline import Pipeline


def test_pipeline_predictions_survive_pickle(tmp_path, features, fitted_pipeline):
    expected = fitted_pipeline.predict(features)
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(fitted_pipeline, file)

    with path.open("rb") as file:
        loaded = pickle.load(file)

    assert isinstance(loaded, Pipeline)
    assert set(loaded.named_steps) == {"fill_missing", "add_features", "preprocessing", "model"}
    np.testing.assert_allclose(loaded.predict(features), expected)
