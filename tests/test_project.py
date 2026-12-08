import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app
from train import build_pipeline, read_csv_from_s3


@pytest.fixture
def listings():
    return pd.DataFrame({
        "latitude": [52.3, 52.4, 52.5], "longitude": [4.8, 4.9, 5.0],
        "accommodates": [1, 2, 4], "bathrooms": [1, 1, 2],
        "bedrooms": [1, 1, 2], "beds": [1, np.nan, 3], "minimum_nights": [1, 2, 3],
        "neighbourhood_cleansed": ["A", "B", "A"],
        "property_type": ["Flat", "Flat", "House"],
        "room_type": ["Private room", "Entire home", "Entire home"],
    })


@pytest.fixture
def model(listings):
    return build_pipeline().fit(listings, [80, 120, 200])


def test_read_s3_csv():
    s3 = Mock()
    s3.get_object.return_value = {"Body": BytesIO(b"beds,price\n2,120\n")}
    result = read_csv_from_s3(s3, "test-bucket", "train.csv")
    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="train.csv")
    assert result.to_dict("records") == [{"beds": 2, "price": 120}]


def test_pipeline_predictions(model, listings):
    probe = listings.iloc[:2].copy()
    probe["neighbourhood_cleansed"] = "New area"
    numeric = model.named_steps["preprocessor"].named_transformers_["num"]
    filled = numeric.named_steps["imputer"].transform(probe[numeric.feature_names_in_])
    assert filled[1, list(numeric.feature_names_in_).index("beds")] == 2
    predictions = model.predict(probe)
    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()


def test_saved_pipeline(model, listings, tmp_path):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(model))
    loaded = pickle.loads(path.read_bytes())
    np.testing.assert_allclose(loaded.predict(listings), model.predict(listings))


def test_predict_api(model, listings, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(model))
    monkeypatch.setattr(app, "MODEL_PATH", path)
    listing = listings.iloc[[0]]
    with TestClient(app.app) as client:
        response = client.post("/predict", json=listing.iloc[0].to_dict())
    assert response.status_code == 200
    assert response.json()["predicted_price"] == pytest.approx(model.predict(listing)[0])
