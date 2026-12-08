import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC = ["latitude", "longitude", "accommodates", "bathrooms",
               "bedrooms", "beds", "minimum_nights"]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]


def build_pipeline():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=100.0)),
    ])


def read_csv_from_s3(s3, bucket, key):
    response = s3.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        return pd.read_csv(body)


def main():
    s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT_URL"],
                      region_name="ru-central1")
    df = read_csv_from_s3(s3, os.environ["S3_BUCKET"], os.environ["S3_KEY"])
    X_train, X_test, y_train, y_test = train_test_split(
        df[NUMERIC + CATEGORICAL], df["price"], test_size=0.2, random_state=42
    )

    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"MAE:  {mean_absolute_error(y_test, predictions):.2f}")
    print(f"RMSE: {mean_squared_error(y_test, predictions) ** 0.5:.2f}")
    print(f"R²:   {r2_score(y_test, predictions):.3f}")

    model_path = Path("/artifacts/model.pkl")
    with model_path.open("wb") as file:
        pickle.dump(model, file)
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()
