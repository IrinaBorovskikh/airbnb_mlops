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


def main():
    s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT_URL"],
                      region_name="ru-central1")
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with response["Body"] as body:
        df = pd.read_csv(body)

    numeric = ["latitude", "longitude", "accommodates", "bathrooms",
               "bedrooms", "beds", "minimum_nights"]
    categorical = ["neighbourhood_cleansed", "property_type", "room_type"]
    X_train, X_test, y_train, y_test = train_test_split(
        df[numeric + categorical], df["price"], test_size=0.2, random_state=42
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=100.0)),
    ])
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
