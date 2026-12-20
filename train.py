import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

import os
import pickle

features = ["accommodates", "bedrooms", "room_type"]


#читаю таблицу из учебного бакета
def read_data():
    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
    )

    response = s3.get_object(
        Bucket="mlops26-course-bucket",
        Key="prepared/listings.csv",
    )

    with response["Body"] as body:
        listings = pd.read_csv(body)

    return listings


#выбираю март для обучения и сентябрь для проверки
def split_data(listings):
    month = pd.to_datetime(listings["snapshot_date"]).dt.to_period("M")

    train = listings[month == "2026-03"].dropna(subset=["price"])
    test = listings[month == "2026-09"].dropna(subset=["price"])

    return train, test


def make_model():
    prepare = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), ["accommodates", "bedrooms"]),
        ("room", OneHotEncoder(handle_unknown="ignore"), ["room_type"]),
    ])

    model = Pipeline([
        ("prepare", prepare),
        ("tree", DecisionTreeRegressor(max_depth=5, random_state=42)),
    ])

    return model


def save_model(model, model_path):
    with open(model_path, "wb") as file:
        pickle.dump(model, file)


def main():
    listings = read_data()
    print(listings.shape)

    train, test = split_data(listings)

    print("Обучение:", len(train))
    print("Проверка:", len(test))

    X_train = train[features]
    y_train = train["price"]

    X_test = test[features]
    y_test = test["price"]

    model = make_model()
    model.fit(X_train, y_train)
    print("Модель обучена")

    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    print("MAE за сентябрь:", round(mae, 2))

    model_path = os.getenv("MODEL_PATH", "model.pkl")
    save_model(model, model_path)

    print("Модель сохранена:", model_path)


if __name__ == "__main__":
    main()