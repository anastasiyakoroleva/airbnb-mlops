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

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    region_name="ru-central1",
)

# читаю таблицу из учебного бакета
response = s3.get_object(
    Bucket="mlops26-course-bucket",
    Key="prepared/listings.csv",
)

with response["Body"] as body:
    listings = pd.read_csv(body)

print(listings.shape)

# выбираю март для обучения и сентябрь для проверки
month = pd.to_datetime(listings["snapshot_date"]).dt.to_period("M")

train = listings[month == "2026-03"].dropna(subset=["price"])
test = listings[month == "2026-09"].dropna(subset=["price"])

print("Обучение:", len(train))
print("Проверка:", len(test))

#по этим 3 признакам предсказываю цену за ночь
features = ["accommodates", "bedrooms", "room_type"]

X_train = train[features]
y_train = train["price"]

X_test = test[features]
y_test = test["price"]

# заполняю пропуски в числах и кодирую тип комнаты
prepare = ColumnTransformer([
    ("numbers", SimpleImputer(strategy="median"), ["accommodates", "bedrooms"]),
    ("room", OneHotEncoder(handle_unknown="ignore"), ["room_type"]),
])

model = Pipeline([
    ("prepare", prepare),
    ("tree", DecisionTreeRegressor(max_depth=5, random_state=42)),
])

model.fit(X_train, y_train)
print("Модель обучена")

#проверяю прогноз на сентябрьских объявлениях
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
print("MAE за сентябрь:", round(mae, 2))

#при запуске в docker путь к модели зададим через MODEL_PATH
model_path = os.getenv("MODEL_PATH", "model.pkl")

with open(model_path, "wb") as file:
    pickle.dump(model, file)

print("Модель сохранена:", model_path)