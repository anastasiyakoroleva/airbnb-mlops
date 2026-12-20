import pandas as pd
import pickle
from train import make_model


def test_pipeline():
    #маленькая таблица с пропуском
    X = pd.DataFrame({
        "accommodates": [2, 4, 1],
        "bedrooms": [1, 2, None],
        "room_type": ["Private room", "Entire home/apt", "Private room"]
    })

    y = [100, 200, 80]

    model = make_model()
    model.fit(X, y)

    transformed = model.named_steps["prepare"].transform(X)
    assert transformed.shape == (3, 4)

    predictions = model.predict(X)
    assert len(predictions) == len(X)


def test_save_load(tmp_path):
    X = pd.DataFrame({
        "accommodates": [2, 4, 1],
        "bedrooms": [1, 2, 1],
        "room_type": ["Private room", "Entire home/apt", "Private room"]
    })

    y = [100, 200, 80]

    model = make_model()
    model.fit(X, y)

    pred_before = model.predict(X)

    #сохраняю и загружаю модель
    path = tmp_path / "model.pkl"

    with open(path, "wb") as file:
        pickle.dump(model, file)

    with open(path, "rb") as file:
        loaded_model = pickle.load(file)

    pred_after = loaded_model.predict(X)

    assert (pred_before == pred_after).all()