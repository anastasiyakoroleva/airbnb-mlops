import pickle
import pandas as pd
from fastapi.testclient import TestClient
from train import make_model


def test_predict(tmp_path, monkeypatch):
    X = pd.DataFrame({
        "accommodates": [2, 4, 1],
        "bedrooms": [1, 2, 1],
        "room_type": ["Private room", "Entire home/apt", "Private room"]
    })

    y = [100, 200, 80]

    model = make_model()
    model.fit(X, y)

    #сохраняю временную модель для api
    path = tmp_path / "model.pkl"

    with open(path, "wb") as file:
        pickle.dump(model, file)

    monkeypatch.setenv("MODEL_PATH", str(path))

    from app import app

    client = TestClient(app)

    response = client.post("/predict", json={
        "accommodates": 2,
        "bedrooms": 1,
        "room_type": "Private room"
    })

    assert response.status_code == 200
    assert response.json()["predicted_price"] == 100.0