from io import BytesIO
from unittest.mock import patch

from train import read_data, split_data


def test_read_data():
    #заменяю данные из s3 маленькой таблицей
    csv = b"snapshot_date,price\n2026-03-21,100\n2026-09-17,200\n"

    with patch("train.boto3.client") as mock_s3:
        mock_s3.return_value.get_object.return_value = {
            "Body": BytesIO(csv)
        }

        data = read_data()

    assert data.shape == (2, 2)
    assert data["price"].tolist() == [100, 200]


def test_split_data():
    import pandas as pd

    data = pd.DataFrame({
        "snapshot_date": [
            "2026-03-21",
            "2026-03-21",
            "2026-06-19",
            "2026-09-17"
        ],
        "price": [100, None, 150, 200]
    })

    train, test = split_data(data)

    assert len(train) == 1
    assert len(test) == 1
    assert train["price"].tolist() == [100]
    assert test["price"].tolist() == [200]