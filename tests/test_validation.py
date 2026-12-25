from types import SimpleNamespace

import pandas as pd
import pytest

from src.data.validation import DataValidator
from src.exceptions import DataValidationError


def make_dummy_cfg():
    validation = SimpleNamespace(
        required_columns=["review", "sentiment"],
        min_rows=2,
        max_null_fraction=0.2,
        expected_data_types={"review": "object", "sentiment": "object"},
    )
    raw_artifact = SimpleNamespace(
        interim_data_dir="data/interim",
        train_data_file="train.csv",
        test_data_file="test.csv",
    )
    output = SimpleNamespace(raw_artifact=raw_artifact)
    data = SimpleNamespace(validation=validation)
    return SimpleNamespace(data=data, output=output)


def _make_df():
    return pd.DataFrame(
        {
            "review": ["great movie", "terrible film", "wonderful", "awful"],
            "sentiment": ["positive", "negative", "positive", "negative"],
        }
    )


def test_validator_accepts_valid_data(tmp_path, monkeypatch):
    df = _make_df()
    df.to_csv(tmp_path / "train.csv", index=False)
    df.to_csv(tmp_path / "test.csv", index=False)

    monkeypatch.setattr("src.data.validation.resolve_path", lambda p: tmp_path)

    validator = DataValidator(make_dummy_cfg())
    validator.run()


def test_validator_rejects_missing_columns(tmp_path, monkeypatch):
    df = _make_df().drop(columns=["sentiment"])
    df.to_csv(tmp_path / "train.csv", index=False)
    df.to_csv(tmp_path / "test.csv", index=False)

    monkeypatch.setattr("src.data.validation.resolve_path", lambda p: tmp_path)

    validator = DataValidator(make_dummy_cfg())
    with pytest.raises(DataValidationError):
        validator.run()
