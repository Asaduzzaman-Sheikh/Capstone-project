import os
from pathlib import Path

import joblib
import pandas as pd
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from src.utils.paths import resolve_path


# Load .env from project root once for the whole test session
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


@pytest.fixture(scope="session")
def client():
    """
    Create a TestClient with mocked model/vectorizer loaded into app.state.
    We bypass the real lifespan so tests are fast and do not hit MLflow.
    """
    from app import app

    vectorizer_path = resolve_path("models/tfidf_vectorizer.pkl")
    model_path = resolve_path("models/best_model.pkl")

    if not vectorizer_path.exists() or not model_path.exists():
        pytest.skip("Local model artifacts not found; run dvc repro first.")

    app.state.vectorizer = joblib.load(vectorizer_path)
    app.state.model = joblib.load(model_path)
    app.state.ready = True

    # IMPORTANT: TestClient(app) without `with` does NOT trigger lifespan.
    yield TestClient(app)

    app.state.model = None
    app.state.vectorizer = None
    app.state.ready = False


@pytest.fixture
def sample_reviews_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review": [
                "This movie was absolutely fantastic! I loved every minute.",
                "Terrible film. Boring, awful, and a waste of time.",
                "Brilliant acting and a wonderful story. Highly recommended.",
                "I hated this movie. The plot made no sense at all.",
            ],
            "sentiment": ["positive", "negative", "positive", "negative"],
        }
    )


@pytest.fixture
def tmp_validation_dir(tmp_path, sample_reviews_df):
    df = sample_reviews_df
    df.iloc[:3].to_csv(tmp_path / "train.csv", index=False)
    df.iloc[3:].to_csv(tmp_path / "test.csv", index=False)
    return tmp_path