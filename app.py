import os
import sys
from contextlib import asynccontextmanager

import joblib
import mlflow
import mlflow.sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.exceptions import CustomException
from src.logger import get_logger, setup_logging
from src.utils.mlflow_setup import setup_mlflow
from src.utils.paths import resolve_path

setup_logging()
logger = get_logger(__name__)


# ==========================================
# Pydantic Schemas
# ==========================================
class PredictionRequest(BaseModel):
    review: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="The movie review text to classify",
        examples=["This movie was absolutely fantastic!"],
    )


class PredictionResponse(BaseModel):
    sentiment: str = Field(..., description="Either 'positive' or 'negative'")
    confidence: float = Field(..., description="Probability of the predicted class")
    model_version: str = Field(
        ..., description="The version of the model used for inference"
    )


# ==========================================
# Lifespan: Load model & vectorizer once
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up: Loading vectorizer and model...")

    vectorizer_path = resolve_path("models/tfidf_vectorizer.pkl")
    if not vectorizer_path.exists():
        raise CustomException(
            f"Vectorizer not found at {vectorizer_path} -> Run the pipeline first", sys
        )
    app.state.vectorizer = joblib.load(vectorizer_path)
    logger.info(f"Vectorizer loaded from {vectorizer_path} successfully")

    setup_mlflow()
    mlflow.set_experiment("capstone_project_evaluation")

    # Load by ALIAS (modern MLflow API)
    model_uri = "models:/capstone_xgboost@staging"
    try:
        app.state.model = mlflow.sklearn.load_model(model_uri)
        logger.info(f"Model loaded from Registry -> {model_uri}")
    except Exception as e:
        logger.warning(
            f"Could not load from Registry {e} -> Falling back to local model"
        )
        local_model_path = resolve_path("models/best_model.pkl")
        if not local_model_path.exists():
            raise CustomException("No model available in Registry or local disk", sys)
        app.state.model = joblib.load(local_model_path)
        logger.info("Local fallback model loaded")

    app.state.ready = True
    logger.info("Application startup complete. Ready to serve predictions")

    yield

    logger.info("Shutting down: Clearing resources...")
    app.state.model = None
    app.state.vectorizer = None
    app.state.ready = False


# ==========================================
# FastAPI App
# ==========================================
app = FastAPI(
    title="Capstone Sentiment Classifier",
    version="1.0.0",
    description="An industry-grade API for predicting movie review sentiment",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# ==========================================
# Frontend Route
# ==========================================
@app.get("/", include_in_schema=False)
def root(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )


# ==========================================
# Health & Readiness Endpoints
# ==========================================
@app.get("/health", tags=["Operations"])
def health():
    return {"status": "healthy"}


@app.get("/ready", tags=["Operations"])
def ready():
    if not getattr(app.state, "ready", False):
        raise HTTPException(status_code=503, detail="Model not loaded yet.")
    return {"status": "ready", "model_name": "capstone_xgboost"}


# ==========================================
# Prediction Endpoint
# ==========================================
@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(request: PredictionRequest):
    if not getattr(app.state, "ready", False):
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    try:
        from src.utils.text_cleaner import clean_text

        cleaned_review = clean_text(request.review)
        X_input = app.state.vectorizer.transform([cleaned_review])

        prediction = int(app.state.model.predict(X_input)[0])
        prediction_proba = app.state.model.predict_proba(X_input)[0]
        confidence = float(prediction_proba[prediction])

        sentiment = "positive" if prediction == 1 else "negative"

        # Get model version via alias (modern API)
        client = mlflow.tracking.MlflowClient()
        try:
            mv = client.get_model_version_by_alias("capstone_xgboost", "staging")
            model_version = mv.version
        except Exception:
            model_version = "unknown"

        logger.info(f"Prediction: {sentiment} (confidence: {confidence:.4f})")

        return PredictionResponse(
            sentiment=sentiment,
            confidence=round(confidence, 4),
            model_version=str(model_version),
        )

    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


# ==========================================
# Entry Point
# ==========================================
if __name__ == "__main__":
    import uvicorn
    from dotenv import load_dotenv

    load_dotenv()
    setup_logging()

    port = int(os.getenv("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
