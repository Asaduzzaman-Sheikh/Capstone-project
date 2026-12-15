import os
import random
import sys
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path
from typing import List, Optional

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.logger import get_logger, setup_logging
from src.exceptions import CustomException
from src.utils.paths import resolve_path
from src.utils.mlflow_setup import setup_mlflow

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
        examples=["This movie was absolutely fantastic!"]
    )

class PredictionResponse(BaseModel):
    sentiment: str = Field(..., description="Either 'positive' or 'negative'")
    confidence: float = Field(..., description="Probability of the predicted class")
    model_version: str = Field(..., description="The version of the model used for inference")

class FeaturedReviewResponse(BaseModel):
    id: int
    review: str
    sentiment: str

class FeaturedReviewsResponse(BaseModel):
    reviews: List[FeaturedReviewResponse]

FEATURED_REVIEW_SAMPLES = (
    FeaturedReviewResponse(
        id=1,
        sentiment="positive",
        review="A wonderfully warm film with memorable characters, a clever story, and a finale that stayed with me long after the credits.",
    ),
    FeaturedReviewResponse(
        id=2,
        sentiment="positive",
        review="Beautifully acted and full of heart. Every scene feels purposeful, and I left the theater smiling.",
    ),
    FeaturedReviewResponse(
        id=3,
        sentiment="positive",
        review="Funny, thoughtful, and surprisingly moving. The cast has great chemistry and the soundtrack is perfect.",
    ),
    FeaturedReviewResponse(
        id=4,
        sentiment="positive",
        review="An inventive little gem: sharp dialogue, gorgeous visuals, and a story I can't wait to watch again.",
    ),
    FeaturedReviewResponse(
        id=5,
        sentiment="positive",
        review="The kind of movie that makes two hours fly by. Charming performances, real laughs, and a satisfying ending.",
    ),
    FeaturedReviewResponse(
        id=101,
        sentiment="negative",
        review="A slow, confusing mess with flat dialogue and characters I never cared about. I was checking the time before the halfway point.",
    ),
    FeaturedReviewResponse(
        id=102,
        sentiment="negative",
        review="The plot goes nowhere, the jokes miss, and the performances feel awkward. I left wondering why this movie was made.",
    ),
    FeaturedReviewResponse(
        id=103,
        sentiment="negative",
        review="A forgettable movie with too many clichés and not enough story. Even the promising premise goes nowhere.",
    ),
    FeaturedReviewResponse(
        id=104,
        sentiment="negative",
        review="Loud, overlong, and surprisingly dull. The ending arrives without resolving anything that made the story interesting.",
    ),
    FeaturedReviewResponse(
        id=105,
        sentiment="negative",
        review="The acting is uneven, the pacing drags, and the dialogue sounds forced. This one was not for me.",
    ),
)


# ==========================================
# Lifespan: Load model & vectorizer once
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up: Loading vectorizer and model...")

    # Load vectorizer
    vectorizer_path = resolve_path("models/tfidf_vectorizer.pkl")
    if not vectorizer_path.exists():
        raise CustomException(
            f"Vectorizer not found at {vectorizer_path} -> Run the pipeline first", sys
        )
    app.state.vectorizer = joblib.load(vectorizer_path)
    logger.info(f"Vectorizer loaded from {vectorizer_path} successfully")

    # Configure MLflow & load registered model
    setup_mlflow()
    mlflow.set_experiment("capstone_project_evaluation")

    model_uri = "models:/capstone_xgboost/Staging"
    try:
        app.state.model = mlflow.sklearn.load_model(model_uri)
        logger.info(f"Model loaded from Registry -> {model_uri}")
    except Exception as e:
        logger.warning(f"Could not load from Registry {e} -> Falling back to local model")
        local_model_path = resolve_path("models/best_model.pkl")
        if not local_model_path.exists():
            raise CustomException(
                "No model available in Registry or local disk", sys
            )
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

# Mount static files and templates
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
# Featured Review Endpoint
# ==========================================
@app.get("/featured-reviews", response_model=FeaturedReviewsResponse, tags=["Examples"])
def featured_reviews(exclude_ids: Optional[List[int]] = Query(default=None)):
    excluded_ids = set(exclude_ids or [])
    selected_reviews = []

    for sentiment in ("positive", "negative"):
        available_reviews = [
            review
            for review in FEATURED_REVIEW_SAMPLES
            if review.sentiment == sentiment and review.id not in excluded_ids
        ]
        if not available_reviews:
            raise HTTPException(
                status_code=503,
                detail=f"No new {sentiment} review samples are available.",
            )
        selected_review = random.choice(available_reviews)
        selected_reviews.append(selected_review)
        excluded_ids.add(selected_review.id)

    return FeaturedReviewsResponse(reviews=selected_reviews)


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

        client = mlflow.tracking.MlflowClient()
        versions = client.get_latest_versions("capstone_xgboost", stages=["Staging"])
        model_version = versions[0].version if versions else "unknown"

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