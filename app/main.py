from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StrictBool, StrictInt
from app.config import Settings
from app.decision import PriorityTrack, classify_priority
from app.model_loader import ModelStore


class PredictRequest(BaseModel):
    delay_hours: float = Field(..., ge=0.0, le=168.0)
    failed_delivery_attempts: StrictInt = Field(..., ge=0, le=10)
    alternative_available: StrictBool


class PredictResponse(BaseModel):
    priority: PriorityTrack
    score: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    threshold_used: float = Field(..., ge=0.0, le=1.0)


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or Settings.from_env()
    store = ModelStore(active_settings.model_path, active_settings.model_version)

    application = FastAPI(title="Istidrak Delivery-Exception Triage", version="0.1.0")
    application.state.settings = active_settings
    application.state.model_store = store

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    def ready(request: Request) -> dict[str, str]:
        model_store: ModelStore = request.app.state.model_store
        if not model_store.is_ready:
            raise HTTPException(status_code=503, detail="Model not ready")
        return {"status": "ready", "model_version": model_store.model_version}

    @application.post("/v1/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        model_store: ModelStore = request.app.state.model_store
        cfg: Settings = request.app.state.settings
        if not model_store.is_ready:
            raise HTTPException(status_code=503, detail="Model unavailable")
        score = model_store.predict_score(
            delay_hours=payload.delay_hours,
            failed_delivery_attempts=payload.failed_delivery_attempts,
            alternative_available=payload.alternative_available,
        )
        priority = classify_priority(score=score, threshold=cfg.priority_threshold)
        return PredictResponse(
            priority=priority,
            score=score,
            model_version=model_store.model_version,
            threshold_used=cfg.priority_threshold,
        )

    return application


app = create_app()
