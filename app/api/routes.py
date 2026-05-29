"""FastAPI routes for enrollment, training, verification, and analytics."""

import logging

from fastapi import APIRouter, HTTPException

from app.db import repository
from app.ml.features import extract_features
from app.ml.training import (
    ProfileDistanceError,
    UserProfileNotFoundError,
    feature_importance,
    train_models,
    verify_identity,
)
from app.schemas.keystroke import (
    MetricsResponse,
    RegisterRequest,
    SampleRequest,
    TrainRequest,
    VerificationResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/register")
def register(payload: RegisterRequest) -> dict:
    """Register a new user."""

    try:
        user = repository.create_user(payload.username, payload.full_name)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"message": "User registered", "user": user}


@router.post("/collect-sample")
def collect_sample(payload: SampleRequest) -> dict:
    """Store a typing sample and extracted features."""

    try:
        user = repository.get_user_by_username(payload.username)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    features = extract_features([event.model_dump() for event in payload.events], payload.phrase)
    sample = repository.add_typing_sample(
        user_id=user["id"],
        phrase=payload.phrase,
        raw_events=[event.model_dump() for event in payload.events],
        features=features,
    )
    return {"message": "Sample collected", "sample": sample}


@router.post("/train")
def train(payload: TrainRequest) -> dict:
    """Train models and persist the best one."""

    try:
        metrics = train_models()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info("Training completed. Selected model: %s", metrics["selected_model"])
    return {"message": "Training completed", "metrics": metrics}


@router.post("/verify", response_model=VerificationResponse)
def verify(payload: SampleRequest) -> VerificationResponse:
    """Verify a sample against the claimed user identity."""

    try:
        user = repository.get_user_by_username(payload.username)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    typed_text = payload.typed_text if payload.typed_text is not None else ""
    logger.info(
        "Verification requested | claimed_user=%s expected_phrase=%r typed_phrase=%r event_count=%s",
        user["username"],
        payload.phrase,
        typed_text,
        len(payload.events),
    )

    if typed_text != payload.phrase:
        logger.warning(
            "Verification rejected before ML comparison | claimed_user=%s expected_phrase=%r typed_phrase=%r",
            user["username"],
            payload.phrase,
            typed_text,
        )
        raise HTTPException(
            status_code=400,
            detail="The typed phrase does not match the required phrase.",
        )
    if not payload.events:
        logger.warning("Verification rejected because no keystroke events were captured | claimed_user=%s", user["username"])
        raise HTTPException(status_code=400, detail="Not enough keystroke timing data.")
    if len(payload.events) < 2:
        logger.warning(
            "Verification rejected because too few keystroke events were captured | claimed_user=%s event_count=%s",
            user["username"],
            len(payload.events),
        )
        raise HTTPException(status_code=400, detail="Not enough keystroke timing data.")

    try:
        features = extract_features([event.model_dump() for event in payload.events], payload.phrase)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not features or features.get("hold_max", 0.0) <= 0.0:
        logger.warning(
            "Verification rejected because feature extraction returned insufficient timing data | claimed_user=%s feature_count=%s",
            user["username"],
            len(features),
        )
        raise HTTPException(status_code=400, detail="Not enough keystroke timing data.")

    try:
        result = verify_identity(user["id"], features, payload.phrase)
    except UserProfileNotFoundError as exc:
        logger.warning("Verification rejected because profile is missing | claimed_user=%s", user["username"])
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProfileDistanceError as exc:
        logger.exception("Verification failed during profile distance calculation | claimed_user=%s", user["username"])
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    logger.info(
        (
            "Verification completed | claimed_user=%s expected_phrase=%r typed_phrase=%r "
            "event_count=%s extracted_feature_count=%s matching_feature_count=%s profile_size=%s distance=%.6f "
            "threshold=%.3f decision=%s drift=%s"
        ),
        user["username"],
        payload.phrase,
        typed_text,
        len(payload.events),
        len(features),
        result["feature_count"],
        result["profile_size"],
        result["distance"],
        result["threshold"],
        result["decision"],
        result["drift"],
    )
    repository.add_verification_attempt(
        user_id=user["id"],
        phrase=payload.phrase,
        score=result["score"],
        decision=result["decision"],
        model_name=result["model"],
        features=features,
    )
    return VerificationResponse(
        claimed_user=user["username"],
        typed_phrase_match=True,
        features=features,
        **result,
    )


@router.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    """Return latest training metrics and verification attempts."""

    latest = repository.latest_training_run()
    if latest:
        latest["feature_importance"] = feature_importance()
    return MetricsResponse(
        latest_training_run=latest,
        attempts=repository.list_verification_attempts(),
    )


@router.get("/users")
def users() -> dict:
    """List registered users."""

    return {"users": repository.list_users()}
