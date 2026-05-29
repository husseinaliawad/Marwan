"""Model training, evaluation, and verification utilities."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from app.core.config import get_settings
from app.db import repository
from app.ml.features import FEATURE_ORDER, feature_matrix, vectorize_features

logger = logging.getLogger(__name__)

MODEL_PATH = "best_model.joblib"
PROFILE_PATH = "profiles.json"


class VerificationError(ValueError):
    """Raised when identity verification cannot be completed reliably."""


class UserProfileNotFoundError(VerificationError):
    """Raised when the claimed user has no trained typing profile."""


class ProfileDistanceError(VerificationError):
    """Raised when profile distance cannot be calculated."""


def _model_candidates() -> dict[str, Pipeline]:
    return {
        "Random Forest": Pipeline(
            [("scaler", StandardScaler()), ("model", RandomForestClassifier(n_estimators=150, random_state=42))]
        ),
        "SVM": Pipeline(
            [("scaler", StandardScaler()), ("model", SVC(kernel="rbf", probability=True, random_state=42))]
        ),
        "MLP Neural Network": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1200, random_state=42)),
            ]
        ),
    }


def _calculate_rates(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    total = matrix.sum()
    false_accepts = matrix.sum(axis=0) - np.diag(matrix)
    false_rejects = matrix.sum(axis=1) - np.diag(matrix)
    impostor_attempts = max(1, total - np.diag(matrix).sum())
    genuine_attempts = max(1, total)
    far = float(false_accepts.sum() / impostor_attempts)
    frr = float(false_rejects.sum() / genuine_attempts)
    return {
        "far": far,
        "frr": frr,
        "eer": float((far + frr) / 2.0),
        "confusion_matrix": matrix.tolist(),
    }


def _feature_profile(samples: list[dict[str, Any]]) -> dict[str, Any]:
    matrix = feature_matrix(samples)
    return {
        "feature_order": FEATURE_ORDER,
        "mean": {
            feature: float(value)
            for feature, value in zip(FEATURE_ORDER, matrix.mean(axis=0).tolist())
        },
        "std": {
            feature: float(value)
            for feature, value in zip(FEATURE_ORDER, np.maximum(matrix.std(axis=0), 1.0).tolist())
        },
        "sample_count": len(samples),
    }


def _build_profiles(samples: list[dict[str, Any]]) -> dict[str, Any]:
    profiles: dict[str, Any] = {}
    for user in repository.list_users():
        user_samples = [sample for sample in samples if sample["user_id"] == user["id"]]
        if not user_samples:
            continue
        phrase_profiles = {}
        for phrase in sorted({sample["phrase"] for sample in user_samples}):
            phrase_samples = [sample for sample in user_samples if sample["phrase"] == phrase]
            phrase_profiles[phrase] = _feature_profile(phrase_samples)
        overall_profile = _feature_profile(user_samples)
        profiles[str(user["id"])] = {
            "username": user["username"],
            "feature_order": overall_profile["feature_order"],
            "mean": overall_profile["mean"],
            "std": overall_profile["std"],
            "sample_count": len(user_samples),
            "phrases": phrase_profiles,
        }
    return profiles


def train_models() -> dict[str, Any]:
    """Train Random Forest, SVM, and MLP models and select the best by accuracy."""

    samples = repository.get_samples()
    if len(samples) < 2:
        raise ValueError("At least two typing samples are required before training.")

    users = repository.list_users()
    user_ids = sorted({sample["user_id"] for sample in samples})
    if len(user_ids) < 2:
        logger.warning("Only one user has samples. Saving profile scoring fallback without classifier.")
        profiles = _build_profiles(samples)
        _save_profiles(profiles)
        metrics = {
            "selected_model": "Profile Distance",
            "models": {},
            "accuracy": 0.0,
            "far": 0.0,
            "frr": 0.0,
            "eer": 0.0,
            "confusion_matrix": [],
            "feature_order": FEATURE_ORDER,
            "note": "Add samples for at least two users to compare Random Forest, SVM, and MLP.",
        }
        repository.save_training_run("Profile Distance", metrics)
        return metrics

    X = feature_matrix(samples)
    y_raw = np.array([sample["user_id"] for sample in samples])
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    stratify = y if min(np.bincount(y)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=stratify
    )

    model_results: dict[str, Any] = {}
    best_name = ""
    best_score = -1.0
    best_model: Pipeline | None = None

    for name, model in _model_candidates().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = float(accuracy_score(y_test, predictions))
        rates = _calculate_rates(y_test, predictions, list(range(len(encoder.classes_))))
        model_results[name] = {"accuracy": accuracy, **rates}
        if accuracy > best_score:
            best_name = name
            best_score = accuracy
            best_model = model

    if best_model is None:
        raise RuntimeError("No model could be trained.")

    artifacts_dir = get_settings().artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "encoder": encoder}, artifacts_dir / MODEL_PATH)

    profiles = _build_profiles(samples)
    _save_profiles(profiles)

    best_rates = model_results[best_name]
    metrics = {
        "selected_model": best_name,
        "models": model_results,
        "accuracy": best_rates["accuracy"],
        "far": best_rates["far"],
        "frr": best_rates["frr"],
        "eer": best_rates["eer"],
        "confusion_matrix": best_rates["confusion_matrix"],
        "feature_order": FEATURE_ORDER,
        "users": [{"id": user["id"], "username": user["username"]} for user in users],
    }
    repository.save_training_run(best_name, metrics)
    return metrics


def _save_profiles(profiles: dict[str, Any]) -> None:
    path = get_settings().artifacts_dir / PROFILE_PATH
    path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")


def rebuild_profiles_from_samples() -> dict[str, Any]:
    """Rebuild profile-distance artifacts from all stored enrollment samples."""

    samples = repository.get_samples()
    if not samples:
        raise UserProfileNotFoundError("User profile not found. Please enroll the user first.")
    profiles = _build_profiles(samples)
    _save_profiles(profiles)
    logger.info("Rebuilt profile-distance artifacts for %s users", len(profiles))
    return profiles


def _load_profiles() -> dict[str, Any]:
    path = get_settings().artifacts_dir / PROFILE_PATH
    if not path.exists():
        return rebuild_profiles_from_samples()
    return json.loads(path.read_text(encoding="utf-8"))


def _get_profile_for_user(profiles: dict[str, Any], user_id: int) -> dict[str, Any]:
    profile = profiles.get(str(user_id))
    if profile:
        return profile

    logger.info("Profile missing for user_id=%s; rebuilding profiles from enrollment samples", user_id)
    profiles = rebuild_profiles_from_samples()
    profile = profiles.get(str(user_id))
    if not profile:
        raise UserProfileNotFoundError("User profile not found. Please enroll the user first.")
    return profile


def _select_phrase_profile(profile: dict[str, Any], user_id: int, phrase: str | None) -> dict[str, Any]:
    if not phrase or not isinstance(profile.get("phrases"), dict):
        return profile

    phrase_profile = profile["phrases"].get(phrase)
    if phrase_profile:
        return phrase_profile

    logger.info(
        "Phrase profile missing for user_id=%s phrase=%r; rebuilding profiles from enrollment samples",
        user_id,
        phrase,
    )
    rebuilt_profile = _get_profile_for_user(rebuild_profiles_from_samples(), user_id)
    phrase_profile = rebuilt_profile.get("phrases", {}).get(phrase)
    if not phrase_profile:
        raise UserProfileNotFoundError("User profile not found. Please enroll the user first.")
    return phrase_profile


def _profile_maps(profile: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Return profile mean/std maps while supporting old array-based artifacts."""

    mean = profile.get("mean")
    std = profile.get("std")
    if isinstance(mean, dict) and isinstance(std, dict):
        return (
            {str(key): float(value) for key, value in mean.items()},
            {str(key): max(float(value), 1e-6) for key, value in std.items()},
        )
    if isinstance(mean, list) and isinstance(std, list):
        return (
            {feature: float(value) for feature, value in zip(FEATURE_ORDER, mean)},
            {feature: max(float(value), 1e-6) for feature, value in zip(FEATURE_ORDER, std)},
        )
    raise ProfileDistanceError("Stored profile is malformed and cannot be used for verification.")


def profile_distance_score(user_id: int, features: dict[str, float], phrase: str | None = None) -> dict[str, Any]:
    """Calculate normalized profile distance and similarity score.

    Higher score means the sample is more similar to the user's profile. Distance is
    the mean absolute z-distance across feature keys present in both the extracted
    sample and the stored profile.
    """

    if not features:
        raise ProfileDistanceError("No extracted features were produced from the keystroke events.")

    finite_features = {
        key: float(value)
        for key, value in features.items()
        if isinstance(value, int | float) and np.isfinite(float(value))
    }
    if not finite_features:
        raise ProfileDistanceError("Extracted features are empty or non-numeric.")

    profiles = _load_profiles()
    profile = _get_profile_for_user(profiles, user_id)

    try:
        selected_profile = _select_phrase_profile(profile, user_id, phrase)
        mean_map, std_map = _profile_maps(selected_profile)
        common_keys = sorted(set(finite_features).intersection(mean_map).intersection(std_map))
        if not common_keys:
            raise ProfileDistanceError("No matching feature keys exist between sample and profile.")

        distances = []
        for key in common_keys:
            std = max(abs(std_map[key]), 1e-6)
            distances.append(abs((finite_features[key] - mean_map[key]) / std))

        distance = float(np.mean(distances))
        if not np.isfinite(distance):
            raise ProfileDistanceError("Profile distance calculation produced a non-finite value.")

        score = float(1.0 / (1.0 + distance))
        threshold = get_settings().suspicious_threshold
        drift = "alert" if distance > get_settings().profile_drift_threshold else "normal"
        return {
            "distance": distance,
            "score": max(0.0, min(1.0, score)),
            "threshold": threshold,
            "drift": drift,
            "profile_size": int(selected_profile.get("sample_count") or 0),
            "feature_count": len(common_keys),
            "matching_features": common_keys,
        }
    except VerificationError:
        raise
    except Exception as exc:
        logger.exception("Profile distance calculation failed for user_id=%s", user_id)
        raise ProfileDistanceError(str(exc)) from exc


def verify_identity(user_id: int, features: dict[str, float], phrase: str | None = None) -> dict[str, Any]:
    """Verify a user sample and return score, decision, model, and drift state."""

    settings = get_settings()
    model_file = settings.artifacts_dir / MODEL_PATH
    profile_result = profile_distance_score(user_id, features, phrase)
    model_name = "Profile Distance"
    score = float(profile_result["score"])
    distance = float(profile_result["distance"])

    if model_file.exists():
        try:
            payload = joblib.load(model_file)
            model: Pipeline = payload["model"]
            encoder: LabelEncoder = payload["encoder"]
            encoded_user = None
            for idx, class_id in enumerate(encoder.classes_):
                if int(class_id) == user_id:
                    encoded_user = idx
                    break
            if encoded_user is not None:
                probabilities = model.predict_proba(vectorize_features(features).reshape(1, -1))[0]
                if encoded_user >= len(probabilities):
                    logger.warning(
                        "Ignoring stale classifier artifact because encoder/model classes do not match | user_id=%s encoded_user=%s probability_count=%s",
                        user_id,
                        encoded_user,
                        len(probabilities),
                    )
                else:
                    classifier_score = float(probabilities[encoded_user])
                    score = max(classifier_score, float(profile_result["score"]))
                    latest = repository.latest_training_run()
                    model_name = latest["selected_model"] if latest else "Classifier"
        except Exception:
            logger.exception(
                "Ignoring classifier artifact because it failed during verification | user_id=%s",
                user_id,
            )

    if score >= settings.suspicious_threshold:
        decision = "Genuine User"
    elif score >= settings.impersonation_threshold:
        decision = "Suspicious User"
    else:
        decision = "Impersonation Detected"

    return {
        "score": score,
        "distance": distance,
        "threshold": settings.suspicious_threshold,
        "decision": decision,
        "model": model_name,
        "drift": profile_result["drift"],
        "profile_size": profile_result["profile_size"],
        "feature_count": profile_result["feature_count"],
    }


def feature_importance() -> list[dict[str, float | str]]:
    """Return feature importance for the selected model when available."""

    model_file = get_settings().artifacts_dir / MODEL_PATH
    if not model_file.exists():
        return []
    payload = joblib.load(model_file)
    estimator = payload["model"].named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return []
    values = estimator.feature_importances_
    return [
        {"feature": feature, "importance": float(value)}
        for feature, value in sorted(zip(FEATURE_ORDER, values), key=lambda item: item[1], reverse=True)
    ]
