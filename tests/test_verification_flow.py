import pytest
import joblib
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from app.core.config import get_settings
from app.db import repository
from app.db.database import initialize_database
from app.main import app
from app.ml.features import extract_features
from app.ml.training import MODEL_PATH, profile_distance_score, train_models


PHRASE = "Never share passwords or active sessions"


@pytest.fixture()
def isolated_app(tmp_path):
    settings = get_settings()
    original_database_path = settings.database_path
    original_artifacts_dir = settings.artifacts_dir
    settings.database_path = tmp_path / "test_keystroke.db"
    settings.artifacts_dir = tmp_path / "artifacts"
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    initialize_database(settings.database_path)
    try:
        yield TestClient(app)
    finally:
        settings.database_path = original_database_path
        settings.artifacts_dir = original_artifacts_dir


def make_events(phrase: str = PHRASE, hold: float = 90.0, gap: float = 45.0) -> list[dict]:
    events = []
    timestamp = 0.0
    for index, char in enumerate(phrase):
        code = "Space" if char == " " else f"Key{char.upper()}"
        current_hold = hold + (index % 3)
        events.append(
            {"key": char, "code": code, "event_type": "keydown", "timestamp": timestamp}
        )
        events.append(
            {
                "key": char,
                "code": code,
                "event_type": "keyup",
                "timestamp": timestamp + current_hold,
            }
        )
        timestamp += current_hold + gap + (index % 2)
    return events


def enroll_user(username: str = "verified_user") -> dict:
    user = repository.create_user(username, "Verified User")
    for offset in range(3):
        events = make_events(hold=90.0 + offset, gap=45.0 + offset)
        features = extract_features(events, PHRASE)
        repository.add_typing_sample(user["id"], PHRASE, events, features)
    train_models()
    return user


def test_correct_phrase_same_user_does_not_return_zero_score(isolated_app):
    client = isolated_app
    enroll_user()

    response = client.post(
        "/verify",
        json={
            "username": "verified_user",
            "phrase": PHRASE,
            "typed_text": PHRASE,
            "events": make_events(hold=91.0, gap=46.0),
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["typed_phrase_match"] is True
    assert body["model"] == "Profile Distance"
    assert body["score"] > 0.0
    assert isinstance(body["distance"], float)
    assert body["decision"] in {"Genuine User", "Suspicious User", "Impersonation Detected"}


def test_wrong_phrase_fails_before_ml_comparison(isolated_app):
    client = isolated_app
    repository.create_user("phrase_user", "Phrase User")

    response = client.post(
        "/verify",
        json={
            "username": "phrase_user",
            "phrase": PHRASE,
            "typed_text": f"{PHRASE}x",
            "events": make_events(),
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The typed phrase does not match the required phrase."


def test_missing_user_profile_returns_clear_error(isolated_app):
    client = isolated_app
    repository.create_user("missing_profile", "Missing Profile")

    response = client.post(
        "/verify",
        json={
            "username": "missing_profile",
            "phrase": PHRASE,
            "typed_text": PHRASE,
            "events": make_events(),
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "User profile not found. Please enroll the user first."


def test_empty_keystroke_events_return_clear_error(isolated_app):
    client = isolated_app
    repository.create_user("empty_events", "Empty Events")

    response = client.post(
        "/verify",
        json={
            "username": "empty_events",
            "phrase": PHRASE,
            "typed_text": PHRASE,
            "events": [],
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Not enough keystroke timing data."


def test_profile_distance_returns_real_numeric_value(isolated_app):
    user = enroll_user("distance_user")
    features = extract_features(make_events(hold=91.0, gap=46.0), PHRASE)

    result = profile_distance_score(user["id"], features, PHRASE)

    assert isinstance(result["distance"], float)
    assert result["distance"] >= 0.0
    assert 0.0 < result["score"] <= 1.0
    assert result["feature_count"] > 0


def test_stale_classifier_artifact_does_not_raise_500(isolated_app):
    client = isolated_app
    settings = get_settings()
    enroll_user("stale_model_user")

    X = [[0.0], [1.0], [2.0]]
    y = [0, 1, 2]
    stale_model = Pipeline(
        [("scaler", StandardScaler()), ("model", DummyClassifier(strategy="uniform"))]
    )
    stale_model.fit(X, y)
    encoder = LabelEncoder()
    encoder.fit([10, 11, 12, 13])
    joblib.dump({"model": stale_model, "encoder": encoder}, settings.artifacts_dir / MODEL_PATH)

    response = client.post(
        "/verify",
        json={
            "username": "stale_model_user",
            "phrase": PHRASE,
            "typed_text": PHRASE,
            "events": make_events(hold=91.0, gap=46.0),
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["model"] == "Profile Distance"
    assert response.json()["score"] > 0.0


def test_missing_profile_artifact_is_rebuilt_when_samples_exist(isolated_app):
    client = isolated_app
    settings = get_settings()
    user = repository.create_user("auto_profile_user", "Auto Profile User")
    events = make_events(hold=95.0, gap=55.0)
    repository.add_typing_sample(user["id"], PHRASE, events, extract_features(events, PHRASE))

    profile_path = settings.artifacts_dir / "profiles.json"
    if profile_path.exists():
        profile_path.unlink()

    response = client.post(
        "/verify",
        json={
            "username": "auto_profile_user",
            "phrase": PHRASE,
            "typed_text": PHRASE,
            "events": make_events(hold=96.0, gap=56.0),
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["score"] > 0.0
    assert profile_path.exists()
