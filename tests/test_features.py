from app.ml.features import FEATURE_ORDER, extract_features, vectorize_features


def test_extract_features_returns_fixed_vector():
    events = [
        {"key": "a", "code": "KeyA", "event_type": "keydown", "timestamp": 0.0},
        {"key": "a", "code": "KeyA", "event_type": "keyup", "timestamp": 90.0},
        {"key": "b", "code": "KeyB", "event_type": "keydown", "timestamp": 140.0},
        {"key": "b", "code": "KeyB", "event_type": "keyup", "timestamp": 220.0},
    ]
    features = extract_features(events, "ab")
    vector = vectorize_features(features)
    assert len(vector) == len(FEATURE_ORDER)
    assert features["hold_mean"] == 85.0
    assert features["typing_speed_cps"] > 0
