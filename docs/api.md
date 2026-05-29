# API Documentation

Base URL for local development: `http://127.0.0.1:8000`

FastAPI also exposes interactive OpenAPI documentation at `/docs` and ReDoc at `/redoc`.

## POST /register

Registers a new user.

```json
{
  "username": "marwan",
  "full_name": "Marwan Student"
}
```

## POST /collect-sample

Stores a typing sample and extracted keystroke features.

```json
{
  "username": "marwan",
  "phrase": "secure graduation project",
  "events": [
    {"key": "s", "code": "KeyS", "event_type": "keydown", "timestamp": 10.2},
    {"key": "s", "code": "KeyS", "event_type": "keyup", "timestamp": 92.6}
  ]
}
```

## POST /train

Trains Random Forest, SVM, and MLP Neural Network models when samples from at least two users exist. If only one user exists, the system stores a profile-distance fallback until more users are enrolled.

```json
{"force": true}
```

## POST /verify

Verifies a claimed identity and returns one of:

- `Genuine User`
- `Suspicious User`
- `Impersonation Detected`

The request body includes the required phrase, the text actually typed by the user, and captured keyboard events. The API rejects phrase mismatches before running ML/profile comparison.

```json
{
  "username": "marwan",
  "phrase": "Never share passwords or active sessions",
  "typed_text": "Never share passwords or active sessions",
  "events": [
    {"key": "N", "code": "KeyN", "event_type": "keydown", "timestamp": 10.2},
    {"key": "N", "code": "KeyN", "event_type": "keyup", "timestamp": 92.6}
  ]
}
```

Successful response:

```json
{
  "claimed_user": "marwan",
  "typed_phrase_match": true,
  "model": "Profile Distance",
  "distance": 0.123,
  "score": 0.87,
  "threshold": 0.65,
  "decision": "Genuine User",
  "drift": "normal",
  "features": {}
}
```

## GET /metrics

Returns the latest training run, model comparison metrics, confusion matrix, feature importance when available, and recent verification attempts.

## GET /users

Returns registered users and sample counts.
