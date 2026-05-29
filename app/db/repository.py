"""Persistence functions for users, samples, training runs, and verifications."""

from typing import Any

from app.db.database import from_json, get_connection, to_json


def create_user(username: str, full_name: str | None = None) -> dict[str, Any]:
    """Create a user and return it."""

    with get_connection() as connection:
        try:
            cursor = connection.execute(
                "INSERT INTO users (username, full_name) VALUES (?, ?)",
                (username.strip().lower(), full_name),
            )
        except Exception as exc:
            raise ValueError(f"User '{username}' already exists or is invalid.") from exc
        return connection.execute("SELECT * FROM users WHERE id = ?", (cursor.lastrowid,)).fetchone()


def get_user_by_id(user_id: int) -> dict[str, Any]:
    """Fetch a user by id."""

    with get_connection() as connection:
        user = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if not user:
        raise LookupError(f"User id {user_id} was not found.")
    return user


def get_user_by_username(username: str) -> dict[str, Any]:
    """Fetch a user by username."""

    with get_connection() as connection:
        user = connection.execute(
            "SELECT * FROM users WHERE username = ?", (username.strip().lower(),)
        ).fetchone()
    if not user:
        raise LookupError(f"User '{username}' was not found.")
    return user


def list_users() -> list[dict[str, Any]]:
    """Return users with sample counts."""

    with get_connection() as connection:
        return connection.execute(
            """
            SELECT u.*, COUNT(s.id) AS sample_count
            FROM users u
            LEFT JOIN typing_samples s ON s.user_id = u.id
            GROUP BY u.id
            ORDER BY u.created_at DESC
            """
        ).fetchall()


def add_typing_sample(
    user_id: int, phrase: str, raw_events: list[dict[str, Any]], features: dict[str, float]
) -> dict[str, Any]:
    """Store a typing sample."""

    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO typing_samples (user_id, phrase, raw_events_json, features_json)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, phrase, to_json(raw_events), to_json(features)),
        )
        return {"id": cursor.lastrowid, "user_id": user_id, "phrase": phrase, "features": features}


def get_samples(user_id: int | None = None) -> list[dict[str, Any]]:
    """Fetch typing samples, optionally filtered by user."""

    query = "SELECT * FROM typing_samples"
    params: tuple[Any, ...] = ()
    if user_id is not None:
        query += " WHERE user_id = ?"
        params = (user_id,)
    query += " ORDER BY created_at ASC"
    with get_connection() as connection:
        rows = connection.execute(query, params).fetchall()
    for row in rows:
        row["features"] = from_json(row.pop("features_json"))
        row["raw_events"] = from_json(row.pop("raw_events_json"))
    return rows


def save_training_run(selected_model: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Persist metrics for a training run."""

    with get_connection() as connection:
        cursor = connection.execute(
            "INSERT INTO training_runs (selected_model, metrics_json) VALUES (?, ?)",
            (selected_model, to_json(metrics)),
        )
        return {"id": cursor.lastrowid, "selected_model": selected_model, "metrics": metrics}


def latest_training_run() -> dict[str, Any] | None:
    """Return the latest training run, if any."""

    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM training_runs ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    if not row:
        return None
    row["metrics"] = from_json(row.pop("metrics_json"))
    return row


def add_verification_attempt(
    user_id: int,
    phrase: str,
    score: float,
    decision: str,
    model_name: str,
    features: dict[str, float],
) -> dict[str, Any]:
    """Persist and return a verification attempt."""

    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO verification_attempts
                (user_id, phrase, score, decision, model_name, features_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, phrase, score, decision, model_name, to_json(features)),
        )
    return {
        "id": cursor.lastrowid,
        "user_id": user_id,
        "phrase": phrase,
        "score": score,
        "decision": decision,
        "model_name": model_name,
    }


def list_verification_attempts(limit: int = 100) -> list[dict[str, Any]]:
    """Return recent verification attempts."""

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT v.*, u.username
            FROM verification_attempts v
            JOIN users u ON u.id = v.user_id
            ORDER BY v.created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    for row in rows:
        row["features"] = from_json(row.pop("features_json"))
    return rows
