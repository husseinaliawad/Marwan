"""Feature extraction for keystroke dynamics."""

from __future__ import annotations

import math
from statistics import mean, pstdev
from typing import Any

import numpy as np

FEATURE_ORDER = [
    "hold_mean",
    "hold_std",
    "hold_min",
    "hold_max",
    "flight_mean",
    "flight_std",
    "press_press_mean",
    "press_press_std",
    "release_press_mean",
    "release_press_std",
    "digraph_hold_mean",
    "digraph_flight_mean",
    "typing_speed_cps",
    "duration_ms",
    "event_count",
]


def _safe_mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def _safe_min(values: list[float]) -> float:
    return float(min(values)) if values else 0.0


def _safe_max(values: list[float]) -> float:
    return float(max(values)) if values else 0.0


def extract_features(events: list[dict[str, Any]], phrase: str) -> dict[str, float]:
    """Extract fixed-length keystroke dynamics features from raw key events.

    The browser records keydown and keyup timestamps. This function pairs keydowns
    and keyups by physical key code and derives timing features used by the ML
    models and fallback profile distance scoring.
    """

    if not events:
        raise ValueError("Not enough keystroke timing data.")

    normalized = sorted(events, key=lambda item: item["timestamp"])
    keydowns: list[dict[str, Any]] = []
    keyups_by_code: dict[str, list[float]] = {}
    pending_downs: dict[str, list[dict[str, Any]]] = {}
    hold_times: list[float] = []

    for event in normalized:
        code = str(event["code"])
        if event["event_type"] == "keydown":
            down = {"code": code, "key": event["key"], "timestamp": float(event["timestamp"])}
            keydowns.append(down)
            pending_downs.setdefault(code, []).append(down)
        elif event["event_type"] == "keyup":
            keyups_by_code.setdefault(code, []).append(float(event["timestamp"]))
            if pending_downs.get(code):
                down = pending_downs[code].pop(0)
                hold_times.append(max(0.0, float(event["timestamp"]) - down["timestamp"]))

    press_press = [
        keydowns[idx + 1]["timestamp"] - keydowns[idx]["timestamp"]
        for idx in range(len(keydowns) - 1)
    ]

    release_press: list[float] = []
    flight_times: list[float] = []
    for idx in range(len(keydowns) - 1):
        current = keydowns[idx]
        next_down = keydowns[idx + 1]
        releases = [up for up in keyups_by_code.get(current["code"], []) if up >= current["timestamp"]]
        if releases:
            latency = next_down["timestamp"] - releases[0]
            release_press.append(latency)
            flight_times.append(latency)

    duration_ms = (
        normalized[-1]["timestamp"] - normalized[0]["timestamp"] if len(normalized) > 1 else 0.0
    )
    typing_speed_cps = (len(phrase) / (duration_ms / 1000.0)) if duration_ms > 0 else 0.0

    features = {
        "hold_mean": _safe_mean(hold_times),
        "hold_std": _safe_std(hold_times),
        "hold_min": _safe_min(hold_times),
        "hold_max": _safe_max(hold_times),
        "flight_mean": _safe_mean(flight_times),
        "flight_std": _safe_std(flight_times),
        "press_press_mean": _safe_mean(press_press),
        "press_press_std": _safe_std(press_press),
        "release_press_mean": _safe_mean(release_press),
        "release_press_std": _safe_std(release_press),
        "digraph_hold_mean": _safe_mean(hold_times[: max(0, len(phrase) - 1)]),
        "digraph_flight_mean": _safe_mean(flight_times[: max(0, len(phrase) - 1)]),
        "typing_speed_cps": float(typing_speed_cps),
        "duration_ms": float(duration_ms),
        "event_count": float(len(normalized)),
    }
    return {key: float(0.0 if math.isnan(value) else value) for key, value in features.items()}


def vectorize_features(features: dict[str, float]) -> np.ndarray:
    """Convert feature dictionary to a model-ready vector."""

    return np.array([features.get(name, 0.0) for name in FEATURE_ORDER], dtype=float)


def feature_matrix(samples: list[dict[str, Any]]) -> np.ndarray:
    """Build a matrix from repository sample rows."""

    return np.vstack([vectorize_features(sample["features"]) for sample in samples])
