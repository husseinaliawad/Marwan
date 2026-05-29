"""Dataset preprocessing pipelines for CMU and KeyRecs keystroke datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def preprocess_cmu(input_path: Path, output_path: Path) -> Path:
    """Normalize the CMU keystroke benchmark into feature rows.

    Expected CMU columns include subject/session/repetition plus timing columns
    such as H.*, DD.*, and UD.*. The function keeps timing features, renames the
    subject identifier to username, and writes a clean CSV suitable for analysis.
    """

    df = pd.read_csv(input_path)
    subject_col = "subject" if "subject" in df.columns else df.columns[0]
    feature_cols = [
        col
        for col in df.columns
        if col.startswith("H.") or col.startswith("DD.") or col.startswith("UD.")
    ]
    if not feature_cols:
        raise ValueError("No CMU timing columns found. Expected H.*, DD.*, or UD.* columns.")
    normalized = df[[subject_col, *feature_cols]].copy()
    normalized = normalized.rename(columns={subject_col: "username"})
    normalized["dataset"] = "CMU"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_path, index=False)
    return output_path


def preprocess_keyrecs(input_path: Path, output_path: Path) -> Path:
    """Normalize KeyRecs event logs into aggregate feature rows.

    KeyRecs exports vary. This pipeline expects a CSV containing a user column
    and key down/up timestamp columns. It uses flexible column aliases so common
    variants can be imported without code changes.
    """

    df = pd.read_csv(input_path)
    username_col = _first_existing(df, ["user", "username", "subject", "participant"])
    down_col = _first_existing(df, ["keydown", "key_down", "press_time", "down_time"])
    up_col = _first_existing(df, ["keyup", "key_up", "release_time", "up_time"])
    if not username_col or not down_col or not up_col:
        raise ValueError("KeyRecs CSV must include user, key down, and key up timestamp columns.")

    df["hold_time"] = pd.to_numeric(df[up_col], errors="coerce") - pd.to_numeric(df[down_col], errors="coerce")
    grouped = (
        df.groupby(username_col)
        .agg(
            hold_mean=("hold_time", "mean"),
            hold_std=("hold_time", "std"),
            hold_min=("hold_time", "min"),
            hold_max=("hold_time", "max"),
            event_count=("hold_time", "count"),
        )
        .reset_index()
        .rename(columns={username_col: "username"})
    )
    grouped["dataset"] = "KeyRecs"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(output_path, index=False)
    return output_path


def _first_existing(df: pd.DataFrame, names: list[str]) -> str | None:
    lower_map = {col.lower(): col for col in df.columns}
    for name in names:
        if name in lower_map:
            return lower_map[name]
    return None


def dataset_summary(path: Path) -> dict[str, Any]:
    """Return a compact summary for a preprocessed CSV file."""

    df = pd.read_csv(path)
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "users": int(df["username"].nunique()) if "username" in df.columns else 0,
    }
