"""Small helpers shared by more than one agent."""

import json
import numpy as np
import pandas as pd

DATE_COLUMNS = ("start_date", "end_date")


def to_native(obj):
    """Recursively convert numpy scalar types (np.int64, np.float64, np.bool_)
    to native Python types. Needed because pandas/statsmodels/SHAP hand back
    numpy scalars everywhere — even round(np.float64(x), 1) is STILL a numpy
    float, not a Python float — and LangGraph's checkpointer can only
    serialize plain Python/JSON types. Apply this once at the end of any
    agent that does numeric work, rather than hunting every call site."""
    if isinstance(obj, dict):
        return {to_native(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def df_to_records(df: pd.DataFrame) -> list:
    """Convert a DataFrame to plain, JSON/msgpack-serializable records.
    Required because LangGraph's checkpointer serializes the FULL state
    after every node once interrupt() is in use — a raw DataFrame (and its
    Timestamp columns, and its numpy-typed values) isn't serializable as-is,
    so it never belongs in state directly."""
    df = df.copy()
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str)
    return to_native(df.to_dict(orient="records"))


def records_to_df(records: list) -> pd.DataFrame:
    """Reverse of df_to_records — reconstruct a DataFrame with proper date
    dtypes from the plain records pulled out of state."""
    df = pd.DataFrame(records)
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def parse_llm_json(raw_text: str) -> dict:
    """Strip markdown code fences if present, then parse as JSON. Models
    sometimes wrap a 'JSON only' response in ```json fences despite
    instructions not to — this handles that gracefully rather than crashing."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)
