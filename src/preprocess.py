"""Базовая предобработка временных рядов."""

from __future__ import annotations

from typing import Optional

import pandas as pd


class PreprocessError(Exception):
    """Ошибка предобработки данных."""


def preprocess(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    resample_freq: Optional[str] = None,
) -> pd.DataFrame:
    """
    Предобрабатывает временной ряд:
    - удаление дубликатов по времени (оставляется последнее значение);
    - линейная интерполяция пропусков;
    - опциональное приведение к заданной частоте.
    """
    if df.empty:
        raise PreprocessError("Невозможно обработать пустой датасет.")

    data = df.copy()
    data = data.drop_duplicates(subset=[timestamp_col], keep="last")
    data = data.sort_values(timestamp_col).reset_index(drop=True)

    feature_cols = [c for c in data.columns if c != timestamp_col]
    data[feature_cols] = data[feature_cols].interpolate(method="linear", limit_direction="both")
    data[feature_cols] = data[feature_cols].bfill().ffill()

    if resample_freq:
        data = _resample(data, timestamp_col, resample_freq)

    if data[feature_cols].isna().all().any():
        raise PreprocessError("После интерполяции остались полностью пустые признаки.")

    return data


def _resample(df: pd.DataFrame, timestamp_col: str, freq: str) -> pd.DataFrame:
    """Приводит ряд к указанной частоте через resample."""
    data = df.set_index(timestamp_col)
    is_datetime = pd.api.types.is_datetime64_any_dtype(data.index)

    if not is_datetime:
        data.index = pd.to_timedelta(data.index, unit="s") + pd.Timestamp("1970-01-01")

    resampled = data.resample(freq).mean()
    resampled[resampled.columns] = resampled.interpolate(method="linear", limit_direction="both")
    resampled = resampled.reset_index()
    resampled = resampled.rename(columns={resampled.columns[0]: timestamp_col})
    return resampled
