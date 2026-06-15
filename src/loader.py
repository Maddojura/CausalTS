"""Загрузка и валидация CSV-файлов с временными рядами."""

from __future__ import annotations

import io
from typing import BinaryIO, Tuple, Union

import pandas as pd

TIMESTAMP_CANDIDATES = (
    "timestamp",
    "time",
    "date",
    "datetime",
    "время",
    "время, мин",
)


class DataLoadError(Exception):
    """Ошибка загрузки или валидации данных."""


def _detect_timestamp_column(df: pd.DataFrame) -> str:
    """Определяет колонку временной метки по имени или первую колонку."""
    lower_map = {col: str(col).strip().lower() for col in df.columns}
    for candidate in TIMESTAMP_CANDIDATES:
        for col, lowered in lower_map.items():
            if candidate in lowered:
                return col
    return df.columns[0]


def _parse_timestamp(series: pd.Series) -> pd.Series:
    """Преобразует колонку времени в числовой или datetime формат."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= len(series) * 0.8:
        return numeric

    parsed = pd.to_datetime(series, errors="coerce", dayfirst=True)
    if parsed.notna().sum() >= len(series) * 0.8:
        return parsed

    raise DataLoadError(
        "Не удалось распознать колонку времени. "
        "Убедитесь, что временная метка содержит числа или даты."
    )


def load_csv(source: Union[str, BinaryIO, io.BytesIO]) -> Tuple[pd.DataFrame, str]:
    """
    Загружает CSV и возвращает DataFrame с колонкой timestamp и числовыми признаками.

    Raises:
        DataLoadError: при неверном формате, пустом файле или отсутствии признаков.
    """
    try:
        df = pd.read_csv(source)
    except Exception as exc:
        raise DataLoadError(
            f"Не удалось прочитать CSV-файл. Проверьте формат файла. ({exc})"
        ) from exc

    if df.empty:
        raise DataLoadError("Файл пустой — загрузите CSV с данными.")

    if len(df.columns) < 2:
        raise DataLoadError(
            "Недостаточно колонок: нужны временная метка и хотя бы один числовой признак."
        )

    ts_col = _detect_timestamp_column(df)
    df = df.copy()
    df[ts_col] = _parse_timestamp(df[ts_col])

    if df[ts_col].isna().all():
        raise DataLoadError("Колонка временной метки не содержит допустимых значений.")

    feature_cols = [c for c in df.columns if c != ts_col]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    numeric_features = [c for c in feature_cols if df[c].notna().any()]
    if not numeric_features:
        raise DataLoadError(
            "Не найдено числовых признаков. Добавьте хотя бы одну числовую колонку."
        )

    result = df[[ts_col] + numeric_features].rename(columns={ts_col: "timestamp"})
    result = result.sort_values("timestamp").reset_index(drop=True)
    return result, "timestamp"


def preview(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Возвращает первые n строк для превью."""
    return df.head(n)
