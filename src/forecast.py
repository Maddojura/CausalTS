"""Прогнозирование временных рядов линейной регрессией с лагами."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

#Конфигурация прогнозирования
@dataclass
class ForecastConfig:
    horizon: int = 5
    n_lags: int = 5
    target_col: str = ""

#Результат построения прогноза
@dataclass
class ForecastResult:
    history_index: List
    history_values: List[float]
    forecast_index: List
    forecast_values: List[float]
    mae: float
    r2: float
    test_actual: List[float]
    test_predicted: List[float]

#Обучает линейную модель с лаговыми признаками и строит прогноз на n-шагов. Модель обучается на всех признаках с лагами целевой переменной.
def train_and_forecast(
    df: pd.DataFrame,
    config: ForecastConfig,
    timestamp_col: str = "timestamp",
) -> ForecastResult:
    if config.target_col not in df.columns:
        raise ValueError(f"Целевая переменная «{config.target_col}» не найдена в данных.")

    horizon = max(1, min(config.horizon, 20))
    n_lags = max(1, min(config.n_lags, 10))

    feature_cols = [c for c in df.columns if c != timestamp_col]
    data = df.copy().reset_index(drop=True)
    timestamps = data[timestamp_col].tolist()

    X, y = _build_lag_matrix(data, feature_cols, config.target_col, n_lags)
    if len(y) < n_lags + 5:
        raise ValueError("Недостаточно данных для обучения модели прогноза.")

    split = int(len(y) * 0.8)
    model = LinearRegression()
    model.fit(X[:split], y[:split])

    test_pred = model.predict(X[split:])
    test_actual = y[split:]
    mae = float(mean_absolute_error(test_actual, test_pred))
    r2 = float(r2_score(test_actual, test_pred))

    history_start = n_lags + split
    history_idx = timestamps[history_start:]
    history_vals = y[split:].tolist()

    forecast_vals: List[float] = []
    forecast_idx: List = []
    working = data[feature_cols].values.astype(float).copy()
    last_ts = timestamps[-1]

    for step in range(1, horizon + 1):
        row_features = _extract_lag_features(working, feature_cols, config.target_col, n_lags)
        pred = float(model.predict(row_features.reshape(1, -1))[0])
        forecast_vals.append(pred)
        forecast_idx.append(_next_timestamp(last_ts, timestamps, step))

        new_row = working[-1].copy()
        target_idx = feature_cols.index(config.target_col)
        new_row[target_idx] = pred
        working = np.vstack([working, new_row])

    return ForecastResult(
        history_index=history_idx,
        history_values=history_vals,
        forecast_index=forecast_idx,
        forecast_values=forecast_vals,
        mae=mae,
        r2=r2,
        test_actual=test_actual.tolist(),
        test_predicted=test_pred.tolist(),
    )

#Формирует матрицу признаков с лагами и вектор целевой переменной
def _build_lag_matrix(
    data: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    n_lags: int,
) -> Tuple[np.ndarray, np.ndarray]:

    values = data[feature_cols].values.astype(float)
    rows = []
    targets = []

    for i in range(n_lags, len(values)):
        lag_block = []
        for lag in range(1, n_lags + 1):
            lag_block.extend(values[i - lag].tolist())
        rows.append(lag_block)
        targets.append(values[i, feature_cols.index(target_col)])

    return np.array(rows), np.array(targets)

#Извлекает лаговые признаки из последних n_lags строк
def _extract_lag_features(
    values: np.ndarray,
    feature_cols: List[str],
    target_col: str,
    n_lags: int,
) -> np.ndarray:
    lag_block = []
    for lag in range(1, n_lags + 1):
        lag_block.extend(values[-lag].tolist())
    return np.array(lag_block)

#Вычисляет следующую временную метку на основе шага сетки
def _next_timestamp(last_ts, all_timestamps: List, step: int):
    if len(all_timestamps) >= 2:
        if pd.api.types.is_datetime64_any_dtype(type(all_timestamps[0])):
            delta = all_timestamps[-1] - all_timestamps[-2]
            return last_ts + delta * step
        try:
            delta = float(all_timestamps[-1]) - float(all_timestamps[-2])
            return float(last_ts) + delta * step
        except (TypeError, ValueError):
            pass
    return len(all_timestamps) + step - 1
