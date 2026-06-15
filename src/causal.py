"""Причинный анализ на основе теста Грейнджера."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

#Конфигурация для причинного аналаза
@dataclass
class CausalConfig:
    max_lag: int = 3
    p_value_threshold: float = 0.05

#Одна причинная-связь
@dataclass
class CausalLink:
    source: str
    target: str
    p_value: float
    coefficient: float
    best_lag: int

#Выполняет попарный тест Грейнджера для всех числовых признаков.
#Возвращает таблицу связей, отфильтрованную по порогу p-value.

def run_granger_analysis(
    df: pd.DataFrame,
    config: CausalConfig,
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:

    feature_cols = [c for c in df.columns if c != timestamp_col]
    if len(feature_cols) < 2:
        return pd.DataFrame(columns=["source", "target", "p_value", "coefficient", "best_lag"])

    max_lag = max(1, min(config.max_lag, len(df) // 4))
    links: List[CausalLink] = []

    for target in feature_cols:
        for source in feature_cols:
            if source == target:
                continue

            pair = df[[target, source]].dropna()
            if len(pair) <= max_lag + 5:
                continue

            try:
                results = grangercausalitytests(
                    pair.values,
                    maxlag=max_lag,
                )
            except Exception:
                continue

            best_lag = 1
            best_p = 1.0
            best_f = 0.0

            for lag, result in results.items():
                f_test = result[0]["ssr_ftest"]
                p_val = float(f_test[1])
                f_stat = float(f_test[0])
                if p_val < best_p:
                    best_p = p_val
                    best_f = f_stat
                    best_lag = int(lag)

            if best_p <= config.p_value_threshold:
                coef = _lag_coefficient(pair[target], pair[source], best_lag)
                links.append(
                    CausalLink(
                        source=source,
                        target=target,
                        p_value=best_p,
                        coefficient=coef,
                        best_lag=best_lag,
                    )
                )

    if not links:
        return pd.DataFrame(columns=["source", "target", "p_value", "coefficient", "best_lag"])

    table = pd.DataFrame(
        [
            {
                "source": link.source,
                "target": link.target,
                "p_value": round(link.p_value, 6),
                "coefficient": round(link.coefficient, 6),
                "best_lag": link.best_lag,
            }
            for link in links
        ]
    )
    return table.sort_values("p_value").reset_index(drop=True)

#Оценка коэффициент связи source -> target на заданном лаге.
def _lag_coefficient(target: pd.Series, source: pd.Series, lag: int) -> float:

    y = target.iloc[lag:].values
    x = source.iloc[:-lag].values
    if len(x) < 2 or np.std(x) == 0:
        return 0.0
    corr = np.corrcoef(x, y)[0, 1]
    return float(corr) if np.isfinite(corr) else 0.0
