"""Управление конфигурацией анализа (JSON)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

#Параметры приложения для воспроизводимости экспериментов.
@dataclass
class AppConfig:
    max_lag: int = 3
    p_value_threshold: float = 0.05
    forecast_horizon: int = 5
    forecast_n_lags: int = 5
    resample_freq: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        return cls(
            max_lag=int(data.get("max_lag", 3)),
            p_value_threshold=float(data.get("p_value_threshold", 0.05)),
            forecast_horizon=int(data.get("forecast_horizon", 5)),
            forecast_n_lags=int(data.get("forecast_n_lags", 5)),
            resample_freq=data.get("resample_freq"),
        )
    def to_dict(self) -> dict:
        return asdict(self)

def load_config(path: str | Path) -> AppConfig:
    """Загружает конфигурацию из JSON-файла."""
    with open(path, "r", encoding="utf-8") as f:
        return AppConfig.from_dict(json.load(f))

def save_config(config: AppConfig, path: str | Path) -> None:
    """Сохраняет конфигурацию в JSON-файл."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, ensure_ascii=False, indent=2)
