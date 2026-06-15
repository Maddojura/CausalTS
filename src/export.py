"""Экспорт результатов анализа."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd

from src.forecast import ForecastResult

#Экспорт таблицы связей в CSV.
def links_to_csv_bytes(links: pd.DataFrame) -> bytes:

    buffer = io.StringIO()
    links.to_csv(buffer, index=False, encoding="utf-8-sig")
    return buffer.getvalue().encode("utf-8-sig")


def build_report_text(
    params: Dict[str, Any],
    links: Optional[pd.DataFrame] = None,
    forecast: Optional[ForecastResult] = None,
    target_col: Optional[str] = None,
) -> str:
    lines = [
        "CausalTS — отчёт анализа",
        "=" * 40,
        f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Параметры анализа:",
    ]

    for key, value in params.items():
        lines.append(f"  - {key}: {value}")

    lines.extend(["", "Обнаруженные связи:"])
    if links is not None and not links.empty:
        for _, row in links.iterrows():
            lines.append(
                f"  {row['source']} -> {row['target']}: "
                f"p={row['p_value']:.6f}, coef={row['coefficient']:.4f}, lag={row['best_lag']}"
            )
    else:
        lines.append("  (значимые связи не обнаружены)")

    if forecast is not None and target_col:
        lines.extend(
            [
                "",
                f"Прогноз для «{target_col}»:",
                f"  MAE: {forecast.mae:.6f}",
                f"  R²:  {forecast.r2:.6f}",
                f"  Горизонт: {len(forecast.forecast_values)} шаг(ов)",
                "",
                "Значения прогноза:",
            ]
        )
        for ts, val in zip(forecast.forecast_index, forecast.forecast_values):
            lines.append(f"  {ts}: {val:.6f}")

    lines.append("")
    lines.append("—" * 40)
    lines.append("Сгенерировано CausalTS (локальный запуск)")
    return "\n".join(lines)

#Кодировка текстового отчета в байты
def report_to_bytes(report_text: str) -> bytes:
    return report_text.encode("utf-8")
