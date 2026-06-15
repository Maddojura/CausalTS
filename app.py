"""
CausalTS — веб-приложение для причинного анализа временных рядов.

Запуск: streamlit run app.py
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.causal import CausalConfig, run_granger_analysis
from src.config_manager import AppConfig, load_config, save_config
from src.export import build_report_text, links_to_csv_bytes, report_to_bytes
from src.forecast import ForecastConfig, train_and_forecast
from src.loader import DataLoadError, load_csv, preview
from src.preprocess import PreprocessError, preprocess
from src.visualize import figure_to_png_bytes, render_causal_graph, render_forecast_plot

DEFAULT_CONFIG_PATH = "config/default_config.json"

st.set_page_config(
    page_title="CausalTS",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _init_session_state():
    defaults = {
        "raw_df": None,
        "processed_df": None,
        "links": None,
        "forecast_result": None,
        "causal_fig": None,
        "forecast_fig": None,
        "status": "Загрузите CSV-файл для начала работы.",
        "config": AppConfig(),
        "analysis_params": {},
        "target_col": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_default_config():
    try:
        st.session_state.config = load_config(DEFAULT_CONFIG_PATH)
    except Exception:
        st.session_state.config = AppConfig()


def _reset_pipeline(keep_config: bool = True):
    """Полный перезапуск пайплайна (задел F-07)."""
    config = st.session_state.config if keep_config else AppConfig()
    st.session_state.raw_df = None
    st.session_state.processed_df = None
    st.session_state.links = None
    st.session_state.forecast_result = None
    st.session_state.causal_fig = None
    st.session_state.forecast_fig = None
    st.session_state.status = "Данные сброшены. Загрузите новый CSV-файл."
    st.session_state.config = config
    st.session_state.analysis_params = {}
    st.session_state.target_col = None


def _feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "timestamp"]


def _process_uploaded_file(uploaded_file, resample_freq: str | None):
    try:
        df, _ = load_csv(uploaded_file)
        processed = preprocess(df, resample_freq=resample_freq or None)
        st.session_state.raw_df = df
        st.session_state.processed_df = processed
        st.session_state.links = None
        st.session_state.forecast_result = None
        st.session_state.causal_fig = None
        st.session_state.forecast_fig = None
        st.session_state.status = (
            f"Данные загружены: {len(processed)} строк, "
            f"{len(_feature_columns(processed))} признак(ов)."
        )
    except (DataLoadError, PreprocessError) as exc:
        st.session_state.status = f"Ошибка: {exc}"
    except Exception:
        st.session_state.status = "Ошибка: не удалось обработать файл. Проверьте формат CSV."


def _render_data_tab():
    st.header("Данные")
    st.markdown("Загрузите CSV с колонкой времени и числовыми признаками.")

    cfg: AppConfig = st.session_state.config
    resample_input = st.text_input(
        "Частота ресемплинга (опционально, например `1s`, `500ms`)",
        value=cfg.resample_freq or "",
        help="Оставьте пустым, если ресемплинг не нужен.",
    )

    uploaded = st.file_uploader("Выберите CSV-файл", type=["csv"])

    col1, col2 = st.columns([1, 1])
    with col1:
        if uploaded is not None:
            if st.button("Загрузить данные", type="primary"):
                cfg.resample_freq = resample_input.strip() or None
                st.session_state.config = cfg
                _process_uploaded_file(uploaded, cfg.resample_freq)

    with col2:
        if st.button("Загрузить новые данные и переобучить"):
            _reset_pipeline()
            st.rerun()

    if st.session_state.status.startswith("Данные загружены"):
        st.success(st.session_state.status)
    elif st.session_state.status.startswith("Ошибка"):
        st.error(st.session_state.status)
    else:
        st.info(st.session_state.status)

    if st.session_state.processed_df is not None:
        st.subheader("Превью (первые 10 строк)")
        st.dataframe(preview(st.session_state.processed_df, 10), use_container_width=True)


def _render_causal_tab():
    st.header("Причинный анализ")
    cfg: AppConfig = st.session_state.config

    if st.session_state.processed_df is None:
        st.warning("Сначала загрузите данные на вкладке «Данные».")
        return

    col1, col2 = st.columns(2)
    with col1:
        max_lag = st.number_input(
            "Макс. лаг",
            min_value=1,
            max_value=20,
            value=int(cfg.max_lag),
        )
    with col2:
        p_threshold = st.number_input(
            "Порог p-value",
            min_value=0.001,
            max_value=1.0,
            value=float(cfg.p_value_threshold),
            step=0.01,
            format="%.3f",
        )

    if st.button("Запустить анализ", type="primary"):
        cfg.max_lag = int(max_lag)
        cfg.p_value_threshold = float(p_threshold)
        st.session_state.config = cfg

        with st.spinner("Выполняется тест Грейнджера…"):
            try:
                causal_cfg = CausalConfig(
                    max_lag=int(max_lag),
                    p_value_threshold=float(p_threshold),
                )
                links = run_granger_analysis(st.session_state.processed_df, causal_cfg)
                st.session_state.links = links
                st.session_state.analysis_params = {
                    "max_lag": max_lag,
                    "p_value_threshold": p_threshold,
                    "rows": len(st.session_state.processed_df),
                    "features": len(_feature_columns(st.session_state.processed_df)),
                }

                fig = render_causal_graph(links)
                st.session_state.causal_fig = fig
            except Exception as exc:
                st.error(f"Ошибка анализа: {exc}")

    links = st.session_state.links
    if links is not None:
        st.subheader("Таблица связей")
        if links.empty:
            st.info("Значимые связи при заданном пороге p-value не обнаружены.")
        else:
            st.dataframe(links, use_container_width=True)

        if st.session_state.causal_fig is not None:
            st.subheader("Граф связей")
            st.pyplot(st.session_state.causal_fig)

        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            if links is not None and not links.empty:
                st.download_button(
                    "Экспорт таблицы (CSV)",
                    data=links_to_csv_bytes(links),
                    file_name="causal_links.csv",
                    mime="text/csv",
                )
        with exp_col2:
            if st.session_state.causal_fig is not None:
                st.download_button(
                    "Экспорт графа (PNG)",
                    data=figure_to_png_bytes(st.session_state.causal_fig),
                    file_name="causal_graph.png",
                    mime="image/png",
                )


def _render_forecast_tab():
    st.header("Прогноз")
    cfg: AppConfig = st.session_state.config

    if st.session_state.processed_df is None:
        st.warning("Сначала загрузите данные на вкладке «Данные».")
        return

    features = _feature_columns(st.session_state.processed_df)
    default_target = st.session_state.target_col or features[0]
    target_index = features.index(default_target) if default_target in features else 0

    col1, col2 = st.columns(2)
    with col1:
        target = st.selectbox("Целевая переменная", features, index=target_index)
    with col2:
        horizon = st.slider("Горизонт прогноза (шагов)", min_value=1, max_value=20, value=int(cfg.forecast_horizon))

    if st.button("Построить прогноз", type="primary"):
        cfg.forecast_horizon = int(horizon)
        st.session_state.config = cfg
        st.session_state.target_col = target

        with st.spinner("Обучение модели и построение прогноза…"):
            try:
                forecast_cfg = ForecastConfig(
                    horizon=int(horizon),
                    n_lags=int(cfg.forecast_n_lags),
                    target_col=target,
                )
                result = train_and_forecast(st.session_state.processed_df, forecast_cfg)
                st.session_state.forecast_result = result
                fig = render_forecast_plot(result, target)
                st.session_state.forecast_fig = fig
            except ValueError as exc:
                st.error(f"Ошибка прогноза: {exc}")
            except Exception:
                st.error("Ошибка прогноза: не удалось построить модель для выбранной переменной.")

    result = st.session_state.forecast_result
    if result is not None:
        m1, m2 = st.columns(2)
        m1.metric("MAE", f"{result.mae:.4f}")
        m2.metric("R²", f"{result.r2:.4f}")

        if st.session_state.forecast_fig is not None:
            st.pyplot(st.session_state.forecast_fig)

        params = dict(st.session_state.analysis_params)
        params["forecast_horizon"] = horizon
        params["target"] = target

        report = build_report_text(
            params=params,
            links=st.session_state.links,
            forecast=result,
            target_col=target,
        )
        st.download_button(
            "Экспорт отчёта (TXT)",
            data=report_to_bytes(report),
            file_name="causalts_report.txt",
            mime="text/plain",
        )


def _render_config_sidebar():
    with st.sidebar:
        st.header("Настройки")
        cfg: AppConfig = st.session_state.config

        uploaded_cfg = st.file_uploader("Загрузить конфиг (JSON)", type=["json"], key="cfg_upload")
        if uploaded_cfg is not None and st.button("Применить конфиг"):
            try:
                data = json.load(uploaded_cfg)
                st.session_state.config = AppConfig.from_dict(data)
                st.success("Конфигурация загружена.")
            except Exception:
                st.error("Ошибка: неверный формат JSON-конфигурации.")

        if st.button("Сохранить текущие настройки"):
            try:
                save_config(cfg, "config/user_config.json")
                st.success("Сохранено в config/user_config.json")
            except Exception:
                st.error("Не удалось сохранить конфигурацию.")

        st.caption("CausalTS v0.1 — локальный запуск, данные не покидают ваш компьютер.")


def main():
    _init_session_state()
    _load_default_config()

    st.title("CausalTS")
    st.caption("Причинный анализ временных рядов и интерпретируемый прогноз")

    _render_config_sidebar()

    tab_data, tab_causal, tab_forecast = st.tabs(["Данные", "Причинный анализ", "Прогноз"])

    with tab_data:
        _render_data_tab()
    with tab_causal:
        _render_causal_tab()
    with tab_forecast:
        _render_forecast_tab()


if __name__ == "__main__":
    main()
