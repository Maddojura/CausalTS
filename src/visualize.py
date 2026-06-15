"""Визуализация графа связей и прогнозов."""

from __future__ import annotations

import io
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from src.forecast import ForecastResult

DARK_BG = "#0e1117"
DARK_FG = "#fafafa"
ACCENT = "#4da6ff"
GRID = "#333333"


def _apply_dark_style():
    """Настраивает matplotlib для тёмной темы."""
    plt.rcParams.update(
        {
            "figure.facecolor": DARK_BG,
            "axes.facecolor": DARK_BG,
            "axes.edgecolor": GRID,
            "axes.labelcolor": DARK_FG,
            "xtick.color": DARK_FG,
            "ytick.color": DARK_FG,
            "text.color": DARK_FG,
            "grid.color": GRID,
            "legend.facecolor": DARK_BG,
            "legend.edgecolor": GRID,
        }
    )


def build_causal_graph(links: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    if links is None or links.empty:
        return graph

    for _, row in links.iterrows():
        graph.add_edge(
            row["source"],
            row["target"],
            weight=abs(row.get("coefficient", 1.0)),
            p_value=row["p_value"],
        )
    return graph


def render_causal_graph(
    links: pd.DataFrame,
    figsize: tuple = (10, 7),
) -> plt.Figure:
    _apply_dark_style()
    graph = build_causal_graph(links)

    fig, ax = plt.subplots(figsize=figsize)
    if graph.number_of_edges() == 0:
        ax.text(
            0.5,
            0.5,
            "Значимые связи не обнаружены",
            ha="center",
            va="center",
            fontsize=14,
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    pos = nx.spring_layout(graph, seed=42, k=1.5)
    weights = [graph[u][v].get("weight", 1.0) * 2 for u, v in graph.edges()]
    labels = {node: _short_label(node) for node in graph.nodes()}

    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=ACCENT,
        node_size=1200,
        alpha=0.9,
        ax=ax,
    )
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8, font_color=DARK_FG, ax=ax)
    nx.draw_networkx_edges(
        graph,
        pos,
        edge_color="#888888",
        width=weights,
        arrows=True,
        arrowsize=18,
        connectionstyle="arc3,rad=0.1",
        ax=ax,
    )

    edge_labels = {
        (u, v): f"p={graph[u][v]['p_value']:.3f}"
        for u, v in graph.edges()
    }
    nx.draw_networkx_edge_labels(
        graph,
        pos,
        edge_labels=edge_labels,
        font_size=7,
        font_color="#cccccc",
        ax=ax,
    )

    ax.set_title("Граф причинных связей (тест Грейнджера)", fontsize=13, pad=12)
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def render_forecast_plot(
    result: ForecastResult,
    target_name: str,
    figsize: tuple = (10, 5),
) -> plt.Figure:
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        result.history_index,
        result.history_values,
        color=ACCENT,
        linewidth=1.5,
        label="Факт (тестовая выборка)",
    )
    ax.plot(
        result.forecast_index,
        result.forecast_values,
        color="#ff7f50",
        linewidth=1.5,
        linestyle="--",
        marker="o",
        markersize=4,
        label="Прогноз",
    )

    if result.history_index and result.forecast_index:
        ax.axvline(
            x=result.history_index[-1],
            color="#666666",
            linestyle=":",
            linewidth=1,
            label="Граница прогноза",
        )

    ax.set_title(f"Прогноз: {target_name}", fontsize=13)
    ax.set_xlabel("Время")
    ax.set_ylabel(target_name)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def figure_to_png_bytes(fig: plt.Figure, dpi: int = 150) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buffer.seek(0)
    return buffer.getvalue()


def _short_label(name: str, max_len: int = 18) -> str:
    text = str(name)
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."
