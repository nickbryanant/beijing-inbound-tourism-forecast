"""Matplotlib figures with one consistent, colour-blind-checked style."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import PERIODS, period_days

# Default validated categorical slots (light mode) + neutral inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
PERIOD_LABELS = ["Jan–Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": GREY, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def _thousands(ax, axis="y"):
    fmt = plt.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def history(series: pd.DataFrame, mask: pd.Series, basis_change="2024-06-01"):
    """Visitors per day, whole history, COVID window shaded, definition change marked."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(series.index, series.per_day, color=BLUE, marker="o", ms=3)
    m = series.index[mask]
    ax.axvspan(m.min(), m.max() + pd.offsets.MonthEnd(1), color=GREY, alpha=0.15, lw=0)
    ax.text(m.min() + (m.max() - m.min()) / 2, series.per_day.max() * 0.93,
            "COVID window\n(treated as missing)", ha="center", va="top", color=INK2, fontsize=9)
    ax.axvline(pd.Timestamp(basis_change), color=INK2, lw=1, ls=":")
    ax.text(pd.Timestamp(basis_change), series.per_day.max(), "definition change (Jun 2024) ",
            color=INK2, fontsize=8.5, va="top", ha="right")
    ax.set_title("Inbound visitors to Beijing, per day")
    ax.set_ylabel("visitors per day (v2 basis)")
    _thousands(ax)
    return fig


def seasonal_profile(series: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(PERIODS))
    for year in range(2015, 2020):
        g = series[series.year == year].set_index("period").reindex(PERIODS)
        ax.plot(x, g.per_day, color=GREY, lw=1.2, alpha=0.8)
    ax.plot([], [], color=GREY, lw=1.2, label="2015–2019")
    for year, color in ((2025, BLUE), (2026, ORANGE)):
        g = series[series.year == year].set_index("period").reindex(PERIODS)
        ax.plot(x, g.per_day, color=color, marker="o", ms=4, label=str(year))
    ax.set_xticks(x, PERIOD_LABELS)
    ax.set_title("Similar seasonal shape, much higher level")
    ax.set_ylabel("visitors per day (v2 basis)")
    ax.yaxis.set_major_locator(plt.MultipleLocator(5000))
    _thousands(ax)
    ax.legend(loc="upper left", ncols=3)
    return fig


def forecast_vs_actual(actual: pd.Series, forecasts: dict, title: str, band: str | None = None):
    """``actual``: values for the periods in PERIOD order; ``forecasts``: name -> (values, style, Forecast|None)."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(actual))
    for name, (values, color, ls, fc) in forecasts.items():
        if fc is not None and name == band:
            ax.fill_between(x, fc.lo95[:len(x)], fc.hi95[:len(x)], color=color, alpha=0.12, lw=0,
                            label=f"{name} 95% interval")
        ax.plot(x, np.asarray(values)[:len(x)], color=color, ls=ls, marker="o", ms=4, label=name)
    ax.plot(x, actual.values, color=INK, marker="o", ms=5, label="Actual (official)")
    ax.set_xticks(x, [PERIOD_LABELS[PERIODS.index(p)] for p in actual.index])
    ax.set_title(title)
    ax.set_ylabel("visitors per period")
    _thousands(ax)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncols=2, fontsize=9)
    return fig


def horizon_errors(bt: pd.DataFrame, colors=None):
    colors = colors or {"SARIMA": ORANGE, "Structural": AQUA, "Seasonal naive": BLUE}
    fig, ax = plt.subplots(figsize=(8, 4))
    ape = bt.assign(ape=lambda d: (d.forecast - d.actual).abs() / d.actual * 100)
    for name, g in ape.groupby("model", sort=False):
        by_h = g.groupby("horizon").ape.mean()
        ax.plot(by_h.index, by_h.values, color=colors[name], marker="o", ms=4)
        ax.annotate(name, (by_h.index[-1], by_h.values[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.set_xlabel("forecast horizon (periods ahead)")
    ax.set_ylabel("mean absolute % error")
    ax.set_title("Rolling-origin backtest, 2025 – Oct 2026")
    ax.set_xlim(0.5, ape.horizon.max() + 2.5)
    ax.set_xticks(range(1, int(ape.horizon.max()) + 1))
    ax.set_ylim(bottom=0)
    return fig


def final_forecast(series: pd.DataFrame, fc_frame: pd.DataFrame, since="2023-01-01"):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    hist = series[series.index >= since]
    start = pd.to_datetime([f"{y}-{1 if p == '1-2' else int(p):02d}-01" for y, p in zip(fc_frame.year, fc_frame.period)])
    # plot per day so Jan-Feb is comparable with the other periods
    d = np.array([period_days(y, p) for y, p in zip(fc_frame.year, fc_frame.period)])
    ax.fill_between(start, fc_frame.lo95 / d, fc_frame.hi95 / d, color=ORANGE, alpha=0.12, lw=0, label="95% interval")
    ax.fill_between(start, fc_frame.lo80 / d, fc_frame.hi80 / d, color=ORANGE, alpha=0.22, lw=0, label="80% interval")
    ax.plot(hist.index, hist.per_day, color=BLUE, marker="o", ms=3, label="Actual (official)")
    ax.plot(start, fc_frame.forecast / d, color=ORANGE, marker="o", ms=3, label="Forecast")
    ax.set_title("Forecast to December 2027")
    ax.set_ylabel("visitors per day (v2 basis)")
    _thousands(ax)
    ax.legend(loc="upper left", ncols=2)
    return fig
