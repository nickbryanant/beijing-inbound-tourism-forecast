"""Forecasting models, baselines and evaluation for the 11-period series.

Modelling choices (see the notebook for the reasoning):

* **Target:** log of visitors per day. The log turns multiplicative seasonality and
  growth into additive terms and keeps forecasts positive; dividing by the number of
  days makes the 59/60-day Jan-Feb period and leap years comparable with the rest.
* **Seasonal period 11**, because Jan-Feb is a single observation each year.
* **COVID window treated as missing**, not deleted. 2020 Jan-Feb to 2023 Dec (every
  period below 60% of its 2019 level) is set to NaN. The
  state-space Kalman filter skips them, so the calendar -- and the seasonal phase --
  stays intact, unlike cutting the rows out and gluing 2019 to 2024.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents

from .data import SEASON, PERIODS, period_days

Z80, Z95 = 1.2815515655446004, 1.959963984540054


# --------------------------------------------------------------------------- data prep
COVID_START, COVID_END = "2020-01-01", "2023-12-31"


def covid_mask(series: pd.DataFrame, start: str = COVID_START, end: str = COVID_END) -> pd.Series:
    """True for the COVID window: 2020 Jan-Feb (outbreak) to 2023 Dec (the first full
    year after reopening). Every masked period is below 60% of the same period in 2019
    and every later one is above it (checked in the tests)."""
    return pd.Series((series.index >= start) & (series.index <= end), index=series.index)


def share_of_2019(series: pd.DataFrame) -> pd.Series:
    """Visitors as a fraction of the same period in 2019."""
    ref = series[series.year == 2019].set_index("period").visitors
    return series.visitors / series.period.map(ref)


def log_target(series: pd.DataFrame, mask: pd.Series | None = None) -> pd.Series:
    """log(visitors per day), with masked periods set to NaN, on a plain integer index.

    statsmodels needs a regular frequency for date indexes; an 11-period year has none,
    so models work on positions and dates are attached afterwards.
    """
    y = np.log(series.per_day.astype(float))
    if mask is not None:
        y = y.where(~mask)
    return pd.Series(y.values, name="log_per_day")


def next_periods(last_year: int, last_period: str, h: int) -> list[tuple[int, str]]:
    """The ``h`` periods following ``(last_year, last_period)`` in the 11-period calendar."""
    out, year, i = [], last_year, PERIODS.index(last_period)
    for _ in range(h):
        i += 1
        if i == SEASON:
            i, year = 0, year + 1
        out.append((year, PERIODS[i]))
    return out


# --------------------------------------------------------------------------- models
@dataclass
class Forecast:
    """Forecast in visitors per period. ``mean`` is the median (exp of the log mean)."""
    periods: list[tuple[int, str]]
    mean: np.ndarray
    lo80: np.ndarray
    hi80: np.ndarray
    lo95: np.ndarray
    hi95: np.ndarray

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "year": [p[0] for p in self.periods], "period": [p[1] for p in self.periods],
            "forecast": self.mean, "lo80": self.lo80, "hi80": self.hi80,
            "lo95": self.lo95, "hi95": self.hi95})


def _to_visitors(periods, mu, sd) -> Forecast:
    days = np.array([period_days(y, p) for y, p in periods], dtype=float)
    f = lambda z: np.exp(mu + z * sd) * days  # noqa: E731
    return Forecast(periods, f(0), f(-Z80), f(Z80), f(-Z95), f(Z95))


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def fit_sarima(y: pd.Series, order, seasonal_order):
    model = SARIMAX(y, order=order, seasonal_order=tuple(seasonal_order) + (SEASON,))
    return _quiet(model.fit, disp=False, maxiter=200)


def select_sarima(y: pd.Series, p=range(3), q=range(2), P=range(2), Q=range(2), d=1, D=1):
    """Grid search over (p,d,q)(P,D,Q)11 by AIC on the training data only.

    Returns the table of candidates sorted by AIC; differencing orders are fixed
    (chosen from unit-root tests) because AIC is not comparable across them.
    """
    rows = []
    for pp, qq, PP, QQ in itertools.product(p, q, P, Q):
        try:
            res = fit_sarima(y, (pp, d, qq), (PP, D, QQ))
            ok = res.mle_retvals.get("converged", True) if res.mle_retvals else True
            rows.append({"order": (pp, d, qq), "seasonal_order": (PP, D, QQ),
                         "aic": res.aic, "bic": res.bic, "converged": ok})
        except Exception:  # pragma: no cover - a failed fit is just skipped
            continue
    return pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)


def forecast_sarima(y, h, periods, order, seasonal_order) -> Forecast:
    res = fit_sarima(y, order, seasonal_order)
    fc = res.get_forecast(h)
    return _to_visitors(periods, np.asarray(fc.predicted_mean), np.sqrt(np.asarray(fc.var_pred_mean)))


def forecast_structural(y, h, periods) -> Forecast:
    """Local linear trend + 11-period seasonal (basic structural model)."""
    model = UnobservedComponents(y, level="local linear trend", seasonal=SEASON)
    res = _quiet(model.fit, disp=False, maxiter=500)
    fc = res.get_forecast(h)
    return _to_visitors(periods, np.asarray(fc.predicted_mean), np.sqrt(np.asarray(fc.var_pred_mean)))


def forecast_seasonal_naive(y, h, periods) -> Forecast:
    """Same period last year (per day), with intervals from past seasonal changes."""
    v = y.to_numpy()
    base = np.array([v[len(v) - SEASON + (i % SEASON)] for i in range(h)])
    diffs = (y - y.shift(SEASON)).dropna()
    sd = diffs.std() * np.sqrt(1 + np.arange(h) // SEASON)
    return _to_visitors(periods, base, sd)


def forecast_original_method(published: pd.Series, h: int, periods) -> Forecast:
    """The competition notebook's model, rebuilt faithfully for comparison.

    Raw counts (no log), COVID rows cut out and 2019-12 glued to 2024 Jan-Feb,
    SARIMAX(1,1,0)(1,1,1,12) with stationarity/invertibility not enforced.
    ``published`` must be the 11-period series *as first published* (index = dates).
    The original treated each forecast step as a calendar month; here each step is
    mapped to the next period of the 11-period calendar instead.
    """
    train = pd.concat([published.loc[:"2019-12-31"], published.loc["2024-01-01":]])
    model = SARIMAX(train.reset_index(drop=True), order=(1, 1, 0), seasonal_order=(1, 1, 1, 12),
                    enforce_stationarity=False, enforce_invertibility=False)
    res = _quiet(model.fit, disp=False)
    fc = res.get_forecast(h)
    mean = np.asarray(fc.predicted_mean)
    ci80, ci95 = np.asarray(fc.conf_int(alpha=0.2)), np.asarray(fc.conf_int(alpha=0.05))
    return Forecast(periods, mean, ci80[:, 0], ci80[:, 1], ci95[:, 0], ci95[:, 1])


# --------------------------------------------------------------------------- evaluation
def metrics(actual, forecast, scale: float | None = None) -> dict:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    e = f - a
    out = {"MAPE %": np.mean(np.abs(e) / a) * 100, "MAE": np.mean(np.abs(e)),
           "RMSE": np.sqrt(np.mean(e ** 2)), "bias %": np.sum(e) / np.sum(a) * 100}
    if scale:
        out["MASE"] = out["MAE"] / scale
    return out


def mase_scale(series: pd.DataFrame, mask: pd.Series) -> float:
    """In-sample MAE of the seasonal naive forecast, using only unmasked pairs."""
    v = series.visitors.where(~mask)
    return float((v - v.shift(SEASON)).abs().mean())


MODELS = ("SARIMA", "Structural", "Seasonal naive")


def run_models(series: pd.DataFrame, n_train: int, h: int, order, seasonal_order,
               mask: pd.Series, models=MODELS) -> dict[str, Forecast]:
    """Fit every model on the first ``n_train`` periods and forecast ``h`` ahead."""
    train = series.iloc[:n_train]
    y = log_target(train, mask.iloc[:n_train])
    periods = next_periods(int(train.year.iloc[-1]), train.period.iloc[-1], h)
    fcs = {}
    if "SARIMA" in models:
        fcs["SARIMA"] = forecast_sarima(y, h, periods, order, seasonal_order)
    if "Structural" in models:
        fcs["Structural"] = forecast_structural(y, h, periods)
    if "Seasonal naive" in models:
        fcs["Seasonal naive"] = forecast_seasonal_naive(y, h, periods)
    return fcs


def backtest(series: pd.DataFrame, first_origin: int, h: int, order, seasonal_order,
             mask: pd.Series, models=MODELS) -> pd.DataFrame:
    """Rolling-origin evaluation: refit at every origin from ``first_origin`` (number of
    training periods) to the end, forecast up to ``h`` periods, keep the ones with actuals."""
    rows = []
    for n in range(first_origin, len(series)):
        hh = min(h, len(series) - n)
        fcs = run_models(series, n, hh, order, seasonal_order, mask, models)
        actual = series.visitors.iloc[n:n + hh].to_numpy()
        for name, fc in fcs.items():
            for k in range(hh):
                rows.append({"model": name, "origin": series.index[n - 1], "target": series.index[n + k],
                             "horizon": k + 1, "actual": actual[k], "forecast": fc.mean[k],
                             "lo80": fc.lo80[k], "hi80": fc.hi80[k], "lo95": fc.lo95[k], "hi95": fc.hi95[k]})
    return pd.DataFrame(rows)


def summarise_backtest(bt: pd.DataFrame, scale: float) -> pd.DataFrame:
    out = []
    for name, g in bt.groupby("model", sort=False):
        m = metrics(g.actual, g.forecast, scale)
        m["80% PI coverage %"] = np.mean((g.actual >= g.lo80) & (g.actual <= g.hi80)) * 100
        m["95% PI coverage %"] = np.mean((g.actual >= g.lo95) & (g.actual <= g.hi95)) * 100
        m["forecasts"] = len(g)
        out.append(pd.Series(m, name=name))
    return pd.DataFrame(out)
