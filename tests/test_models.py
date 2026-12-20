import numpy as np
import pandas as pd
import pytest

from bjtourism import data, models as M


@pytest.fixture(scope="module")
def series():
    return data.model_series()


def test_next_periods_wraps_the_year():
    assert M.next_periods(2026, "10", 4) == [(2026, "11"), (2026, "12"), (2027, "1-2"), (2027, "3")]


def test_covid_window_matches_its_definition(series):
    mask = M.covid_mask(series)
    share = M.share_of_2019(series)
    assert share[mask].max() < 0.6
    assert share[(~mask) & (series.year > 2019)].min() > 0.6
    assert series.index[mask][0] == pd.Timestamp("2020-01-01")
    assert series.index[mask][-1] == pd.Timestamp("2023-12-01")


def test_masked_values_are_missing_not_dropped(series):
    y = M.log_target(series, M.covid_mask(series))
    assert len(y) == len(series)
    assert y.isna().sum() == 44


def test_sarima_forecast_is_sane(series):
    mask = M.covid_mask(series)
    n = int((series.index < "2025-01-01").sum())
    fcs = M.run_models(series, n, 11, (1, 1, 0), (0, 1, 0), mask)
    actual = series.visitors.iloc[n:n + 11].to_numpy()
    for fc in fcs.values():
        assert (fc.lo95 < fc.lo80).all() and (fc.lo80 < fc.mean).all()
        assert (fc.mean < fc.hi80).all() and (fc.hi80 < fc.hi95).all()
        assert (fc.lo95 > 0).all()
    # regression guard for the headline result: 2025 forecast from end-2024
    assert M.metrics(actual, fcs["SARIMA"].mean)["MAPE %"] < 10
    assert M.metrics(actual, fcs["Seasonal naive"].mean)["MAPE %"] > 20


def test_metrics():
    m = M.metrics([100, 200], [110, 180], scale=10)
    assert m["MAPE %"] == pytest.approx(10)
    assert m["MAE"] == pytest.approx(15)
    assert m["MASE"] == pytest.approx(1.5)
    assert m["bias %"] == pytest.approx(-10 / 300 * 100)
