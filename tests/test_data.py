import numpy as np
import pandas as pd
import pytest

from bjtourism import data


@pytest.fixture(scope="module")
def table():
    t, problems = data.build_monthly()
    assert problems == [], problems
    return t


def test_raw_rows_are_official_pages():
    raw = data.load_raw()
    assert raw.url.str.startswith("https://whlyj.beijing.gov.cn/zwgk/zxgs/tjxx/").all()
    assert not raw.duplicated(["year", "period"]).any()
    assert (raw.month_value > 0).all()
    # published growth rates agree with the printed values (rounded to 0.1%)
    has_prev = raw.dropna(subset=["prev_month_value"])
    pct = (has_prev.month_value / has_prev.prev_month_value - 1) * 100
    assert np.allclose(pct, has_prev.month_yoy_pct, atol=0.051)


def test_every_inconsistency_is_documented(monkeypatch):
    monkeypatch.setattr(data, "KNOWN_ISSUES", {})
    _, problems = data.build_monthly()
    found = {p.split()[0] for p in problems}
    assert found == {"2021-10", "2021-11", "2021-12"}


def test_full_years_and_totals(table):
    s = data.model_series(table)
    counts = s.groupby("year").size()
    assert (counts.loc[2015:2025] == 11).all()
    assert counts.loc[2026] == 9  # Jan-Feb .. Oct published so far
    raw = data.load_raw()
    dec = raw[raw.period == "12"].set_index("year").ytd_value
    totals = s.groupby("year").published.sum()
    for year, ytd in dec.items():
        if year == 2021:  # documented: Dec-2021 month value does not match the year total
            continue
        assert totals[year] == ytd, year


def test_basis_ratio_is_a_constant_rescale(table):
    both = data.merge_jan_feb(table).dropna(subset=["value_v1", "value_v2"])
    ratios = both.value_v2 / both.value_v1
    assert len(both) == 4
    assert ratios.max() - ratios.min() < 5e-5
    assert data.basis_ratio(table) == pytest.approx(20 / 17, abs=1e-4)


def test_model_series_shape(table):
    s = data.model_series(table)
    assert s.index.is_monotonic_increasing and s.index.is_unique
    assert set(s.period) == set(data.PERIODS)
    assert (s.days[s.period == "1-2"].isin([59, 60])).all()
    assert (s.basis[s.index >= "2024-01-01"] == "v2").all()
    assert (s.visitors >= s.published - 0.5).all()


def test_as_first_published_matches_original_spreadsheet(table):
    first = data.as_first_published(table)
    # what the 2024 monthly pages printed at the time: old basis Jan-May, new basis from June
    assert first["2024-05-01"] == 297068 and first["2024-06-01"] == 379335
    assert first["2015-03-01"] == 377303
