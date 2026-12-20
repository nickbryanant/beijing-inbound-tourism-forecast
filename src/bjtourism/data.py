"""Build a clean monthly series of inbound visitors to Beijing from the official reports.

Source: Beijing Municipal Bureau of Culture and Tourism (北京市文化和旅游局),
monthly tables "北京市接待入境(过夜)游(旅游者)情况", https://whlyj.beijing.gov.cn/zwgk/zxgs/tjxx/

``data/raw/reports.csv`` holds one row per published page: the 合计 (total) row copied
verbatim -- the month value, the year-to-date (YTD) value, and, where the page prints
them, the same figures for the previous year (上年同期).

Two facts about the source shape everything below:

1. **January and February are published as one figure ("1-2月") up to 2024.** From 2025
   they are separate. To keep one consistent series, the modelling series uses 11
   periods a year: Jan-Feb combined, then March ... December.

2. **The definition changed in the June 2024 release.** Up to May 2024 the tables are
   "入境过夜游" (inbound *overnight* visitors). From June 2024 they are "入境游"
   (inbound visitors) and the whole of 2024 was restated: the 2025 pages print the
   Jan-May 2024 figures on the new basis, and they are exactly ~1.1765x the old ones
   (the ratio is the same for every month; the June-December 2023 figures implied
   by the 2024 growth rates show the same ratio). The two bases are called
   ``v1`` (old) and ``v2`` (new) here. The harmonised series puts everything on the
   ``v2`` basis by multiplying ``v1`` values by that ratio (:func:`basis_ratio`).
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "reports.csv"
PROCESSED = ROOT / "data" / "processed"

#: Periods of the modelling series (11 per year).
PERIODS = ["1-2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"]
SEASON = len(PERIODS)

#: Known inconsistencies in the published tables (year, period, note).
#: The build fails if it finds any inconsistency that is not listed here.
KNOWN_ISSUES = {
    (2021, "10"): "The 2022 reports print 26900 as the Oct-2021 comparison figure; "
                  "the Oct-2021 report itself says 26688 (and its YTD agrees). The original report is used.",
    (2021, "11"): "The 2022 reports print 26900 as the Nov-2021 comparison figure; "
                  "the Nov-2021 report itself says 17771 (and its YTD agrees). The original report is used.",
    (2021, "12"): "The Dec-2021 report gives 26900 for the month but a full-year total of 244945, "
                  "which implies 36241 (244945 - 208704). 244945 equals Sep YTD + 3 x 26900, so "
                  "26900 looks copied from September. The month value is suspect; it lies in the "
                  "COVID window that the models exclude, so it does not affect any forecast.",
    (2024, "6"): "Definition change: from this release the YTD is restated on the new (v2) basis.",
}


def basis_of(year: int, period: str) -> str:
    """Basis of the figures printed on the page for ``(year, period)``."""
    if year >= 2025:
        return "v2"
    if year == 2024 and period not in ("1-2", "3", "4", "5"):
        return "v2"
    return "v1"


def _prev_period(year: int, period: str) -> tuple[int, str] | None:
    """Period printed in the page *before* this one within the same year (for YTD checks)."""
    if period in ("1", "1-2"):
        return None
    if period == "3":
        return (year, "2") if year >= 2025 else (year, "1-2")
    return year, str(int(period) - 1)


def period_days(year: int, period: str) -> int:
    if period == "1-2":
        return 31 + calendar.monthrange(year, 2)[1]
    return calendar.monthrange(year, int(period))[1]


def period_start(year: int, period: str) -> pd.Timestamp:
    month = 1 if period in ("1-2", "1") else int(period)
    return pd.Timestamp(year=year, month=month, day=1)


def load_raw(path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"period": str})
    df["basis"] = [basis_of(y, p) for y, p in zip(df.year, df.period)]
    return df


@dataclass
class Observation:
    year: int
    period: str
    basis: str
    value: float | None
    ytd: float | None
    url: str
    kind: str  # "own" (page for that period) or "prev" (上年同期 column of next year's page)


def observations(raw: pd.DataFrame) -> list[Observation]:
    """Every figure in the raw table, attributed to the period it describes."""
    obs = []
    for r in raw.itertuples(index=False):
        obs.append(Observation(r.year, r.period, r.basis, r.month_value, r.ytd_value, r.url, "own"))
        if not pd.isna(r.prev_month_value):
            obs.append(Observation(r.year - 1, r.period, r.basis, r.prev_month_value,
                                   r.prev_ytd_value, r.url, "prev"))
    return obs


def build_monthly(raw: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str]]:
    """One row per published period with v1 / v2 values and their sources.

    Returns the table and a list of human-readable problems (empty when every
    inconsistency found is one of :data:`KNOWN_ISSUES`).
    """
    raw = load_raw() if raw is None else raw
    problems: list[str] = []
    cells: dict[tuple[int, str, str], list[Observation]] = {}
    for o in observations(raw):
        cells.setdefault((o.year, o.period, o.basis), []).append(o)

    rows = {}
    for (year, period, basis), group in cells.items():
        own = [o for o in group if o.kind == "own"]
        chosen = own[0] if own else group[0]
        values = {o.value for o in group}
        if len(values) > 1 and (year, period) not in KNOWN_ISSUES:
            problems.append(f"{year}-{period} {basis}: sources disagree {sorted(values)}")
        row = rows.setdefault((year, period), {"year": year, "period": period})
        row[f"value_{basis}"] = chosen.value
        row[f"ytd_{basis}"] = chosen.ytd
        row[f"source_{basis}"] = chosen.url + ("" if chosen.kind == "own" else " (上年同期 column)")

    table = pd.DataFrame(rows.values())
    table["start"] = [period_start(y, p) for y, p in zip(table.year, table.period)]
    table["days"] = [period_days(y, p) for y, p in zip(table.year, table.period)]
    table["note"] = [KNOWN_ISSUES.get((y, p), "") for y, p in zip(table.year, table.period)]
    table = table.sort_values("start").reset_index(drop=True)
    cols = ["year", "period", "start", "days", "value_v1", "value_v2", "ytd_v1", "ytd_v2",
            "source_v1", "source_v2", "note"]
    table = table[cols]

    # YTD continuity: YTD(this) - YTD(previous period) must equal this month's value.
    lookup = {(r.year, r.period): r for r in table.itertuples(index=False)}
    for r in table.itertuples(index=False):
        prev = _prev_period(r.year, r.period)
        for basis in ("v1", "v2"):
            value, ytd = getattr(r, f"value_{basis}"), getattr(r, f"ytd_{basis}")
            if pd.isna(value) or pd.isna(ytd):
                continue
            if prev is None:
                ok = ytd == value
            else:
                p = lookup.get(prev)
                pytd = None if p is None else getattr(p, f"ytd_{basis}")
                if pytd is None or pd.isna(pytd):
                    continue
                ok = ytd - pytd == value
            if not ok and (r.year, r.period) not in KNOWN_ISSUES:
                problems.append(f"{r.year}-{r.period} {basis}: YTD does not add up")
    return table, problems


def merge_jan_feb(table: pd.DataFrame) -> pd.DataFrame:
    """Add separately published January and February figures into one "1-2" row."""
    t = table.copy()
    jf = t.period.isin(["1", "2"])
    for year, g in t[jf].groupby("year"):
        if len(g) != 2:
            continue  # only one of the two months known: leave it out
        sums = {b: (g[f"value_{b}"].sum() if g[f"value_{b}"].notna().all() else np.nan)
                for b in ("v1", "v2")}
        hit = (t.year == year) & (t.period == "1-2")
        if hit.any():
            for b, v in sums.items():
                if not pd.isna(v):
                    t.loc[hit, f"value_{b}"] = v
        else:
            t = pd.concat([t, pd.DataFrame([{
                "year": year, "period": "1-2", "start": pd.Timestamp(year=year, month=1, day=1),
                "days": int(g.days.sum()), "value_v1": sums["v1"], "value_v2": sums["v2"],
                "note": "January + February (published separately)"}])], ignore_index=True)
    return t[~t.period.isin(["1", "2"])].sort_values("start").reset_index(drop=True)


def basis_ratio(table: pd.DataFrame) -> float:
    """v2 / v1 ratio over the periods published on both bases (Jan-May 2024)."""
    both = merge_jan_feb(table).dropna(subset=["value_v1", "value_v2"])
    return float(both.value_v2.sum() / both.value_v1.sum())


def model_series(table: pd.DataFrame | None = None) -> pd.DataFrame:
    """The 11-period-a-year series used for modelling.

    Columns: ``visitors`` (harmonised to the v2 basis), ``published`` (as printed,
    either basis), ``basis``, ``days`` and ``per_day`` (= visitors / days).
    Index: period start date (Jan-Feb periods start on 1 January).
    """
    if table is None:
        table, problems = build_monthly()
        if problems:
            raise ValueError("data checks failed:\n" + "\n".join(problems))
    k = basis_ratio(table)
    t = merge_jan_feb(table)
    out = pd.DataFrame(index=pd.DatetimeIndex(t.start, name="start"))
    out["year"] = t.year.values
    out["period"] = t.period.values
    out["days"] = t.days.values
    v1, v2 = t.value_v1.values, t.value_v2.values
    out["basis"] = np.where(~pd.isna(v2), "v2", "v1")
    out["published"] = np.where(~pd.isna(v2), v2, v1)
    out["visitors"] = np.where(~pd.isna(v2), v2, v1 * k)
    out["per_day"] = out.visitors / out.days
    return out


def as_first_published(table: pd.DataFrame) -> pd.Series:
    """11-period series with each value as its own report printed it (v1 up to May 2024,
    v2 after) -- i.e. what a spreadsheet built from the monthly pages would contain."""
    t = table[~table.period.isin(["1", "2"])]
    first = t.value_v1.where(t.value_v1.notna() & (t.year <= 2024), t.value_v2)
    return pd.Series(first.values, index=pd.DatetimeIndex(t.start), name="visitors")


def write_processed() -> None:
    table, problems = build_monthly()
    if problems:
        raise SystemExit("data checks failed:\n" + "\n".join(problems))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    t = table.copy()
    t["start"] = t.start.dt.strftime("%Y-%m-%d")
    t.to_csv(PROCESSED / "inbound_monthly_published.csv", index=False)
    s = model_series(table)
    s.index = s.index.strftime("%Y-%m-%d")
    s.round({"visitors": 0, "per_day": 2}).to_csv(PROCESSED / "inbound_11_periods.csv")
    print(f"basis ratio v2/v1 = {basis_ratio(table):.5f}; {len(s)} periods "
          f"{s.index[0]} .. {s.index[-1]}")


if __name__ == "__main__":
    write_processed()
