# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Forecasting inbound visitors to Beijing with SARIMA
#
# This notebook rebuilds the competition project *Destination Tourist Arrivals Prediction
# Model* (team 携手共进步, Best Presentation). The original notebook is kept in
# [`original/`](../original); this version fixes its data and its evaluation:
#
# 1. **Data** – rebuilt from the official monthly reports, every figure checked.
# 2. **What the original got wrong** – and how its 2025 forecast turned out.
# 3. **Model** – SARIMA on log visitors per day, 11 periods a year, COVID treated as missing.
# 4. **Honest evaluation** – out-of-sample 2025, an untouched 2026 test, and a rolling backtest.
# 5. **Forecast** – November 2026 to December 2027 with prediction intervals.

# %%
import sys, warnings
from pathlib import Path

ROOT = Path.cwd().resolve()
ROOT = ROOT.parent if ROOT.name == "notebooks" else ROOT
sys.path.insert(0, str(ROOT / "src"))
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from bjtourism import data, models as M, plots as P

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
P.style()

# %% [markdown]
# ## 1. Data
#
# **Source:** Beijing Municipal Bureau of Culture and Tourism (北京市文化和旅游局), monthly
# tables of inbound visitors (入境旅游者情况), <https://whlyj.beijing.gov.cn/zwgk/zxgs/tjxx/>.
# [`data/raw/reports.csv`](../data/raw/reports.csv) has one row per published page: the
# **合计 (total)** row copied as printed, with its URL. Months that a page does not cover
# itself come from the *上年同期* (same period last year) column of the next year's page.
#
# Checks run on every build:
#
# * the month value equals the change in the year-to-date total (`YTD(m) − YTD(m−1)`);
# * a month reported in two places (its own page and next year's 上年同期 column) has the
#   same value in both;
#
# and the tests also check that the yearly sums equal the published full-year totals.
#
# Three published inconsistencies were found, all in 2021 (inside the COVID window, so no
# model uses them). They are listed in `data.KNOWN_ISSUES` and the build fails on any new one.

# %%
table, problems = data.build_monthly()
print("unexpected problems:", problems or "none")
for (y, p), note in data.KNOWN_ISSUES.items():
    print(f"- {y}-{p}: {note}")

# %% [markdown]
# Two things about the source decide how the series has to be built.
#
# **January and February are one figure (1-2月) until 2024.** From 2025 they are published
# separately. A monthly model would have to invent a split, so the series here has
# **11 periods a year** (Jan–Feb, Mar, …, Dec) and the seasonal period is **11, not 12**.
#
# **The definition changed in the June 2024 release.** Up to May 2024 the tables count
# *入境过夜游* (overnight inbound visitors). From June 2024 they count *入境游* (inbound visitors),
# and the 2025 pages restate January–May 2024 on the new basis. The restated figures are the
# old ones times the same ratio in every month, and the June–December 2023 figures implied
# by the 2024 growth rates give the same ratio:

# %%
both = data.merge_jan_feb(table).dropna(subset=["value_v1", "value_v2"])
ratio = data.basis_ratio(table)
print(both.assign(ratio=both.value_v2 / both.value_v1)[["year", "period", "value_v1", "value_v2", "ratio"]]
      .to_string(index=False, formatters={"value_v1": "{:,.0f}".format, "value_v2": "{:,.0f}".format,
                                          "ratio": "{:.5f}".format}))
print(f"\noverall v2/v1 ratio = {ratio:.5f}")

raw = data.load_raw()
late24 = raw[(raw.year == 2024) & raw.prev_month_value.isna()]
v1_2023 = table[table.year == 2023].set_index("period").value_v1
implied = late24.month_value / (1 + late24.month_yoy_pct / 100) / late24.period.map(v1_2023)
print("ratio implied for Jun–Dec 2023 (growth rates are rounded to 0.1%):", implied.round(4).tolist())

# %% [markdown]
# A constant ratio means a pure change of scale, so every old-basis (`v1`) value is multiplied
# by it to put the whole series on the current (`v2`) basis. The original project mixed the
# two bases without noticing: its January–May 2024 figures are on a basis 15% lower than its
# June–December ones, a step that has nothing to do with tourism.
#
# The model target is **visitors per day**: Jan–Feb has 59–60 days, the other periods 30–31.

# %%
s = data.model_series(table)
mask = M.covid_mask(s)
print(f"{len(s)} periods, {s.index[0]:%Y-%m} to {s.index[-1]:%Y-%m}; "
      f"COVID window: {s.index[mask][0]:%Y-%m} to {s.index[mask][-1]:%Y-%m} ({mask.sum()} periods)")
share = M.share_of_2019(s)
print(f"highest share of 2019 inside the window: {share[mask].max():.0%}; "
      f"lowest after it: {share[(~mask) & (s.year > 2019)].min():.0%}")
fig = P.history(s, mask); fig.savefig(FIG / "history.png"); plt.show()

# %%
fig = P.seasonal_profile(s); fig.savefig(FIG / "seasonality.png"); plt.show()

# %% [markdown]
# Before COVID the level was flat (about 4 million a year on the old basis). Since 2024 it has
# grown fast – 2025 was 39% above 2024 and January–October 2026 is 32% above the same months
# of 2025 – while the seasonal shape is broadly the same: a quiet Jan–Feb, peaks in April and
# October, a dip in summer.

# %% [markdown]
# ## 2. What the original notebook got wrong
#
# | # | Problem | Effect | Fix here |
# |---|---|---|---|
# | 1 | Seasonal period 12 on data with 11 points a year (Jan–Feb is one row) | "same period last year" is one period more than a year back | period 11 |
# | 2 | COVID rows deleted and 2019-12 glued to 2024 | seasonal phase shifts at the join | COVID window kept as missing values; the Kalman filter skips them |
# | 3 | Grid search scored each model's forecast against the **last 12 training points** | model choice rewards nothing real | order chosen by AIC on training data |
# | 4 | "Test" compared a forecast of 2025 with 2024 data that was in the training set | MAE/RMSE are not out-of-sample errors | evaluated on 2025 and 2026 actuals the model never saw |
# | 5 | Old and new statistical bases mixed in 2024 | a false 18% jump in June 2024 | everything on one basis |
# | 6 | Raw counts, no log; `enforce_stationarity=False` | symmetric, very wide intervals; growth treated as additive | log visitors per day |
# | 7 | `import itertools` missing; `fillna(..., inplace=True)` on a column is a no-op; dates without frequency | the notebook only ran because of earlier state; current statsmodels refuses to forecast | clean, tested package |
# | 8 | Slides cite a Kaggle 1995–2021 "training set" never used in the code; slide metrics differ from the notebook | the presentation did not describe the model | one documented data source |
#
# The original model is easy to rebuild from the official numbers (as first published),
# and it reproduces the notebook's printed MAE (50,541) to within 1%:

# %%
first = data.as_first_published(table)
orig_input = first["2015-03-01":"2024-12-31"]
train = pd.concat([orig_input[:"2019-12-31"], orig_input["2024-01-01":]])
from statsmodels.tsa.statespace.sarimax import SARIMAX
res = SARIMAX(train.reset_index(drop=True), order=(1, 1, 0), seasonal_order=(1, 1, 1, 12),
              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
orig_fc = np.asarray(res.get_forecast(12).predicted_mean)
mae = np.mean(np.abs(orig_input.iloc[-12:].values - orig_fc))
print(f"original 'test' MAE = {mae:,.0f} ({mae / orig_input.mean():.1%} of the mean)  "
      "<- compared with data the model was trained on")

# %% [markdown]
# Now the question the slides actually raised: **how good was the 2025 forecast?** The
# official 2025 numbers are out. The original labelled its 12 steps January–December 2025;
# compared that way:

# %%
monthly_2025 = table[(table.year == 2025)].set_index("period").value_v2.reindex([str(m) for m in range(1, 13)])
as_presented = pd.DataFrame({"forecast": orig_fc, "actual": monthly_2025.values},
                            index=pd.period_range("2025-01", periods=12, freq="M"))
as_presented["error %"] = (as_presented.forecast / as_presented.actual - 1) * 100
print(as_presented.round(1).to_string())
print(f"\nMAPE {as_presented['error %'].abs().mean():.1f}%;  full year: forecast "
      f"{orig_fc.sum():,.0f} vs actual {monthly_2025.sum():,.0f} ({orig_fc.sum() / monthly_2025.sum() - 1:+.1%})")

# %% [markdown]
# Part of the shortfall is the definition change (the 2025 figures are on the new basis), but
# even rescaled to the old basis 2025 was 4.66 million, still above the forecast; and the
# month-by-month pattern is off because of problems 1 and 2.

# %% [markdown]
# ## 3. Model
#
# ### Stationarity
#
# Tests use the clean pre-COVID span (2015–2019, 55 periods) of `log(visitors per day)`.
# ADF's null is a unit root; KPSS's null is stationarity – they are read together.

# %%
y_all = M.log_target(s)
y_pre = y_all[: (s.year <= 2019).sum()]

def tests(x, name):
    x = x.dropna()
    adf_p = adfuller(x, autolag="AIC")[1]
    kpss_p = kpss(x, regression="c", nlags="auto")[1]
    return {"series": name, "n": len(x), "ADF p": adf_p, "KPSS p": kpss_p}

pd.DataFrame([
    tests(y_pre, "level"),
    tests(y_pre.diff(), "Δ (first difference)"),
    tests(y_pre.diff(11), "Δ11 (seasonal difference)"),
    tests(y_pre.diff().diff(11), "Δ Δ11"),
]).set_index("series")

# %% [markdown]
# ADF cannot reject a unit root in the level or in the first difference, but rejects it
# clearly after **seasonal** differencing, so D = 1. KPSS (p-values are capped at 0.10 by the
# test's table) never rejects, which is expected with only five years of data.
#
# The pre-COVID data alone would allow d = 0: the level was flat. The series the model has to
# carry is not flat – it went from under 10% of the 2019 level to 150% of it and is still
# rising – so the level is modelled as a random walk as well (d = 1). With d = D = 1 the
# year-on-year growth rate itself is persistent, which suits a recovery; the 2025 and 2026
# results below are the test of that choice.
#
# ACF/PACF of the differenced pre-COVID series:

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
plot_acf(y_pre.diff().diff(11).dropna(), lags=22, ax=ax[0]); ax[0].set_title("ACF of Δ Δ11 log per day")
plot_pacf(y_pre.diff().diff(11).dropna(), lags=20, ax=ax[1], method="ywm"); ax[1].set_title("PACF")
plt.tight_layout(); plt.show()

# %% [markdown]
# The lag-1 spike suggests a low-order AR or MA term; the seasonal lag (11) is weak. The
# grid search below lets AIC choose, using **only data up to December 2024**, so that 2025
# and 2026 stay out of sample.

# %%
n24 = int((s.index < "2025-01-01").sum())
n25 = int((s.index < "2026-01-01").sum())
sel = M.select_sarima(M.log_target(s.iloc[:n24], mask.iloc[:n24]))
order, sorder = sel.order[0], sel.seasonal_order[0]
print(f"selected: SARIMA{order}{sorder}[11]")
sel.head(6)

# %% [markdown]
# ## 4. Evaluation
#
# Three models, all fitted on log visitors per day with the COVID window missing:
#
# * **SARIMA** – the order chosen above;
# * **Structural** – local linear trend + 11-period seasonal (a different model family, as a check);
# * **Seasonal naive** – same period last year, the baseline any model must beat.
#
# Errors in visitors. MASE divides MAE by the in-sample seasonal-naive error, so below 1
# would beat a naive forecast *in normal times*; recovery years make every model worse than that.
#
# ### Validation: forecast 2025 from the end of 2024

# %%
scale = M.mase_scale(s.iloc[:n24], mask.iloc[:n24])
fc25 = M.run_models(s, n24, 11, order, sorder, mask)
orig11 = M.forecast_original_method(first[:"2024-12-31"], 11, fc25["SARIMA"].periods)
act25 = s.iloc[n24:n24 + 11].set_index("period").visitors
rows = {name: M.metrics(act25, fc.mean, scale) for name, fc in fc25.items()}
rows["Original method"] = M.metrics(act25, orig11.mean, scale)
val = pd.DataFrame(rows).T
val["95% PI covers"] = [f"{np.mean((act25.values >= f.lo95) & (act25.values <= f.hi95)):.0%}"
                        for f in [*fc25.values(), orig11]]
val

# %%
fig = P.forecast_vs_actual(act25, {
    "SARIMA": (fc25["SARIMA"].mean, P.ORANGE, "-", fc25["SARIMA"]),
    "Original method": (orig11.mean, P.GREY, "--", None),
    "Seasonal naive": (fc25["Seasonal naive"].mean, P.BLUE, ":", None),
}, "2025: forecasts made at the end of 2024 vs what happened", band="SARIMA")
fig.savefig(FIG / "validation_2025.png"); plt.show()

# %% [markdown]
# ### Test: forecast January–October 2026 from the end of 2025
#
# Nothing was tuned on this period.

# %%
fc26 = M.run_models(s, n25, len(s) - n25, order, sorder, mask)
act26 = s.iloc[n25:].set_index("period").visitors
test = pd.DataFrame({name: M.metrics(act26, fc.mean, scale) for name, fc in fc26.items()}).T
test["95% PI covers"] = [f"{np.mean((act26.values >= f.lo95) & (act26.values <= f.hi95)):.0%}" for f in fc26.values()]
test

# %%
fig = P.forecast_vs_actual(act26, {
    "SARIMA": (fc26["SARIMA"].mean, P.ORANGE, "-", fc26["SARIMA"]),
    "Seasonal naive": (fc26["Seasonal naive"].mean, P.BLUE, ":", None),
}, "2026: forecasts made at the end of 2025 vs what happened", band="SARIMA")
fig.savefig(FIG / "test_2026.png"); plt.show()

# %% [markdown]
# ### Rolling-origin backtest
#
# Refit at every month-end from December 2024 to September 2026 and forecast up to 11
# periods ahead (165 forecasts per model).

# %%
bt = M.backtest(s, n24, 11, order, sorder, mask)
summary = M.summarise_backtest(bt, scale)
summary

# %%
fig = P.horizon_errors(bt); fig.savefig(FIG / "backtest.png"); plt.show()

# %% [markdown]
# SARIMA has the lowest error at every horizon except one step ahead, where it ties with
# the structural model, and it is about three times as accurate as the seasonal naive
# baseline. Its intervals are a little too narrow (90% of outcomes inside the 95% interval,
# 75% inside the 80% one), so read them as optimistic. The structural model was better on the
# 2026 test alone but worse overall, so SARIMA stays. Both under-forecast 2026: growth sped up
# beyond the trend they had learned – this is a policy-driven recovery, not a stable process.

# %% [markdown]
# ## 5. Final model and forecast
#
# The model that was evaluated is the one used: the same order, refitted on all data to
# October 2026. Re-running the AIC search on the full data gives near-identical scores for
# several orders (below); the top one adds two seasonal terms with an MA coefficient at the
# edge of invertibility and huge standard errors, and BIC prefers the simpler order, so it is
# not worth the switch.

# %%
y_full = M.log_target(s, mask)
print(M.select_sarima(y_full).head(5).to_string())
final = M.fit_sarima(y_full, order, sorder)
print(f"\nfinal: SARIMA{order}{sorder}[11]")
print(final.summary().tables[1])

# %% [markdown]
# Residual check. The first 12 residuals (start-up) and 2024 (the filter re-learning the
# level after the gap, with no previous year to difference against) are left out.

# %%
r = pd.Series(np.asarray(final.resid), index=s.index)
keep = (r.index >= s.index[12]) & ~mask.values & ~((r.index >= "2024-01-01") & (r.index < "2025-01-01"))
print(acorr_ljungbox(r[keep], lags=[6, 11], model_df=order[0] + order[2]).round(3))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(r[keep].index, r[keep].values, "o", ms=3, color=P.BLUE); ax[0].axhline(0, color=P.INK2, lw=1)
ax[0].set_title("Residuals (log scale)")
plot_acf(r[keep].values, lags=22, ax=ax[1]); ax[1].set_title("Residual ACF")
plt.tight_layout(); plt.show()

# %% [markdown]
# Ljung–Box p-values are about 0.08 (6 lags) and 0.09 (11 lags): no rejection of white noise
# at the 5% level, but not a comfortable pass either. (The kept residuals join two separate
# stretches, pre-COVID and 2025–2026, so the test is approximate.)

# %%
periods = M.next_periods(int(s.year.iloc[-1]), s.period.iloc[-1], 13)
fc = M.forecast_sarima(y_full, 13, periods, order, sorder).frame()
fig = P.final_forecast(s, fc); fig.savefig(FIG / "forecast.png"); plt.show()

out = fc.copy()
out["period"] = out.period.map(dict(zip(data.PERIODS, P.PERIOD_LABELS)))
out[["forecast", "lo80", "hi80", "lo95", "hi95"]] = out[["forecast", "lo80", "hi80", "lo95", "hi95"]].round(-2).astype(int)
out.to_csv(ROOT / "reports" / "forecast.csv", index=False)
out.set_index(["year", "period"]).style.format("{:,.0f}")

# %%
y27 = fc[fc.year == 2027]
print(f"2027 total (median forecast): {y27.forecast.sum():,.0f}  "
      f"vs 2025: {s[s.year == 2025].visitors.sum():,.0f}")

# %% [markdown]
# ## 6. Limitations
#
# * **The recent level is driven by policy.** Growth since 2024 came with China's wider
#   visa-free entry; a change in that policy would move the level in a way no univariate
#   model can foresee. The intervals cover statistical noise, not that.
# * **Jan–Feb stays combined** because most of the history only has the combined figure.
# * **The basis ratio assumes the 2024 restatement applies uniformly to earlier years.** It
#   holds for every month where it can be checked (2023-06 to 2024-05).
# * **Forecasts are medians** (exponentiated log forecasts); the mean would be slightly higher.
# * Exogenous variables (CPI, exchange rates) were suggested in the slides. They would need
#   their own forecasts for the horizon and show no clear link to the series; they are left out.
