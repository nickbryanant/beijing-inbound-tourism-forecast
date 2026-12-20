# Beijing inbound tourism forecast (SARIMA)

Forecasting the number of inbound (foreign, Hong Kong, Macao and Taiwan) visitors to
Beijing from the official monthly statistics, with an honest evaluation against what
actually happened.

This started as a competition project, *Destination Tourist Arrivals Prediction Model*
(team 携手共进步, **Best Presentation** award). The original notebook is kept in
[`original/`](original). This version rebuilds the data from the source, fixes the
modelling mistakes, and tests the forecasts out of sample.

![History](reports/figures/history.png)

## Results

The model is **SARIMA(1,1,0)(0,1,0) with an 11-period season**, fitted to log visitors per
day, with the COVID years (2020–2023) treated as missing values. The order was chosen by AIC
using data up to December 2024 only.

| Out-of-sample check | SARIMA | Seasonal naive | Original method |
|---|---:|---:|---:|
| 2025, forecast at the end of 2024 (11 periods) | **8.7%** MAPE | 28.2% | 25.4% |
| Jan–Oct 2026, forecast at the end of 2025 (9 periods, untouched test) | **7.6%** | 24.5% | – |
| Rolling origin, Dec 2024 – Sep 2026, 1–11 periods ahead (165 forecasts) | **8.5%** | 24.8% | – |

In the rolling backtest 90% of outcomes fell inside the SARIMA 95% interval (75% inside the
80% interval), so the intervals are slightly too narrow. A structural model (local linear
trend + seasonal) was tried as a check: 10.5% in the rolling backtest.

![2025 validation](reports/figures/validation_2025.png)

**What happened to the original forecast?** The competition model forecast 4.40 million
visitors for 2025. The official figure is **5.48 million**: the forecast was 20% short, with
a 25% average monthly error. The accuracy it reported (MAE 7.4% of the mean on the slides,
21.7% in the notebook) compared the forecast with the last 12 observed values – data the
model had been trained on.

### Forecast to December 2027

![Forecast](reports/figures/forecast.png)

Median forecasts with 80% and 95% intervals are in [`reports/forecast.csv`](reports/forecast.csv).
The model carries the recent growth rate forward: it puts 2027 at about 9.3 million, up
from 5.5 million in 2025. Growth since 2024 has come with China's wider visa-free entry
rules, so the forecast is only as good as the assumption that nothing changes there.

## Data

**Source:** Beijing Municipal Bureau of Culture and Tourism (北京市文化和旅游局), monthly tables
of inbound visitors, <https://whlyj.beijing.gov.cn/zwgk/zxgs/tjxx/> (current year) and
`…/tjxx/history/<year>/` (archive).

| File | Contents |
|---|---|
| [`data/raw/reports.csv`](data/raw/reports.csv) | One row per published page (January 2015 – October 2026): the 合计 (total) row as printed – month, year-to-date, previous-year columns and growth rates – with the page URL. |
| [`data/processed/inbound_monthly_published.csv`](data/processed/inbound_monthly_published.csv) | One row per period, both statistical bases where available, with the source of each value. |
| [`data/processed/inbound_11_periods.csv`](data/processed/inbound_11_periods.csv) | The modelling series: 11 periods a year, harmonised to one basis, visitors per day. |

`python -m bjtourism.data` (from `src/`) rebuilds the processed files and fails if a check
fails. Every month value is checked against the change in the year-to-date total, against
the same figure printed in the next year's report, and the yearly sums against the
published annual totals.

Things the source does that the model has to respect:

* **January and February are one figure until 2024**, so the series has 11 periods a year
  and the seasonal period is 11, not 12. From 2025 the two months are added together.
* **The definition changed in June 2024.** Until May 2024 the tables count *overnight*
  inbound visitors (入境过夜游); from June 2024 all inbound visitors (入境游), and the whole of
  2024 was restated. The restated figures are the old ones × 1.17647 in every month that can
  be compared, so older data are rescaled by that factor.
* **Three inconsistencies in the 2021 reports** (October–December): the 2022 reports print
  different comparison figures, and the December 2021 month value does not match the
  year total. They are documented in `data.KNOWN_ISSUES`; all three are inside the COVID
  window, which the models do not use.

## What changed from the original

| Original | Problem | Now |
|---|---|---|
| Seasonal period 12 | Jan–Feb is one row, so a year has 11 rows | period 11 |
| COVID rows deleted, 2019-12 joined to 2024 | breaks the seasonal phase at the join | COVID kept as missing values; the Kalman filter skips them |
| Grid search scored against the last 12 training points | selection rewarded nothing real | AIC on training data only |
| Accuracy measured on training data | not an out-of-sample error | tested on 2025 and 2026 actuals, plus a rolling backtest |
| 2024 mixed two statistical bases | a false 18% jump in June 2024 | one basis throughout |
| Raw counts, constraints switched off | symmetric, very wide intervals; growth treated as additive | log visitors per day |
| Missing import, `fillna(inplace=True)` no-op, no date frequency | ran only thanks to earlier session state; current statsmodels refuses it | a tested package, CI |
| Slides cite a Kaggle 1995–2021 training set | the code never used it | one documented source |

## Repository

```
data/raw/            official figures, one row per report page
data/processed/      built series (generated)
src/bjtourism/       data.py (build + checks), models.py (models, backtest), plots.py
notebooks/           forecast.ipynb – the full analysis (forecast.py is the same notebook as a script)
reports/             figures and forecast.csv
original/            the competition notebook as submitted, and an early experiment
slides/              the competition presentation (PDF)
tests/               data checks and model tests
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                      # data checks + model tests
jupyter notebook notebooks/forecast.ipynb
```

## Team

Team 携手共进步: 赖整义, 林榅培 (Nick Bryan Anthony Wijaya), 周唱孝, 丁亮升.
The rebuild of the data and models in this repository was done after the competition.
