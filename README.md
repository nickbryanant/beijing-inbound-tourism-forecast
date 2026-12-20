# Beijing inbound tourism forecast (SARIMA)

Forecasting how many inbound visitors (foreign, Hong Kong, Macao and Taiwan)
come to Beijing each month, using the official monthly statistics.

This started as a competition project, *Destination Tourist Arrivals Prediction
Model* (team 携手共进步), which won Best Presentation. Looking back at it later,
a lot of it was wrong: the data cleaning, the seasonality, and especially the
way it was evaluated. So this repo rebuilds the data from the source, fixes
the model, and checks the forecasts against what actually happened in 2025 and
2026. The original notebook is still in [`original/`](original).

![History](reports/figures/history.png)

## Results

The model is SARIMA(1,1,0)(0,1,0) with an 11-period season (explained below),
fitted on log visitors per day. The COVID years (2020-2023) are treated as
missing data. The model order was picked by AIC using only data up to
December 2024.

Average error per period (MAPE):

| Test | SARIMA | Same as last year | Original model |
|---|---:|---:|---:|
| Forecast 2025 from the end of 2024 | 8.7% | 28.2% | 25.4% |
| Forecast Jan-Oct 2026 from the end of 2025 | 7.6% | 24.5% | - |
| Rolling forecasts, Dec 2024 - Sep 2026, 1-11 periods ahead | 8.5% | 24.8% | - |

The 2026 test wasn't used for any tuning. In the rolling test, 90% of the
actual values landed inside the 95% interval, so the intervals are a bit too
narrow. A structural model (local linear trend + seasonal) was also tried and
got 10.5% in the rolling test.

![2025 validation](reports/figures/validation_2025.png)

How did the original competition forecast do? It said 4.40 million visitors
for 2025. The official number is 5.48 million, so it was about 20% too low,
with an average monthly error of 25%. The accuracy we reported back then
(MAE 7.4% of the mean on the slides, 21.7% in the notebook) compared the
forecast with the last 12 months of data, which the model had already been
trained on, so it didn't mean much.

### Forecast to December 2027

![Forecast](reports/figures/forecast.png)

The numbers (median with 80% and 95% intervals) are in
[`reports/forecast.csv`](reports/forecast.csv). The model basically assumes the
recent growth keeps going, which puts 2027 at about 9.3 million (2025 was
5.5 million). A lot of that growth came with China's visa-free entry
policies, so if those change, the forecast won't hold.

## Data

Source: Beijing Municipal Bureau of Culture and Tourism (北京市文化和旅游局),
monthly inbound visitor tables, <https://whlyj.beijing.gov.cn/zwgk/zxgs/tjxx/>
(current year) and `.../tjxx/history/<year>/` (older years).

- [`data/raw/reports.csv`](data/raw/reports.csv): one row per published page
  (Jan 2015 - Oct 2026), with the total row as printed (month, year-to-date,
  last year's figures, growth rates) and the page URL.
- [`data/processed/inbound_monthly_published.csv`](data/processed/inbound_monthly_published.csv):
  one row per period, with the source of every value.
- [`data/processed/inbound_11_periods.csv`](data/processed/inbound_11_periods.csv):
  the series the model uses.

Running `python -m bjtourism.data` (from `src/`) rebuilds the processed files.
It checks that every month adds up with the year-to-date total and matches the
same number printed in the next year's report, and stops if something doesn't.

A few things about this data that the original project missed:

- **January and February are reported together until 2024.** So there are only
  11 data points per year and the seasonal period has to be 11, not 12. For
  2025 onwards the two months are added together to match.
- **The definition changed in June 2024.** Before that the tables count only
  overnight visitors (入境过夜游); from June 2024 they count all inbound
  visitors (入境游), and 2024 was restated. The new numbers are the old ones
  x 1.17647 in every month where both exist, so the older data is scaled by
  that factor.
- **The 2021 reports have a few mistakes** (October-December don't match
  between reports, and the December figure doesn't match the year total).
  They're listed in `data.KNOWN_ISSUES`. They're all in the COVID period, which
  the model doesn't use anyway.

## What changed from the original

- Seasonal period 12 -> 11, because Jan-Feb is one data point.
- The original deleted the COVID rows and glued Dec 2019 straight onto 2024,
  which shifts the seasons. Now those years are kept as missing values and the
  Kalman filter just skips them.
- The grid search scored models against the last 12 training points, which
  doesn't measure anything real. Now the order is chosen by AIC on training
  data only.
- The accuracy was measured on training data. Now it's tested on 2025 and 2026
  data the model never saw, plus a rolling backtest.
- 2024 mixed the old and new definitions, which made a fake 18% jump in June
  2024. Everything is on one basis now.
- Raw counts with the stationarity constraints turned off gave very wide,
  symmetric intervals. Now it models log visitors per day.
- The notebook only ran because of leftover session state (missing
  `import itertools`, a `fillna(inplace=True)` that did nothing, dates without
  a frequency, which newer statsmodels rejects). Now the code is a small
  package with tests.
- The slides mention a Kaggle 1995-2021 training set that the code never
  actually used. Now there's one documented data source.

## Repo layout

```
data/raw/          official figures, one row per report page
data/processed/    built series (generated)
src/bjtourism/     data.py (build + checks), models.py (models, backtest), plots.py
notebooks/         forecast.ipynb: the full analysis (forecast.py is the same as a script)
reports/           figures and forecast.csv
original/          the competition notebook and an early experiment
slides/            the competition slides (PDF)
tests/             data checks and model tests
```

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q
jupyter notebook notebooks/forecast.ipynb
```

## Team

Team 携手共进步: 赖整义, 林榅培 (Nick Bryan Anthony Wijaya), 周唱孝, 丁亮升.
The rebuild in this repo was done after the competition.
