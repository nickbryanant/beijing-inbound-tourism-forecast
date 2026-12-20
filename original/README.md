# Original competition code

Kept as submitted, for reference. The rebuilt analysis is in
[`../notebooks/forecast.ipynb`](../notebooks/forecast.ipynb); the README at the top of the
repository lists what was wrong here and how it was fixed.

* `Visitor_forecast.ipynb` – the notebook behind the presentation (Google Colab, with its
  outputs). It read a spreadsheet of the official figures (`Number of Tourist inbound
  Beijing.xlsx`, sheet `Sheet8`) that is not included; `bjtourism.data.as_first_published()`
  rebuilds the same series from the official reports, and the rebuilt series reproduces the
  notebook's printed MAE to within 1%.
* `holiday_data_experiment.ipynb` – an early experiment on desensitised holiday-period
  figures (人次脱敏值); that data file is not included. As written, `df.asfreq('M')` on
  month-start dates turns every value into NaN.

These notebooks do not run on current library versions without changes (missing
`import itertools`; recent statsmodels refuses to forecast from a date index without a
frequency).
