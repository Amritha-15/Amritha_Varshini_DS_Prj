# Fremont Bridge daily forecast

Reproducibly analyzes Seattle Fremont Bridge bicycle-counter data and forecasts
daily Total crossings for 1–7 December 2026.

## Setup and run

Requires Python 3.13 and the Windows Python launcher (`py`). From the project
root, one command creates a fresh environment, installs pinned packages,
removes only generated outputs, and rebuilds all reports and forecasts:

```powershell
.\run.ps1 -Fresh
```

For subsequent runs using the existing environment, run `.\run.ps1`.

The script expects the supplied `fremont.csv` in the project root. It filters
to 1 January 2023 through 30 November 2026 while reading the file; rows outside
that range are not used in diagnostics, features, fitting, or reports. It uses
the `Date` and `Total` columns only for analysis and forecasts. East and West
are retained only for source-row duplicate checks.

## Results

- `forecasts.csv`: seven daily point forecasts, approximate 95% prediction
  intervals, and seasonal-naive analogs.
- `reports/insights_report.pdf`: five quantified findings and data-quality /
  missing-value treatment.
- `reports/technical_report.pdf`: rolling backtest, model selection, forecast,
  intervals, and Thanksgiving caveat.
- `results/analysis_summary.json`: machine-readable audit and reported values.
- `results/model_metrics.csv`, `results/backtest_folds.csv`, and
  `results/backtest_predictions.csv`: reproducible evaluation details.
- `hourly_forecast.csv`: 168 hourly forecasts, calibrated to the selected daily
  model so each 24-hour sum equals the daily point forecast.
- `results/early_december_backtest.csv`,
  `results/early_december_model_metrics.csv`,
  `results/early_december_by_year.csv`, and
  `results/holiday_backtest_metrics.csv`: early-December and holiday tests.
- `results/hourly_backtest_metrics.csv` and
  `results/hourly_backtest_predictions.csv`: hourly stretch validation.

On the supplied data, Jan–Nov mean daily crossings were **2,590 (2023), 2,657
(2024), 2,939 (2025), and 3,541 (2026)**, a **36.7%** 2023–26 increase.
Year-over-year changes are reported in the analysis summary. July had the
highest monthly mean (4,062/day) and
December the lowest (1,408/day). Weekends averaged 2,044/day, 35.1% below
weekdays. The hourly mean peaked at 17:00 (341) and bottomed at 03:00 (6).
US federal holidays averaged 34.0% below non-holidays matched by weekday;
this is descriptive and does not establish a cause.

The scoped file contains 34,320 rows. Its four spring-forward dates each have a
null 02:00 placeholder, which is not a real local hour. Its four fall-back dates
each have 24 rows, 24 distinct clock labels, and exactly one 01:00 row; there is
no second timestamp to count as missing. Completeness follows the observed CSV
convention rather than inventing a 25th row. After excluding the spring
placeholder, 11 valid hourly slots are missing in one incomplete day.
Past weekday/hour medians had lower seeded masked-day daily-total MAE than
within-day interpolation (31.3 vs 34.9 bicycles/day). There were 485
zero-count hours, 250 hourly values beyond the 3×IQR rule, and no duplicate
timestamp groups.

The pipeline compares plain SARIMA with SARIMA using US-holiday, adjacent-day,
and Thanksgiving-window regressors on the same rolling origins. It reports
all-fold, early-December, and holiday-only errors; it uses no hand correction.
Early-December actuals for Dec 1–7 averaged 1,274/day (2023), 1,934/day (2024),
and 1,934/day (2025); Dec 3 actuals were 601, 2,572, and 2,612 respectively.
The final Dec 3 forecast is the selected model's direct output from its
365-day history and date features. The seasonal-naive Dec 3 analog is 765 from
Thanksgiving, 26 November, which is why the baseline is unusually low.

The optional hourly approach uses the same hour from the previous week as the
hourly profile and scales that profile to the selected daily forecast; this
preserves the daily forecasts without an unrelated hourly total. It is
backtested on the three prior early-December weeks against the unscaled
same-hour-last-week baseline.

## Method notes

Daily completeness is evaluated against the source's encoded local-hour
convention: ordinary days have 24 distinct labels, spring-forward days have
23 physical hours (the null 02:00 placeholder is ignored), and fall-back days
in this file have 24 distinct labels (one 01:00 row). Exact duplicate source
rows are removed; a fall-back repeated-hour row, if present in another source
extract, is preserved and counted; other ambiguous repeated timestamps are
excluded and treated as missing.
Incomplete daily totals are never presented or scored as observed totals.
Missing hourly readings are filled for model training using whichever of
past-only weekday/hour medians or within-day interpolation has lower seeded
masked-day daily-total MAE. Backtest scoring uses complete observed days only.

The benchmark uses non-overlapping rolling 7-day test windows beginning
30 November 2023. It includes the early-December windows from 2023, 2024, and
2025. No random train/test split is used. Model inputs are past daily Total
values and date-derived calendar features, including US federal holidays.
MASE is the primary metric; MAE is also reported in bicycles/day. A complex
model is selected only if its paired-fold MASE improvement over seasonal naive
has a 95% bootstrap interval entirely below zero. Prediction intervals are
empirical rolling-backtest residual quantiles by forecast horizon and are not
guaranteed coverage.

The 1–7 December seasonal-naive baseline copies 24–30 November 2026. That
analog week includes Thanksgiving (26 November), so the baseline carries the
observed holiday-week pattern into the forecast.
