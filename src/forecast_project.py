from __future__ import annotations

import json
import math
import textwrap
import warnings
from pathlib import Path

import holidays
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
from matplotlib.backends.backend_pdf import PdfPages
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "fremont.csv"
OUTPUT_DIR = ROOT / "reports"
RESULTS_DIR = ROOT / "results"
START = pd.Timestamp("2023-01-01")
END = pd.Timestamp("2026-11-30")
FORECAST_START = pd.Timestamp("2026-12-01")
TIMEZONE = "America/Los_Angeles"
SEED = 20261221
WINDOWS = {"365d": 365, "expanding": None}
MODELS = ("seasonal_naive", "ETS", "SARIMA", "SARIMA_holiday", "LightGBM")
SARIMA_HOLIDAY_FEATURES = (
    "is_us_holiday",
    "day_before_holiday",
    "day_after_holiday",
    "is_thanksgiving",
    "thanksgiving_window",
)

DATE_COLUMN = "Date"
TOTAL_COLUMN = "Fremont Bridge Sidewalks, south of N 34th St Total"
AUDIT_COLUMNS = [
    DATE_COLUMN,
    TOTAL_COLUMN,
    "Fremont Bridge Sidewalks, south of N 34th St Cyclist West Sidewalk",
    "Fremont Bridge Sidewalks, south of N 34th St Cyclist East Sidewalk",
]

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.labelsize": 8,
        "figure.titlesize": 13,
        "legend.fontsize": 7,
    }
)


def load_scoped_data(path: Path) -> tuple[pd.DataFrame, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Expected input CSV at {path}")

    kept = []
    rows_read = 0
    invalid_dates = 0
    outside_scope = 0
    actual_columns = pd.read_csv(path, nrows=0).columns.tolist()
    missing_columns = sorted(set(AUDIT_COLUMNS) - set(actual_columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")

    for chunk in pd.read_csv(path, usecols=AUDIT_COLUMNS, chunksize=25000):
        rows_read += len(chunk)
        dates = pd.to_datetime(
            chunk[DATE_COLUMN],
            format="%m/%d/%Y %I:%M:%S %p",
            errors="coerce",
        )
        invalid_dates += int(dates.isna().sum())
        in_scope = dates.ge(START) & dates.lt(END + pd.Timedelta(days=1))
        outside_scope += int((dates.notna() & ~in_scope).sum())
        chunk = chunk.loc[in_scope].copy()
        chunk[DATE_COLUMN] = dates.loc[in_scope]
        chunk[TOTAL_COLUMN] = pd.to_numeric(chunk[TOTAL_COLUMN], errors="coerce")
        kept.append(chunk)

    if not kept:
        raise ValueError("No rows remain in the requested date range.")
    data = pd.concat(kept, ignore_index=True)
    if data.empty:
        raise ValueError("No rows remain in the requested date range.")
    if data[DATE_COLUMN].min() < START or data[DATE_COLUMN].max() > END + pd.Timedelta(hours=23):
        raise AssertionError("Out-of-scope timestamps remained after load-time filtering.")
    data = data.sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)
    load_audit = {
        "source_file": path.name,
        "source_rows_read": rows_read,
        "in_scope_rows": int(len(data)),
        "rows_outside_scope_dropped_at_load": outside_scope,
        "rows_with_unparseable_dates_dropped_at_load": invalid_dates,
        "date_min": data[DATE_COLUMN].min().isoformat(),
        "date_max": data[DATE_COLUMN].max().isoformat(),
        "columns": actual_columns,
    }
    return data, load_audit


def is_fall_back_hour(day: pd.Timestamp, hour: int) -> bool:
    if hour != 1 or day.month != 11:
        return False
    month_days = pd.date_range(day.replace(day=1), day + pd.offsets.MonthEnd(0), freq="D")
    first_sunday = next(d for d in month_days if d.dayofweek == 6)
    return day.normalize() == first_sunday.normalize()


def normalize_observations(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    duplicate_rows = int(data.duplicated(subset=AUDIT_COLUMNS, keep="first").sum())
    clean = data.drop_duplicates(subset=AUDIT_COLUMNS, keep="first").copy()
    duplicate_times = clean[DATE_COLUMN].duplicated(keep=False)
    duplicate_timestamp_groups = int(clean.loc[duplicate_times, DATE_COLUMN].nunique())
    keep_mask = pd.Series(True, index=clean.index)
    fallback_groups = 0
    excluded_ambiguous_rows = 0
    for timestamp, group in clean.loc[duplicate_times].groupby(DATE_COLUMN, sort=False):
        day = timestamp.normalize()
        if is_fall_back_hour(day, timestamp.hour) and len(group) == 2:
            fallback_groups += 1
        else:
            keep_mask.loc[group.index] = False
            excluded_ambiguous_rows += len(group)
    clean = clean.loc[keep_mask].copy()
    remaining = clean[DATE_COLUMN].duplicated(keep=False)
    if remaining.any():
        raise ValueError("Unresolved duplicate timestamps remain after DST handling.")
    audit = {
        "exact_duplicate_rows_removed": duplicate_rows,
        "duplicate_timestamp_groups_before_resolution": duplicate_timestamp_groups,
        "fall_back_repeated_hour_groups_retained": fallback_groups,
        "ambiguous_non_dst_duplicate_rows_excluded": excluded_ambiguous_rows,
    }
    return clean.sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True), audit


def expected_hours(
    day: pd.Timestamp, repeated_fall_hour: bool = False
) -> list[int]:
    start = pd.Timestamp(day).normalize().tz_localize(TIMEZONE)
    end = (pd.Timestamp(day).normalize() + pd.Timedelta(days=1)).tz_localize(TIMEZONE)
    hours = sorted(set(pd.date_range(start, end, freq="h", inclusive="left").hour))
    if repeated_fall_hour and is_fall_back_date(day):
        hours.append(1)
        hours.sort()
    return hours


def is_fall_back_date(day: pd.Timestamp) -> bool:
    day = pd.Timestamp(day).normalize()
    if day.month != 11:
        return False
    first_day = day.replace(day=1)
    first_sunday = first_day + pd.Timedelta(days=(6 - first_day.dayofweek) % 7)
    return day == first_sunday


def seasonal_impute(
    day: pd.Timestamp, hour: int, observations: pd.DataFrame
) -> float:
    history = observations.loc[
        observations[DATE_COLUMN].lt(day)
        & observations[TOTAL_COLUMN].notna()
        & observations[DATE_COLUMN].ge(day - pd.Timedelta(days=56))
    ]
    same_week_hour = history.loc[
        history[DATE_COLUMN].dt.dayofweek.eq(day.dayofweek)
        & history[DATE_COLUMN].dt.hour.eq(hour),
        TOTAL_COLUMN,
    ]
    if len(same_week_hour) >= 2:
        return float(same_week_hour.median())
    same_hour = history.loc[history[DATE_COLUMN].dt.hour.eq(hour), TOTAL_COLUMN]
    if len(same_hour):
        return float(same_hour.median())
    recent = observations.loc[
        observations[DATE_COLUMN].lt(day)
        & observations[TOTAL_COLUMN].notna()
        & observations[DATE_COLUMN].ge(day - pd.Timedelta(days=28)),
        TOTAL_COLUMN,
    ]
    if len(recent):
        return float(recent.median())
    raise ValueError(
        f"Cannot causally impute {day.date()} hour {hour}: no prior in-scope observations."
    )


def fill_day_slots(
    day: pd.Timestamp,
    observed: pd.DataFrame,
    history: pd.DataFrame,
    strategy: str,
) -> tuple[list[float], bool, float | None]:
    by_hour: dict[int, list[float]] = {}
    for _, row in observed.iterrows():
        hour = row[DATE_COLUMN].hour
        value = row[TOTAL_COLUMN]
        by_hour.setdefault(hour, []).append(float(value) if pd.notna(value) else np.nan)

    repeated_fall_hour = (
        is_fall_back_date(day) and len(by_hour.get(1, [])) > 1
    )
    hours = expected_hours(day, repeated_fall_hour)
    expected_hour_values = set(hours)
    for hour, values in by_hour.items():
        if hour not in expected_hour_values and any(np.isfinite(value) for value in values):
            raise ValueError(
                f"Non-null reading at nonexistent local hour {day.date()} {hour:02d}:00."
            )
        if hour not in expected_hour_values:
            by_hour[hour] = []

    slots: list[float] = []
    for hour in hours:
        values = by_hour.get(hour, [])
        take = values.pop(0) if values else np.nan
        slots.append(take)

    extra_observations = sum(len(values) for values in by_hour.values())
    if extra_observations:
        raise ValueError(f"Unexpected extra hourly observations for {day.date()}.")

    complete = len(slots) == len(hours) and all(np.isfinite(value) for value in slots)
    observed_total = float(np.nansum(slots))
    if complete:
        return slots, True, observed_total

    if strategy == "seasonal_hour":
        filled = [
            value if np.isfinite(value) else seasonal_impute(day, hour, history)
            for value, hour in zip(slots, hours)
        ]
    elif strategy == "within_day_interpolation":
        series = pd.Series(slots, dtype=float)
        series = series.interpolate(method="linear", limit_direction="both")
        filled = series.tolist()
        if any(not np.isfinite(value) for value in filled):
            fallback = [
                seasonal_impute(day, hour, history)
                for value, hour in zip(slots, hours)
                if not np.isfinite(value)
            ]
            iterator = iter(fallback)
            filled = [
                next(iterator) if not np.isfinite(value) else value for value in filled
            ]
    else:
        raise ValueError(f"Unknown gap-filling strategy: {strategy}")
    return [float(value) for value in filled], False, observed_total


def build_daily_data(
    observations: pd.DataFrame, strategy: str
) -> tuple[pd.DataFrame, dict]:
    days = pd.date_range(START, END, freq="D")
    records = []
    for day in days:
        mask = observations[DATE_COLUMN].dt.normalize().eq(day)
        observed = observations.loc[mask]
        history = observations.loc[observations[DATE_COLUMN].lt(day)]
        filled, complete, observed_total = fill_day_slots(
            day, observed, history, strategy
        )
        records.append(
            {
                "Date": day,
                "Total": float(sum(filled)),
                "observed_total": observed_total,
                "complete": complete,
                "observed_hours": int(observed[TOTAL_COLUMN].notna().sum()),
                "expected_hours": len(filled),
            }
        )
    daily = pd.DataFrame(records).set_index("Date")
    audit = {
        "calendar_days": int(len(daily)),
        "complete_days": int(daily["complete"].sum()),
        "incomplete_days_imputed": int((~daily["complete"]).sum()),
        "imputation_strategy": strategy,
        "imputed_day_sum_total": float(
            daily.loc[~daily["complete"], "Total"].sum()
        ),
    }
    return daily, audit


def compare_imputation_methods(observations: pd.DataFrame) -> dict:
    daily = observations[DATE_COLUMN].dt.normalize()
    day_counts = daily.value_counts()
    non_null_counts = (
        observations.loc[observations[TOTAL_COLUMN].notna()]
        .assign(_day=lambda frame: frame[DATE_COLUMN].dt.normalize())
        .groupby("_day")
        .size()
    )
    complete_candidates = []
    for day, count in day_counts.items():
        if (
            day >= START + pd.Timedelta(days=56)
            and
            day < pd.Timestamp("2023-12-01")
            and count == 24
            and non_null_counts.get(day, 0) == 24
            and len(expected_hours(day)) == 24
        ):
            complete_candidates.append(day)
    if not complete_candidates:
        raise ValueError("No complete ordinary days are available for gap validation.")
    rng = np.random.default_rng(SEED)
    selected = sorted(
        rng.choice(
            np.asarray(complete_candidates, dtype="datetime64[ns]"),
            size=min(160, len(complete_candidates)),
            replace=False,
        )
    )
    comparisons = {"seasonal_hour": [], "within_day_interpolation": []}
    for day_value in selected:
        day = pd.Timestamp(day_value)
        observed = observations.loc[
            observations[DATE_COLUMN].dt.normalize().eq(day)
        ].copy()
        observed = observed.sort_values(DATE_COLUMN)
        true_total = float(observed[TOTAL_COLUMN].sum())
        series = observed[TOTAL_COLUMN].astype(float).to_numpy()
        gap_length = 1 + (int(day.dayofyear) % 3 == 0)
        start = int(rng.integers(0, 24 - gap_length + 1))
        hidden_indices = np.arange(start, start + gap_length)
        masked = observed.copy()
        masked.loc[masked.index[hidden_indices], TOTAL_COLUMN] = np.nan
        history = observations.loc[observations[DATE_COLUMN].lt(day)]
        for strategy in comparisons:
            filled, _, _ = fill_day_slots(day, masked, history, strategy)
            comparisons[strategy].append(abs(sum(filled) - true_total))

    summary = {}
    for strategy, errors in comparisons.items():
        summary[strategy] = {
            "simulated_days": len(errors),
            "mean_absolute_daily_total_error": float(np.mean(errors)),
            "median_absolute_daily_total_error": float(np.median(errors)),
        }
    chosen = min(
        comparisons,
        key=lambda strategy: summary[strategy]["mean_absolute_daily_total_error"],
    )
    summary["selected_strategy"] = chosen
    summary["selection_rule"] = (
        "Lower mean absolute daily-total error on seeded masked complete-day checks."
    )
    return summary


def build_calendar(years: range | list[int]) -> dict[pd.Timestamp, str]:
    return {
        pd.Timestamp(day): str(name)
        for day, name in holidays.US(years=years, observed=True).items()
    }


def calendar_features(day: pd.Timestamp, holiday_map: dict) -> dict[str, float]:
    day = pd.Timestamp(day)
    date_key = day.normalize()
    holiday_name = holiday_map.get(date_key, "")
    next_holiday = date_key + pd.Timedelta(days=1) in holiday_map
    previous_holiday = date_key - pd.Timedelta(days=1) in holiday_map
    is_thanksgiving = "Thanksgiving" in holiday_name
    thanksgiving_window = is_thanksgiving or any(
        "Thanksgiving" in holiday_map.get(
            date_key + pd.Timedelta(days=offset), ""
        )
        for offset in (-1, 1)
    )
    day_of_year = day.dayofyear
    return {
        "dayofweek": float(day.dayofweek),
        "month": float(day.month),
        "dayofmonth": float(day.day),
        "dayofyear_sin": math.sin(2 * math.pi * day_of_year / 365.25),
        "dayofyear_cos": math.cos(2 * math.pi * day_of_year / 365.25),
        "week_sin": math.sin(2 * math.pi * day.isocalendar().week / 52.18),
        "week_cos": math.cos(2 * math.pi * day.isocalendar().week / 52.18),
        "is_weekend": float(day.dayofweek >= 5),
        "is_us_holiday": float(date_key in holiday_map),
        "day_before_holiday": float(next_holiday),
        "day_after_holiday": float(previous_holiday),
        "is_thanksgiving": float(is_thanksgiving),
        "thanksgiving_window": float(thanksgiving_window),
    }


def holiday_exog(dates: pd.DatetimeIndex, holiday_map: dict) -> pd.DataFrame:
    rows = [
        calendar_features(pd.Timestamp(day), holiday_map)
        for day in dates
    ]
    return pd.DataFrame(rows, index=dates).loc[:, SARIMA_HOLIDAY_FEATURES]


def lightgbm_row(
    history: list[float], day: pd.Timestamp, holiday_map: dict
) -> dict[str, float]:
    if len(history) < 28:
        raise ValueError("LightGBM requires 28 prior daily values.")
    row = calendar_features(day, holiday_map)
    for lag in (1, 2, 7, 14, 21, 28):
        row[f"lag_{lag}"] = float(history[-lag])
    for window in (7, 14, 28):
        values = np.asarray(history[-window:], dtype=float)
        row[f"mean_{window}"] = float(values.mean())
        row[f"std_{window}"] = float(values.std(ddof=0))
    return row


def fit_predict(
    model: str,
    train: pd.Series,
    forecast_dates: pd.DatetimeIndex,
    holiday_map: dict,
) -> np.ndarray:
    y = train.to_numpy(dtype=float)
    if model == "seasonal_naive":
        if len(y) < 7:
            raise ValueError("Seasonal naive requires seven training days.")
        return y[-7:].copy()
    if model == "ETS":
        fitted = ExponentialSmoothing(
            y,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=False)
        return np.maximum(0.0, np.asarray(fitted.forecast(7), dtype=float))
    if model in {"SARIMA", "SARIMA_holiday"}:
        exog = None
        forecast_exog = None
        if model == "SARIMA_holiday":
            exog = holiday_exog(train.index, holiday_map)
            forecast_exog = holiday_exog(forecast_dates, holiday_map)
        fitted = SARIMAX(
            y,
            order=(1, 0, 1),
            seasonal_order=(0, 1, 1, 7),
            exog=exog,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=80)
        return np.maximum(
            0.0,
            np.asarray(fitted.forecast(7, exog=forecast_exog), dtype=float),
        )
    if model != "LightGBM":
        raise ValueError(f"Unknown model: {model}")

    values = train.to_numpy(dtype=float).tolist()
    rows, targets = [], []
    dates = train.index
    for index in range(28, len(values)):
        rows.append(lightgbm_row(values[:index], dates[index], holiday_map))
        targets.append(values[index])
    estimator = lgb.train(
        {
            "objective": "regression",
            "metric": "l1",
            "learning_rate": 0.035,
            "num_leaves": 15,
            "min_data_in_leaf": 20,
            "lambda_l2": 2.0,
            "seed": SEED,
            "num_threads": 1,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
        },
        lgb.Dataset(pd.DataFrame(rows), label=np.asarray(targets, dtype=float)),
        num_boost_round=180,
    )
    predictions = []
    for day in forecast_dates:
        row = lightgbm_row(values, day, holiday_map)
        prediction = max(0.0, float(estimator.predict(pd.DataFrame([row]))[0]))
        predictions.append(prediction)
        values.append(prediction)
    return np.asarray(predictions, dtype=float)


def select_training_series(
    daily: pd.DataFrame, cutoff: pd.Timestamp, window: str
) -> pd.Series:
    history = daily.loc[daily.index <= cutoff, "Total"]
    if window == "365d":
        history = history.loc[history.index >= cutoff - pd.Timedelta(days=364)]
    if history.isna().any():
        raise ValueError(f"Training target contains unfilled values at {cutoff.date()}.")
    return history.astype(float)


def hourly_profile_forecast(
    hourly: pd.Series,
    daily_totals: pd.Series,
    forecast_dates: pd.DatetimeIndex,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    cutoff_end = pd.Timestamp(cutoff).normalize() + pd.Timedelta(hours=23)
    rows = []
    for day in forecast_dates.normalize():
        target_total = float(daily_totals.loc[day])
        values = []
        timestamps = pd.date_range(day, periods=24, freq="h")
        for timestamp in timestamps:
            analog = timestamp - pd.Timedelta(days=7)
            if analog > cutoff_end:
                raise ValueError(
                    f"Hourly analog {analog} is after the training cutoff {cutoff_end}."
                )
            value = hourly.get(analog, np.nan)
            if not np.isfinite(value):
                prior = hourly.loc[
                    (hourly.index <= cutoff_end)
                    & (hourly.index < analog)
                    & (hourly.index.dayofweek == timestamp.dayofweek)
                    & (hourly.index.hour == timestamp.hour)
                    & (hourly.index >= analog - pd.Timedelta(days=56))
                ]
                prior = prior.dropna()
                if prior.empty:
                    raise ValueError(
                        f"No past hourly Total available to fill analog {analog}."
                    )
                value = float(prior.median())
            values.append(max(0.0, float(value)))

        profile_total = float(sum(values))
        if profile_total <= 0:
            raise ValueError(
                f"Cannot scale a zero-total hourly profile for {day.date()}."
            )
        scale = target_total / profile_total
        rows.extend(
            {
                "DateTime": timestamp,
                "Date": timestamp.date().isoformat(),
                "Hour": timestamp.hour,
                "hourly_last_week_analog": value,
                "forecast": value * scale,
                "daily_forecast": target_total,
                "daily_scale_factor": scale,
                "method": "same hour last week, scaled to selected daily forecast",
            }
            for timestamp, value in zip(timestamps, values)
        )
    return pd.DataFrame(rows)


def evaluate_hourly_profile_backtest(
    hourly: pd.Series,
    daily_predictions: pd.DataFrame,
    selected_model: str,
    selected_window: str,
) -> pd.DataFrame:
    early_origins = pd.to_datetime(
        ["2023-11-30", "2024-11-30", "2025-11-30"]
    )
    rows = []
    for origin in early_origins:
        fold = daily_predictions.loc[
            daily_predictions["origin"].eq(origin)
            & daily_predictions["model"].eq(selected_model)
            & daily_predictions["training_window"].eq(selected_window)
        ]
        if fold.empty:
            raise ValueError(
                f"Missing selected daily model predictions for {origin.date()}."
            )
        dates = pd.DatetimeIndex(fold["target_date"].sort_values().unique())
        daily_targets = fold.set_index("target_date")["prediction"]
        projected = hourly_profile_forecast(hourly, daily_targets, dates, origin)
        for record in projected.itertuples(index=False):
            timestamp = pd.Timestamp(record.DateTime)
            actual = hourly.get(timestamp, np.nan)
            if not np.isfinite(actual):
                continue
            rows.append(
                {
                    "origin": origin,
                    "DateTime": timestamp,
                    "actual": float(actual),
                    "hourly_last_week_analog": record.hourly_last_week_analog,
                    "calibrated_hourly_forecast": record.forecast,
                    "daily_model": selected_model,
                    "training_window": selected_window,
                    "hourly_naive_absolute_error": abs(
                        float(actual) - record.hourly_last_week_analog
                    ),
                    "calibrated_absolute_error": abs(
                        float(actual) - record.forecast
                    ),
                }
            )
    backtest = pd.DataFrame(rows)
    if backtest.empty:
        raise ValueError("No complete hours were available for hourly backtesting.")
    return backtest


def summarize_hourly_backtest(backtest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, column in (
        ("same-hour-last-week", "hourly_naive_absolute_error"),
        ("hourly profile scaled to daily model", "calibrated_absolute_error"),
    ):
        errors = backtest[column].to_numpy(dtype=float)
        rows.append(
            {
                "model": model,
                "MAE": float(errors.mean()),
                "scored_hours": int(len(errors)),
                "origins": int(backtest["origin"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def run_backtests(
    daily: pd.DataFrame, holiday_map: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    origins = list(pd.date_range("2023-11-30", "2026-11-23", freq="7D"))
    for cutoff in pd.to_datetime(["2024-11-30", "2025-11-30"]):
        if cutoff not in origins:
            origins.append(cutoff)
    origins = sorted(origins)
    prediction_rows = []
    fold_rows = []
    for cutoff in origins:
        forecast_dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=7)
        actual = daily.loc[forecast_dates]
        valid = actual["complete"].to_numpy(dtype=bool)
        if not valid.any():
            continue
        for window in WINDOWS:
            train = select_training_series(daily, cutoff, window)
            scale = float(np.mean(np.abs(train.to_numpy()[7:] - train.to_numpy()[:-7])))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid MASE scale at {cutoff.date()}.")
            for model in MODELS:
                predictions = fit_predict(model, train, forecast_dates, holiday_map)
                fold_errors = []
                for horizon, (date, prediction) in enumerate(
                    zip(forecast_dates, predictions), start=1
                ):
                    if not valid[horizon - 1]:
                        continue
                    target = float(actual.iloc[horizon - 1]["observed_total"])
                    error = target - float(prediction)
                    date_features = calendar_features(date, holiday_map)
                    row = {
                        "origin": cutoff,
                        "target_date": date,
                        "horizon": horizon,
                        "model": model,
                        "training_window": window,
                        "actual": target,
                        "prediction": float(prediction),
                        "absolute_error": abs(error),
                        "scaled_absolute_error": abs(error) / scale,
                        "is_us_holiday": int(date_features["is_us_holiday"]),
                        "thanksgiving_window": int(
                            date_features["thanksgiving_window"]
                        ),
                        "is_thanksgiving": int(date_features["is_thanksgiving"]),
                    }
                    prediction_rows.append(row)
                    fold_errors.append(row)
                if fold_errors:
                    fold_rows.append(
                        {
                            "origin": cutoff,
                            "model": model,
                            "training_window": window,
                            "MAE": float(
                                np.mean([row["absolute_error"] for row in fold_errors])
                            ),
                            "MASE": float(
                                np.mean(
                                    [row["scaled_absolute_error"] for row in fold_errors]
                                )
                            ),
                            "scored_days": len(fold_errors),
                        }
                    )
    predictions = pd.DataFrame(prediction_rows)
    folds = pd.DataFrame(fold_rows)
    if predictions.empty or folds.empty:
        raise ValueError("Backtesting produced no scorable complete days.")
    return predictions, folds


def summarize_backtests(
    predictions: pd.DataFrame, selected_window: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nov30_origins = predictions.loc[
        predictions["origin"].dt.month.eq(11)
        & predictions["origin"].dt.day.eq(30)
        & predictions["origin"].dt.year.isin([2023, 2024, 2025]),
        "origin",
    ].drop_duplicates()
    early_december = predictions.loc[
        predictions["origin"].isin(nov30_origins)
        & predictions["target_date"].dt.month.eq(12)
        & predictions["target_date"].dt.day.le(7)
        & predictions["training_window"].eq(selected_window)
    ].copy()
    early_metrics = (
        early_december.groupby("model", as_index=False)
        .agg(
            MAE=("absolute_error", "mean"),
            MASE=("scaled_absolute_error", "mean"),
            scored_days=("target_date", "count"),
        )
        .sort_values("MASE")
        .reset_index(drop=True)
    )
    early_by_year = (
        early_december.groupby(
            ["origin", "model"], as_index=False
        )
        .agg(
            actual_week_mean=("actual", "mean"),
            predicted_week_mean=("prediction", "mean"),
            MAE=("absolute_error", "mean"),
            MASE=("scaled_absolute_error", "mean"),
            scored_days=("target_date", "count"),
        )
        .sort_values(["origin", "model"])
        .reset_index(drop=True)
    )

    holiday_rows = []
    for label, mask in (
        ("all US federal holidays", predictions["is_us_holiday"].eq(1)),
        ("Thanksgiving day", predictions["is_thanksgiving"].eq(1)),
        ("Thanksgiving +/- 1 day", predictions["thanksgiving_window"].eq(1)),
    ):
        scoped = predictions.loc[mask]
        for (model, window), group in scoped.groupby(
            ["model", "training_window"]
        ):
            holiday_rows.append(
                {
                    "event": label,
                    "model": model,
                    "training_window": window,
                    "MAE": float(group["absolute_error"].mean()),
                    "MASE": float(group["scaled_absolute_error"].mean()),
                    "scored_days": int(len(group)),
                }
            )
    holiday_metrics = pd.DataFrame(holiday_rows).sort_values(
        ["event", "training_window", "MASE"]
    )
    return early_december, early_metrics, early_by_year, holiday_metrics


def evaluate_models(
    predictions: pd.DataFrame, folds: pd.DataFrame
) -> tuple[pd.DataFrame, str, str, dict]:
    summary = (
        predictions.groupby(["model", "training_window"], as_index=False)
        .agg(
            MAE=("absolute_error", "mean"),
            MASE=("scaled_absolute_error", "mean"),
            scored_days=("target_date", "count"),
        )
        .sort_values(["MASE", "MAE"])
        .reset_index(drop=True)
    )
    learned = summary.loc[summary["model"].ne("seasonal_naive")]
    pooled_windows = learned.groupby("training_window")["MASE"].mean().sort_values()
    selected_window = str(pooled_windows.index[0])

    selected_rows = summary.loc[
        summary["training_window"].eq(selected_window)
    ].sort_values("MASE")
    best_candidate = selected_rows.loc[
        selected_rows["model"].ne("seasonal_naive")
    ].iloc[0]
    rng = np.random.default_rng(SEED)
    baseline_folds = folds.loc[
        folds["model"].eq("seasonal_naive")
        & folds["training_window"].eq(selected_window),
        ["origin", "MASE"],
    ].rename(columns={"MASE": "baseline_MASE"})
    sarima_folds = folds.loc[
        folds["model"].eq("SARIMA")
        & folds["training_window"].eq(selected_window),
        ["origin", "MASE"],
    ].rename(columns={"MASE": "sarima_MASE"})
    holiday_sarima_folds = folds.loc[
        folds["model"].eq("SARIMA_holiday")
        & folds["training_window"].eq(selected_window),
        ["origin", "MASE"],
    ].rename(columns={"MASE": "holiday_sarima_MASE"})
    sarima_paired = sarima_folds.merge(holiday_sarima_folds, on="origin")
    holiday_differences = (
        sarima_paired["holiday_sarima_MASE"] - sarima_paired["sarima_MASE"]
    ).to_numpy(dtype=float)
    holiday_bootstrap = np.array(
        [
            rng.choice(
                holiday_differences,
                size=len(holiday_differences),
                replace=True,
            ).mean()
            for _ in range(2000)
        ]
    )
    holiday_ci = np.quantile(holiday_bootstrap, [0.025, 0.975])

    december_origins = pd.to_datetime(
        ["2023-11-30", "2024-11-30", "2025-11-30"]
    )
    early_december = predictions.loc[
        predictions["origin"].isin(december_origins)
        & predictions["training_window"].eq(selected_window)
        & predictions["target_date"].dt.month.eq(12)
        & predictions["target_date"].dt.day.le(7)
    ]
    early_mase = early_december.groupby("model")["scaled_absolute_error"].mean()
    holiday_model_early_mase = float(early_mase.get("SARIMA_holiday", np.nan))
    plain_model_early_mase = float(early_mase.get("SARIMA", np.nan))

    complex_wins = bool(
        best_candidate["MASE"]
        < selected_rows.loc[
            selected_rows["model"].eq("seasonal_naive"), "MASE"
        ].iloc[0]
    )
    selected_model = (
        str(best_candidate["model"]) if complex_wins else "seasonal_naive"
    )
    holiday_tie_break = bool(
        complex_wins
        and best_candidate["model"] == "SARIMA_holiday"
        and holiday_ci[0] <= 0 <= holiday_ci[1]
        and holiday_model_early_mase > plain_model_early_mase
    )
    if holiday_tie_break:
        selected_model = "SARIMA"

    selected_model_folds = folds.loc[
        folds["model"].eq(selected_model)
        & folds["training_window"].eq(selected_window),
        ["origin", "MASE"],
    ].rename(columns={"MASE": "selected_MASE"})
    paired = baseline_folds.merge(selected_model_folds, on="origin", how="inner")
    differences = (
        paired["selected_MASE"] - paired["baseline_MASE"]
    ).to_numpy(dtype=float)
    bootstrap = np.array(
        [
            rng.choice(differences, size=len(differences), replace=True).mean()
            for _ in range(2000)
        ]
    )
    ci_low, ci_high = np.quantile(bootstrap, [0.025, 0.975])
    if selected_model != "seasonal_naive" and ci_high >= 0:
        selected_model = "seasonal_naive"
        selected_model_folds = folds.loc[
            folds["model"].eq(selected_model)
            & folds["training_window"].eq(selected_window),
            ["origin", "MASE"],
        ].rename(columns={"MASE": "selected_MASE"})
        paired = baseline_folds.merge(
            selected_model_folds, on="origin", how="inner"
        )
        differences = (
            paired["selected_MASE"] - paired["baseline_MASE"]
        ).to_numpy(dtype=float)
        ci_low, ci_high = 0.0, 0.0
    selected_score = selected_rows.loc[
        selected_rows["model"].eq(selected_model)
    ].iloc[0]
    selection = {
        "primary_metric": "MASE",
        "secondary_metric": "MAE (bicycles/day)",
        "selected_training_window": selected_window,
        "best_complex_model": str(best_candidate["model"]),
        "best_complex_model_MASE": float(best_candidate["MASE"]),
        "selected_model_MASE": float(selected_score["MASE"]),
        "selected_model_MAE": float(selected_score["MAE"]),
        "seasonal_naive_MASE": float(
            selected_rows.loc[
                selected_rows["model"].eq("seasonal_naive"), "MASE"
            ].iloc[0]
        ),
        "paired_MASE_difference_ci_95": [float(ci_low), float(ci_high)],
        "selected_model": selected_model,
        "selection_rule": (
            "Require a complex model to beat seasonal naive by paired rolling-fold "
            "MASE with a 95% bootstrap interval below zero. If holiday SARIMA is not "
            "reliably better than plain SARIMA overall and also scores worse on the "
            "prior early-December windows, prefer plain SARIMA for this December forecast."
        ),
        "holiday_sarima_tie_break_applied": holiday_tie_break,
        "backtest_origins": int(folds["origin"].nunique()),
        "paired_folds": int(len(paired)),
        "sarima_holiday_ablation": {
            "comparison": "SARIMA with US holiday, adjacent-day, and Thanksgiving-window regressors minus SARIMA without calendar regressors",
            "mean_paired_MASE_difference": float(holiday_differences.mean()),
            "paired_MASE_difference_ci_95": [
                float(holiday_ci[0]),
                float(holiday_ci[1]),
            ],
            "paired_origins": int(len(sarima_paired)),
            "plain_sarima_early_december_MASE": plain_model_early_mase,
            "holiday_sarima_early_december_MASE": holiday_model_early_mase,
            "interpretation_rule": (
                "A negative difference favors calendar regressors; interval crossing "
                "zero is inconclusive."
            ),
        },
    }
    return summary, selected_model, selected_window, selection


def holiday_insight(daily: pd.DataFrame, holiday_map: dict) -> dict:
    complete = daily.loc[daily["complete"]].copy()
    complete["weekday"] = complete.index.dayofweek
    complete["holiday"] = complete.index.isin(holiday_map)
    holiday = complete.loc[complete["holiday"]]
    counts = holiday["weekday"].value_counts()
    weights = counts / counts.sum()
    controls = complete.loc[~complete["holiday"]].groupby("weekday")[
        "observed_total"
    ].mean()
    matched_control = float(sum(weights.loc[day] * controls.loc[day] for day in weights.index))
    return {
        "holiday_days": int(len(holiday)),
        "holiday_mean": float(holiday["observed_total"].mean()),
        "weekday_matched_nonholiday_mean": matched_control,
        "percent_difference": float(
            100
            * (
                holiday["observed_total"].mean() / matched_control
                - 1
            )
        ),
        "holiday_values": holiday["observed_total"].astype(float),
        "control_values": complete.loc[~complete["holiday"], "observed_total"].astype(float),
        "control_mean": matched_control,
    }


def compute_insights(
    observations: pd.DataFrame, daily: pd.DataFrame, holiday_map: dict
) -> dict:
    complete = daily.loc[daily["complete"]].copy()
    jan_nov = complete.loc[complete.index.month <= 11]
    yearly = jan_nov.groupby(jan_nov.index.year)["observed_total"].mean()
    start_year, end_year = int(yearly.index.min()), int(yearly.index.max())
    start_mean, end_mean = float(yearly.loc[start_year]), float(yearly.loc[end_year])
    yearly_growth = yearly.pct_change() * 100
    monthly = complete.groupby(complete.index.month)["observed_total"].mean()
    weekday = complete.groupby(complete.index.dayofweek)["observed_total"].mean()
    weekend = float(weekday.loc[[5, 6]].mean())
    weekdays = float(weekday.loc[:4].mean())
    hourly = observations.groupby(observations[DATE_COLUMN].dt.hour)[TOTAL_COLUMN].mean()
    holiday = holiday_insight(daily, holiday_map)
    early_december = complete.loc[
        (complete.index.month == 12) & (complete.index.day <= 7)
    ]
    early_december_by_year = early_december.groupby(early_december.index.year)[
        "observed_total"
    ].mean()
    dec_third_by_year = complete.loc[
        (complete.index.month == 12) & (complete.index.day == 3)
    ].groupby(lambda day: day.year)["observed_total"].mean()
    return {
        "yearly_jan_nov_daily_means": {
            str(k): float(v) for k, v in yearly.items()
        },
        "yearly_jan_nov_growth_percent": {
            str(k): (None if pd.isna(v) else float(v))
            for k, v in yearly_growth.items()
        },
        "trend": {
            "first_year": start_year,
            "first_year_mean": start_mean,
            "last_year": end_year,
            "last_year_mean": end_mean,
            "percent_change": float(100 * (end_mean / start_mean - 1)),
            "comparison_period": "January-November in every year",
        },
        "early_december_history": {
            "december_1_to_7_mean_by_year": {
                str(k): float(v) for k, v in early_december_by_year.items()
            },
            "december_3_actual_by_year": {
                str(k): float(v) for k, v in dec_third_by_year.items()
            },
        },
        "monthly_daily_means": {str(k): float(v) for k, v in monthly.items()},
        "seasonality": {
            "high_month": int(monthly.idxmax()),
            "high_mean": float(monthly.max()),
            "low_month": int(monthly.idxmin()),
            "low_mean": float(monthly.min()),
        },
        "weekday_means": {str(k): float(v) for k, v in weekday.items()},
        "weekday_weekend": {
            "weekday_mean": weekdays,
            "weekend_mean": weekend,
            "weekend_percent_difference": float(100 * (weekend / weekdays - 1)),
        },
        "hourly_means": {str(k): float(v) for k, v in hourly.items()},
        "hourly_pattern": {
            "peak_hour": int(hourly.idxmax()),
            "peak_mean": float(hourly.max()),
            "low_hour": int(hourly.idxmin()),
            "low_mean": float(hourly.min()),
        },
        "holiday": {
            key: value
            for key, value in holiday.items()
            if key not in {"holiday_values", "control_values"}
        },
    }


def write_insights_pdf(
    path: Path,
    data_audit: dict,
    duplicate_audit: dict,
    daily_audit: dict,
    imputation: dict,
    insights: dict,
) -> None:
    trend = insights["trend"]
    season = insights["seasonality"]
    week = insights["weekday_weekend"]
    hours = insights["hourly_pattern"]
    holiday = insights["holiday"]
    with PdfPages(path) as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.3))
        fig.suptitle("Fremont Bridge | Daily and hourly patterns", fontweight="bold")
        complete = daily_audit["complete_daily"]
        yearly = pd.Series(
            insights["yearly_jan_nov_daily_means"], dtype=float
        ).sort_index()
        axes[0, 0].bar(
            yearly.index.astype(int).astype(str),
            yearly.values,
            color=["#156082"] * (len(yearly) - 1) + ["#E97132"],
        )
        for index, value in enumerate(yearly.values):
            axes[0, 0].text(
                index,
                value + max(yearly.values) * 0.015,
                f"{value:,.0f}",
                ha="center",
                fontsize=7,
            )
        axes[0, 0].set_title(
            f"1. Jan–Nov growth | {trend['percent_change']:+.1f}% "
            f"({trend['first_year']}–{trend['last_year']})\n"
            "Same 11-month period in every year"
        )
        axes[0, 0].set_ylabel("Mean bicycles per complete day")
        monthly = pd.Series(insights["monthly_daily_means"], dtype=float)
        axes[0, 1].bar(monthly.index.astype(int), monthly.values, color="#4F9B8F")
        axes[0, 1].set_xticks(range(1, 13))
        axes[0, 1].set_xlabel("Month")
        axes[0, 1].set_ylabel("Bicycles per complete day")
        axes[0, 1].set_title(
            f"2. Season | highest: month {season['high_month']} "
            f"({season['high_mean']:,.0f}); lowest: month {season['low_month']} "
            f"({season['low_mean']:,.0f})\n"
            "Planning: use a winter-specific rather than annual average"
        )
        weekday_values = pd.Series(insights["weekday_means"], dtype=float)
        axes[1, 0].bar(
            ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            weekday_values.values,
            color=["#156082"] * 5 + ["#E97132"] * 2,
        )
        axes[1, 0].set_ylabel("Bicycles per complete day")
        axes[1, 0].set_title(
            f"3. Weekday/weekend | weekend {week['weekend_percent_difference']:+.1f}% "
            "vs weekday mean\nPlanning: preserve day-of-week structure"
        )
        hourly = pd.Series(insights["hourly_means"], dtype=float)
        axes[1, 1].plot(hourly.index.astype(int), hourly.values, marker="o", ms=3, color="#E97132")
        axes[1, 1].set_xticks(range(0, 24, 2))
        axes[1, 1].set_xlabel("Local clock hour")
        axes[1, 1].set_ylabel("Mean bicycles per recorded hour")
        axes[1, 1].set_title(
            f"4. Hourly pattern | peak {hours['peak_hour']:02d}:00 "
            f"({hours['peak_mean']:,.0f}); low {hours['low_hour']:02d}:00 "
            f"({hours['low_mean']:,.0f})\n"
            "Planning: daily totals conceal hourly demand patterns"
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11.7, 8.3))
        fig.suptitle("Fremont Bridge | Holiday pattern and data quality", fontweight="bold")
        holiday_means = [holiday["holiday_mean"], holiday["weekday_matched_nonholiday_mean"]]
        axes[0].bar(
            ["US federal\nholidays", "Non-holiday\nweekday-matched"],
            holiday_means,
            color=["#E97132", "#156082"],
        )
        axes[0].set_ylabel("Bicycles per complete day")
        axes[0].set_title(
            f"5. Holidays | {holiday['percent_difference']:+.1f}% vs weekday-matched\n"
            "Planning: holiday-week analogs can differ; descriptive, not causal"
        )
        axes[1].axis("off")
        impute = imputation[imputation["selected_strategy"]]
        alternative = imputation[
            "within_day_interpolation"
            if imputation["selected_strategy"] == "seasonal_hour"
            else "seasonal_hour"
        ]
        report_text = "\n".join(
            [
                f"Study: {data_audit['date_min'][:10]} to {data_audit['date_max'][:10]}",
                f"In-scope rows: {data_audit['in_scope_rows']:,}; "
                f"outside rows dropped at load: "
                f"{data_audit['rows_outside_scope_dropped_at_load']:,}",
                f"Complete days: {daily_audit['complete_days']:,} of "
                f"{daily_audit['calendar_days']:,}; incomplete and imputed: "
                f"{daily_audit['incomplete_days_imputed']:,}",
                f"Missing hourly slots: {data_audit['missing_hour_slots']:,}",
                f"Zero-count hours: {data_audit['zero_hour_rows']:,}",
                f"Hourly 3×IQR outliers: "
                f"{data_audit['hourly_outlier_rows_3_iqr']:,}",
                f"Selected gap fill: {imputation['selected_strategy']}",
                f"Masked-day MAE: "
                f"{impute['mean_absolute_daily_total_error']:.1f} vs "
                f"{alternative['mean_absolute_daily_total_error']:.1f} "
                "bicycles/day for alternative (160 seeded days)",
                f"Exact duplicate rows removed: "
                f"{duplicate_audit['exact_duplicate_rows_removed']:,}",
                f"Fall-back duplicate timestamp groups retained: "
                f"{duplicate_audit['fall_back_repeated_hour_groups_retained']:,}",
                f"Ambiguous duplicate rows excluded: "
                f"{duplicate_audit['ambiguous_non_dst_duplicate_rows_excluded']:,}",
                f"DST source: {len(data_audit['dst_spring_forward_days'])} spring dates; "
                f"{data_audit['dst_spring_nonexistent_hour_placeholder_rows']} null "
                f"02:00 placeholders excluded. Fall-back CSV profiles: "
                f"{len(data_audit['dst_fall_back_days'])} dates, "
                f"{sorted(set(profile['rows'] for profile in data_audit['dst_fall_back_source_profiles'].values()))} "
                f"rows/date, {sorted(set(profile['distinct_clock_hours'] for profile in data_audit['dst_fall_back_source_profiles'].values()))} "
                "distinct hour labels; no unrecorded repeated hour is imputed.",
                "Partial days are not treated as complete or scored.",
            ]
        )
        axes[1].text(0.02, 0.95, report_text, va="top", fontsize=9, linespacing=1.6)
        fig.tight_layout(rect=(0.03, 0.03, 0.97, 0.94))
        pdf.savefig(fig)
        plt.close(fig)


def write_technical_pdf(
    path: Path,
    metrics: pd.DataFrame,
    selection: dict,
    forecasts: pd.DataFrame,
    early_december_metrics: pd.DataFrame,
    early_december_by_year: pd.DataFrame,
    early_december_actuals: pd.DataFrame,
    holiday_metrics: pd.DataFrame,
    thanksgiving_note: str,
    backtest_predictions: pd.DataFrame,
    daily_audit: dict,
    hourly_forecast: pd.DataFrame,
    hourly_backtest_metrics: pd.DataFrame,
) -> None:
    with PdfPages(path) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(11.7, 8.3))
        fig.suptitle("Fremont Bridge | Forecast method and backtest", fontweight="bold")
        primary = metrics.loc[
            metrics["training_window"].eq(selection["selected_training_window"])
        ].sort_values("MASE")
        display_labels = {
            "seasonal_naive": "Naive",
            "SARIMA_holiday": "SARIMA + holiday",
        }
        labels = [display_labels.get(name, name) for name in primary["model"]]
        scores = primary["MASE"].tolist()
        colors = [
            "#156082" if name == "seasonal_naive" else "#4F9B8F"
            for name in primary["model"]
        ]
        bars = axes[0].bar(labels, scores, color=colors)
        axes[0].bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
        axes[0].set_ylabel("Rolling-fold MASE (lower is better)")
        axes[0].set_title(
            f"Non-overlapping 7-day windows | {selection['backtest_origins']} origins\n"
            "MASE below 1 means better than the seasonal-naive scale"
        )
        axes[0].tick_params(axis="x", rotation=20)
        axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=0.8)

        residuals = backtest_predictions.loc[
            backtest_predictions["model"].eq(selection["selected_model"])
            & backtest_predictions["training_window"].eq(
                selection["selected_training_window"]
            )
        ]
        if residuals.empty:
            residuals = backtest_predictions.loc[
                backtest_predictions["model"].eq("seasonal_naive")
            ]
        axes[1].boxplot(
            [
                residuals.loc[residuals["horizon"].eq(h), "actual"]
                - residuals.loc[residuals["horizon"].eq(h), "prediction"]
                for h in range(1, 8)
            ],
            tick_labels=[str(h) for h in range(1, 8)],
            showfliers=False,
        )
        axes[1].axhline(0, color="gray", linewidth=0.8)
        axes[1].set_xlabel("Forecast horizon (days)")
        axes[1].set_ylabel("Actual − forecast (bicycles)")
        axes[1].set_title("Backtest errors by horizon")
        score_text = "; ".join(
            f"{display_labels.get(row.model, row.model)} "
            f"{row.MASE:.3f}/{row.MAE:,.0f}"
            for row in primary.itertuples(index=False)
        )
        early_scores = early_december_metrics.set_index("model")
        early_line = "; ".join(
            f"{display_labels.get(model, model)} "
            f"{early_scores.loc[model, 'MASE']:.3f}/"
            f"{early_scores.loc[model, 'MAE']:,.0f}"
            for model in ("seasonal_naive", "SARIMA", "SARIMA_holiday")
            if model in early_scores.index
        )
        year_means = (
            early_december_by_year.drop_duplicates("origin")
            .set_index("origin")["actual_week_mean"]
            .sort_index()
        )
        historic_line = "; ".join(
            f"{date.year}: {value:,.0f}/day"
            for date, value in year_means.items()
        )
        dec3_actuals = early_december_actuals.loc[
            pd.to_datetime(early_december_actuals["Date"]).dt.day.eq(3)
        ]
        dec3_history = "; ".join(
            f"{pd.Timestamp(row.Date).year}: {row.observed_total:,.0f}"
            for row in dec3_actuals.itertuples(index=False)
        )
        dec3_forecast = float(
            forecasts.loc[pd.to_datetime(forecasts["Date"]).dt.day.eq(3), "forecast"].iloc[0]
        )
        holiday_tests = holiday_metrics.loc[
            holiday_metrics["training_window"].eq(selection["selected_training_window"])
            & holiday_metrics["event"].isin(
                ["all US federal holidays", "Thanksgiving day"]
            )
            & holiday_metrics["model"].isin(["SARIMA", "SARIMA_holiday"])
        ]
        holiday_lines = []
        for event in ("all US federal holidays", "Thanksgiving day"):
            event_rows = holiday_tests.loc[holiday_tests["event"].eq(event)].set_index(
                "model"
            )
            if {"SARIMA", "SARIMA_holiday"}.issubset(event_rows.index):
                holiday_lines.append(
                    f"{event}: SARIMA MAE "
                    f"{event_rows.loc['SARIMA', 'MAE']:.0f} vs holiday "
                    f"{event_rows.loc['SARIMA_holiday', 'MAE']:.0f} "
                    f"({int(event_rows.loc['SARIMA_holiday', 'scored_days'])} predictions)"
                )
        hourly_line = "; ".join(
            f"{row.model}: MAE {row.MAE:,.1f}"
            for row in hourly_backtest_metrics.itertuples(index=False)
        )
        fig.text(
            0.06,
            0.08,
            textwrap.fill(
                f"Primary metric: MASE; secondary: MAE. Selected training window: "
                f"{selection['selected_training_window']} (best pooled MASE across "
                "ETS, SARIMA, and LightGBM). Selected model: "
                f"{selection['selected_model']}. Candidate improvement 95% paired-fold "
                f"bootstrap CI (candidate − naive): "
                f"[{selection['paired_MASE_difference_ci_95'][0]:.3f}, "
                f"{selection['paired_MASE_difference_ci_95'][1]:.3f}]. "
                f"Selected-window scores (MASE/MAE bicycles): {score_text}.\n"
                f"Prior early-December actual means: {historic_line}. "
                f"Dec 3 forecast {dec3_forecast:,.0f}; prior Dec 3 actuals "
                f"(2023–25): {dec3_history}.\n"
                f"2023–25 early-Dec errors, MASE/MAE: {early_line}.\n"
                f"Holiday test: {'; '.join(holiday_lines)}. "
                f"Holiday SARIMA minus plain SARIMA paired MASE difference "
                f"{selection['sarima_holiday_ablation']['mean_paired_MASE_difference']:+.3f}, "
                f"95% CI {selection['sarima_holiday_ablation']['paired_MASE_difference_ci_95']}. "
                f"Early-Dec MASE plain/holiday "
                f"{selection['sarima_holiday_ablation']['plain_sarima_early_december_MASE']:.3f}/"
                f"{selection['sarima_holiday_ablation']['holiday_sarima_early_december_MASE']:.3f}; "
                f"selected {selection['selected_model']} for Dec.\n"
                f"Hourly-profile early-Dec backtest (MAE): {hourly_line}. "
                "Intervals use empirical rolling-backtest residual quantiles by horizon; "
                "they are approximate, not guaranteed coverage. The daily series used for "
                "training fills incomplete days causally; only complete test days score.",
                width=175,
            ),
            fontsize=7.2,
        )
        fig.tight_layout(rect=(0.03, 0.29, 0.97, 0.93))
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(11.7, 8.3))
        fig.suptitle("Fremont Bridge | 1–7 December 2026 forecast", fontweight="bold")
        daily_ax = fig.add_axes([0.07, 0.47, 0.40, 0.39])
        table_ax = fig.add_axes([0.55, 0.47, 0.39, 0.39])
        hourly_ax = fig.add_axes([0.09, 0.17, 0.84, 0.20])
        dates = pd.to_datetime(forecasts["Date"])
        daily_ax.plot(
            dates,
            forecasts["forecast"],
            marker="o",
            label=selection["selected_model"],
            color="#156082",
        )
        daily_ax.fill_between(
            dates,
            forecasts["lower_95"],
            forecasts["upper_95"],
            color="#156082",
            alpha=0.18,
            label="95% empirical interval",
        )
        daily_ax.plot(
            dates,
            forecasts["seasonal_naive"],
            linestyle="--",
            marker=".",
            label="Seasonal naive",
        )
        daily_ax.set_ylabel("Daily Total crossings")
        daily_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        daily_ax.set_title("Daily forecast and same-weekday-last-week baseline")
        daily_ax.legend()
        daily_ax.tick_params(axis="x", rotation=30)
        table_ax.axis("off")
        table_rows = [
            [
                pd.Timestamp(row.Date).strftime("%b %d"),
                f"{row.forecast:,.0f}",
                f"{row.lower_95:,.0f}–{row.upper_95:,.0f}",
                f"{row.seasonal_naive:,.0f}",
            ]
            for row in forecasts.itertuples(index=False)
        ]
        table = table_ax.table(
            cellText=table_rows,
            colLabels=["Date", "Forecast", "95% interval", "Naive"],
            loc="upper center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.7)
        table_ax.set_title("Point forecasts and uncertainty")
        hourly_times = pd.to_datetime(hourly_forecast["DateTime"])
        hourly_ax.plot(
            hourly_times,
            hourly_forecast["forecast"],
            color="#4F9B8F",
            linewidth=0.8,
        )
        hourly_ax.set_ylabel("Crossings/hour")
        hourly_ax.xaxis.set_major_locator(mdates.DayLocator())
        hourly_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        hourly_ax.set_title(
            "Hourly stretch: prior-week hourly profile scaled to each daily forecast"
        )
        fig.text(
            0.06,
            0.04,
            textwrap.fill(
                f"Thanksgiving caveat: seasonal naive copies {thanksgiving_note}. "
                "Thanksgiving 2026 falls on 26 Nov, so the analog week includes the "
                "holiday; this may depress the matching weekday (and surrounding days) "
                "relative to a typical week. No causal claim is made.\n"
                "The hourly profile uses the same hours last week; scaling reconciles "
                "daily totals but does not remove a Thanksgiving-shaped hourly profile.\n"
                f"Daily imputation: {daily_audit['imputation_strategy']}; "
                f"{daily_audit['incomplete_days_imputed']} incomplete days were imputed "
                "for training only; they are excluded from backtest scoring.",
                width=175,
            ),
            fontsize=7.2,
        )
        pdf.savefig(fig)
        plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    scoped, load_audit = load_scoped_data(INPUT_FILE)
    observations, duplicate_audit = normalize_observations(scoped)
    if observations[TOTAL_COLUMN].isna().any():
        missing_total_rows = int(observations[TOTAL_COLUMN].isna().sum())
    else:
        missing_total_rows = 0

    expected_by_day = {}
    source_day_profiles = {}
    for day in pd.date_range(START, END, freq="D"):
        day_rows = observations.loc[
            observations[DATE_COLUMN].dt.normalize().eq(day)
        ]
        hour_counts = day_rows[DATE_COLUMN].dt.hour.value_counts()
        repeated_fall_hour = is_fall_back_date(day) and hour_counts.get(1, 0) > 1
        expected_by_day[day] = pd.Series(
            expected_hours(day, repeated_fall_hour)
        ).value_counts().to_dict()
        if is_fall_back_date(day):
            source_day_profiles[day] = {
                "rows": int(len(day_rows)),
                "non_null_total_rows": int(day_rows[TOTAL_COLUMN].notna().sum()),
                "distinct_clock_hours": int(day_rows[DATE_COLUMN].dt.hour.nunique()),
                "repeated_01_rows": int(hour_counts.get(1, 0)),
                "duplicate_timestamp_groups": int(
                    day_rows[DATE_COLUMN].duplicated(keep=False).sum() / 2
                ),
            }
    missing_slots_by_day = {}
    for day, expected in expected_by_day.items():
        day_rows = observations.loc[
            observations[DATE_COLUMN].dt.normalize().eq(day)
            & observations[TOTAL_COLUMN].notna()
        ]
        actual = day_rows.groupby(day_rows[DATE_COLUMN].dt.hour).size()
        missing_slots_by_day[day] = int(
            sum(max(0, needed - int(actual.get(hour, 0))) for hour, needed in expected.items())
        )
    partial_days = [day for day, missing in missing_slots_by_day.items() if missing]
    missing_hour_slots = int(sum(missing_slots_by_day.values()))
    dst_spring_days = [
        day
        for day in pd.date_range(START, END, freq="D")
        if len(expected_hours(day)) == 23
    ]
    dst_fall_days = [
        day
        for day in pd.date_range(START, END, freq="D")
        if is_fall_back_date(day)
    ]
    dst_spring_placeholder_rows = int(
        sum(
            (
                observations[DATE_COLUMN].dt.normalize().eq(day)
                & observations[DATE_COLUMN].dt.hour.eq(2)
                & observations[TOTAL_COLUMN].isna()
            ).sum()
            for day in dst_spring_days
        )
    )
    zero_rows = int(observations[TOTAL_COLUMN].eq(0).sum())
    numeric = observations[TOTAL_COLUMN].dropna()
    q1, q3 = numeric.quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = int(((numeric < max(0, q1 - 3 * iqr)) | (numeric > q3 + 3 * iqr)).sum())
    data_audit = {
        **load_audit,
        "missing_total_rows": missing_total_rows,
        "duplicate_audit": duplicate_audit,
        "expected_local_hours": int(
            sum(sum(counts.values()) for counts in expected_by_day.values())
        ),
        "missing_hour_slots": missing_hour_slots,
        "days_with_missing_or_null_hours": len(partial_days),
        "days_with_any_zero_hour": int(
            observations.groupby(observations[DATE_COLUMN].dt.normalize())[TOTAL_COLUMN]
            .apply(lambda values: bool(values.eq(0).any()))
            .sum()
        ),
        "zero_hour_rows": zero_rows,
        "hourly_outlier_rows_3_iqr": outliers,
        "hourly_q1": float(q1),
        "hourly_q3": float(q3),
        "dst_spring_forward_days": [day.date().isoformat() for day in dst_spring_days],
        "dst_fall_back_days": [day.date().isoformat() for day in dst_fall_days],
        "dst_fall_back_source_profiles": {
            day.date().isoformat(): source_day_profiles[day]
            for day in dst_fall_days
        },
        "dst_spring_nonexistent_hour_placeholder_rows": dst_spring_placeholder_rows,
        "dst_spring_forward_missing_slots": int(
            sum(missing_slots_by_day[day] for day in dst_spring_days)
        ),
        "dst_fall_back_missing_slots": int(
            sum(missing_slots_by_day[day] for day in dst_fall_days)
        ),
        "dst_fall_back_days_with_missing_slots": [
            day.date().isoformat()
            for day in dst_fall_days
            if missing_slots_by_day[day] > 0
        ],
        "dst_note": (
            "The supplied timezone-naive CSV represents spring-forward dates with a "
            "null 02:00 placeholder and 23 non-null physical-hour readings. Fall-back "
            "dates have 24 rows, 24 distinct clock labels, and one 01:00 row; no second "
            "01:00 row is present to count. Completeness follows the recorded CSV "
            "convention and does not invent an unrecorded repeated-hour slot."
        ),
    }

    imputation = compare_imputation_methods(observations)
    daily, daily_audit = build_daily_data(
        observations, imputation["selected_strategy"]
    )
    daily_audit["imputation_comparison"] = imputation
    daily_audit["complete_daily"] = daily.loc[daily["complete"]].copy()
    # Keep report-only observations out of the serialized audit.
    holiday_map = build_calendar(range(2023, 2027))
    insights = compute_insights(observations, daily, holiday_map)
    predictions, folds = run_backtests(daily, holiday_map)
    metrics, selected_model, selected_window, selection = evaluate_models(
        predictions, folds
    )
    early_december, early_metrics, early_by_year, holiday_metrics = (
        summarize_backtests(predictions, selected_window)
    )

    final_cutoff = END
    final_train = select_training_series(daily, final_cutoff, selected_window)
    forecast_dates = pd.date_range(FORECAST_START, periods=7)
    point_forecast = fit_predict(
        selected_model, final_train, forecast_dates, holiday_map
    )
    naive_forecast = fit_predict(
        "seasonal_naive", final_train, forecast_dates, holiday_map
    )
    interval_source = predictions.loc[
        predictions["model"].eq(selected_model)
        & predictions["training_window"].eq(selected_window)
    ]
    if interval_source.empty:
        interval_source = predictions.loc[
            predictions["model"].eq("seasonal_naive")
        ]
    lower, upper = [], []
    for horizon, prediction in enumerate(point_forecast, start=1):
        errors = (
            interval_source.loc[interval_source["horizon"].eq(horizon), "actual"]
            - interval_source.loc[
                interval_source["horizon"].eq(horizon), "prediction"
            ]
        ).to_numpy(dtype=float)
        if len(errors) < 20:
            errors = (
                interval_source["actual"].to_numpy(dtype=float)
                - interval_source["prediction"].to_numpy(dtype=float)
            )
        lower.append(max(0.0, float(prediction + np.quantile(errors, 0.025))))
        upper.append(max(0.0, float(prediction + np.quantile(errors, 0.975))))
    forecast_frame = pd.DataFrame(
        {
            "Date": forecast_dates.date.astype(str),
            "forecast": point_forecast,
            "lower_95": lower,
            "upper_95": upper,
            "seasonal_naive": naive_forecast,
            "selected_model": selected_model,
            "training_window": selected_window,
        }
    )
    forecast_frame.to_csv(ROOT / "forecasts.csv", index=False, float_format="%.2f")

    hourly = observations.set_index(DATE_COLUMN)[TOTAL_COLUMN].astype(float).sort_index()
    hourly_daily_targets = pd.Series(point_forecast, index=forecast_dates)
    hourly_forecast = hourly_profile_forecast(
        hourly, hourly_daily_targets, forecast_dates, final_cutoff
    )
    hourly_forecast.to_csv(
        ROOT / "hourly_forecast.csv", index=False, float_format="%.2f"
    )
    hourly_backtest = evaluate_hourly_profile_backtest(
        hourly, predictions, selected_model, selected_window
    )
    hourly_backtest_metrics = summarize_hourly_backtest(hourly_backtest)

    thanksgiving_dates = [
        pd.Timestamp(day)
        for day, name in holiday_map.items()
        if "Thanksgiving" in name and day.year == 2026
    ]
    thanksgiving = thanksgiving_dates[0]
    naive_analog_dates = forecast_dates - pd.Timedelta(days=7)
    thanksgiving_note = ", ".join(
        f"{day.strftime('%b %d')} ({daily.loc[day, 'Total']:,.0f})"
        for day in naive_analog_dates
        if day.normalize() == thanksgiving.normalize()
    )
    if not thanksgiving_note:
        thanksgiving_note = (
            "the prior week (24–30 Nov, "
            + ", ".join(f"{value:,.0f}" for value in naive_forecast)
            + " daily analog values)"
        )

    daily_report = {
        "complete_daily": daily.loc[daily["complete"]].copy(),
        "complete_days": daily_audit["complete_days"],
        "calendar_days": daily_audit["calendar_days"],
        "incomplete_days_imputed": daily_audit["incomplete_days_imputed"],
        "imputation_strategy": daily_audit["imputation_strategy"],
    }
    early_actuals = (
        daily.loc[
            daily["complete"]
            & (daily.index.month == 12)
            & (daily.index.day <= 7)
            & (daily.index.year.isin([2023, 2024, 2025])),
            ["observed_total"],
        ]
        .rename_axis("Date")
        .reset_index()
    )
    dec3_forecast = float(
        forecast_frame.loc[
            pd.to_datetime(forecast_frame["Date"]).dt.day.eq(3), "forecast"
        ].iloc[0]
    )
    dec3_history = early_actuals.loc[
        pd.to_datetime(early_actuals["Date"]).dt.day.eq(3)
    ]
    write_insights_pdf(
        OUTPUT_DIR / "insights_report.pdf",
        data_audit,
        duplicate_audit,
        daily_report,
        imputation,
        insights,
    )
    write_technical_pdf(
        OUTPUT_DIR / "technical_report.pdf",
        metrics,
        selection,
        forecast_frame,
        early_metrics,
        early_by_year,
        early_actuals,
        holiday_metrics,
        thanksgiving_note,
        predictions,
        daily_report,
        hourly_forecast,
        hourly_backtest_metrics,
    )

    metrics.to_csv(RESULTS_DIR / "model_metrics.csv", index=False, float_format="%.4f")
    folds.to_csv(RESULTS_DIR / "backtest_folds.csv", index=False, float_format="%.4f")
    predictions.to_csv(
        RESULTS_DIR / "backtest_predictions.csv", index=False, float_format="%.4f"
    )
    early_december.to_csv(
        RESULTS_DIR / "early_december_backtest.csv",
        index=False,
        float_format="%.4f",
    )
    early_metrics.to_csv(
        RESULTS_DIR / "early_december_model_metrics.csv",
        index=False,
        float_format="%.4f",
    )
    early_by_year.to_csv(
        RESULTS_DIR / "early_december_by_year.csv",
        index=False,
        float_format="%.4f",
    )
    early_actuals.to_csv(
        RESULTS_DIR / "early_december_actuals.csv",
        index=False,
        float_format="%.2f",
    )
    holiday_metrics.to_csv(
        RESULTS_DIR / "holiday_backtest_metrics.csv",
        index=False,
        float_format="%.4f",
    )
    hourly_backtest.to_csv(
        RESULTS_DIR / "hourly_backtest_predictions.csv",
        index=False,
        float_format="%.4f",
    )
    hourly_backtest_metrics.to_csv(
        RESULTS_DIR / "hourly_backtest_metrics.csv",
        index=False,
        float_format="%.4f",
    )
    audit_output = {
        "data": data_audit,
        "daily": {key: value for key, value in daily_audit.items() if key != "complete_daily"},
        "imputation_comparison": imputation,
        "insights": insights,
        "selection": selection,
        "forecasts": forecast_frame.to_dict(orient="records"),
        "thanksgiving_analog_note": thanksgiving_note,
        "december_3_explanation": {
            "forecast": dec3_forecast,
            "selected_model": selected_model,
            "training_window": selected_window,
            "training_start": final_train.index.min().date().isoformat(),
            "training_end": final_train.index.max().date().isoformat(),
            "model_specification": (
                "SARIMAX(1,0,1)x(0,1,1,7), direct 7-day model forecast"
                if selected_model == "SARIMA"
                else (
                    "SARIMAX(1,0,1)x(0,1,1,7) with calendar exogenous features"
                    if selected_model == "SARIMA_holiday"
                    else selected_model
                )
            ),
            "manual_adjustment": False,
            "seasonal_naive_analog": float(naive_forecast[2]),
            "historical_december_3_actuals": [
                {
                    "year": int(pd.Timestamp(row.Date).year),
                    "actual": float(row.observed_total),
                }
                for row in dec3_history.itertuples(index=False)
            ],
            "historical_december_3_actual_mean": float(
                dec3_history["observed_total"].mean()
            ),
            "historical_december_1_to_7_means": insights[
                "early_december_history"
            ]["december_1_to_7_mean_by_year"],
        },
        "early_december_backtest_metrics": early_metrics.to_dict(orient="records"),
        "early_december_backtest_by_year": early_by_year.to_dict(orient="records"),
        "early_december_actuals": early_actuals.to_dict(orient="records"),
        "holiday_backtest_metrics": holiday_metrics.to_dict(orient="records"),
        "hourly_forecast": {
            "rows": int(len(hourly_forecast)),
            "daily_total_reconciliation_max_abs_error": float(
                (
                    hourly_forecast.groupby("Date")["forecast"].sum().to_numpy()
                    - point_forecast
                ).__abs__().max()
            ),
            "hourly_backtest_metrics": hourly_backtest_metrics.to_dict(
                orient="records"
            ),
        },
    }
    (RESULTS_DIR / "analysis_summary.json").write_text(
        json.dumps(audit_output, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(audit_output, indent=2, default=str))
    print(f"Reports: {OUTPUT_DIR}")
    print(f"Forecast CSV: {ROOT / 'forecasts.csv'}")
    print(f"Hourly forecast CSV: {ROOT / 'hourly_forecast.csv'}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
