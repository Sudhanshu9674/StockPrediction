"""Shared Prophet forecasting helpers with conservative model selection."""
import warnings

import numpy as np
import pandas as pd

PROPHET_CANDIDATE_CONFIGS = (
    {
        "name": "baseline",
        "params": {"daily_seasonality": False, "weekly_seasonality": True},
    },
    {
        "name": "tuned_add",
        "params": {
            "daily_seasonality": False,
            "weekly_seasonality": True,
            "yearly_seasonality": True,
            "changepoint_prior_scale": 0.05,
        },
    },
    {
        "name": "tuned_mult",
        "params": {
            "daily_seasonality": False,
            "weekly_seasonality": True,
            "yearly_seasonality": True,
            "changepoint_prior_scale": 0.15,
            "seasonality_mode": "multiplicative",
        },
    },
)


def prepare_prophet_frame(series: pd.Series) -> pd.DataFrame:
    clean = series.dropna().copy()
    if getattr(clean.index, "tz", None) is not None:
        clean.index = clean.index.tz_localize(None)
    df_p = clean.reset_index()
    df_p.columns = ["ds", "y"]
    df_p["ds"] = pd.to_datetime(df_p["ds"]).dt.tz_localize(None)
    return df_p


def prepare_prophet_training_series(series: pd.Series, max_years: int = 5) -> dict:
    clean = series.dropna().copy()
    if getattr(clean.index, "tz", None) is not None:
        clean.index = clean.index.tz_localize(None)

    if clean.empty:
        return {
            "series": clean,
            "window_label": "No History",
            "points_used": 0,
            "used_all_available": True,
        }

    cutoff = clean.index.max() - pd.DateOffset(years=max_years)
    trimmed = clean[clean.index >= cutoff].copy()
    if trimmed.empty:
        trimmed = clean.copy()

    used_all_available = len(trimmed) == len(clean)
    window_label = "All Available History" if used_all_available else f"Last {max_years} Years"
    return {
        "series": trimmed,
        "window_label": window_label,
        "points_used": int(len(trimmed)),
        "used_all_available": used_all_available,
    }


def _mape_series(actual: pd.Series, forecast: pd.Series) -> float:
    common = actual.index.intersection(forecast.index)
    if len(common) == 0:
        return float("inf")
    a = actual.loc[common].to_numpy(dtype=float)
    f = forecast.loc[common].to_numpy(dtype=float)
    mask = np.isfinite(a) & np.isfinite(f) & (a != 0)
    if not mask.any():
        return float("inf")
    return float(np.mean(np.abs((a[mask] - f[mask]) / a[mask])) * 100)


def _fit_prophet(series: pd.Series, periods: int, freq: str, config: dict):
    from prophet import Prophet

    df_p = prepare_prophet_frame(series)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Prophet(**config)
        model.fit(df_p)
        forecast_all = model.predict(model.make_future_dataframe(periods=periods, freq=freq))

    last_date = df_p["ds"].iloc[-1]
    forecast_future = forecast_all[forecast_all["ds"] > last_date].head(periods).copy()
    return df_p, forecast_all, forecast_future


def _pct_change(start: float, end: float) -> float:
    if not np.isfinite(start) or not np.isfinite(end) or start == 0:
        return 0.0
    return float((end - start) / start * 100.0)


def _classify_direction(change_pct: float, threshold_pct: float) -> str:
    if not np.isfinite(change_pct):
        return "sideways"
    if change_pct >= threshold_pct:
        return "up"
    if change_pct <= -threshold_pct:
        return "down"
    return "sideways"


def summarize_prophet_outlook(
    history_frame: pd.DataFrame,
    forecast_future: pd.DataFrame,
    lookback_points: int = 60,
    threshold_pct: float = 2.0,
) -> dict:
    history = history_frame[["ds", "y"]].dropna().copy()
    future = forecast_future[["ds", "yhat"]].dropna().copy()

    if len(history) < 2 or future.empty:
        return {
            "label": "Sideways",
            "history_direction": "sideways",
            "forecast_direction": "sideways",
            "history_return_pct": 0.0,
            "forecast_return_pct": 0.0,
            "summary": "Not enough data to classify the Prophet outlook.",
            "lookback_points_used": 0,
        }

    history_window = history.tail(max(2, int(lookback_points)))
    current_price = float(history["y"].iloc[-1])
    history_return_pct = _pct_change(float(history_window["y"].iloc[0]), current_price)
    forecast_return_pct = _pct_change(current_price, float(future["yhat"].iloc[-1]))

    history_direction = _classify_direction(history_return_pct, threshold_pct)
    forecast_direction = _classify_direction(forecast_return_pct, threshold_pct)

    if forecast_direction == "sideways":
        label = "Sideways"
    elif history_direction == forecast_direction:
        label = "Continuing Up" if forecast_direction == "up" else "Continuing Down"
    elif history_direction == "sideways":
        label = "Uptrend" if forecast_direction == "up" else "Downtrend"
    else:
        label = "Reversing Up" if forecast_direction == "up" else "Reversing Down"

    summary = (
        f"Recent {len(history_window)}-session history was {history_direction} "
        f"({history_return_pct:+.1f}%). Prophet projects {forecast_return_pct:+.1f}% "
        f"from the current price, suggesting {label.lower()}."
    )

    return {
        "label": label,
        "history_direction": history_direction,
        "forecast_direction": forecast_direction,
        "history_return_pct": history_return_pct,
        "forecast_return_pct": forecast_return_pct,
        "summary": summary,
        "lookback_points_used": len(history_window),
    }


def select_prophet_config(
    series: pd.Series,
    validation_days: int = 20,
    minimum_history: int = 120,
    min_improvement: float = 0.0,
    candidate_configs=None,
) -> dict:
    configs = tuple(candidate_configs or PROPHET_CANDIDATE_CONFIGS)
    baseline = configs[0]
    clean = series.dropna()

    if len(clean) < minimum_history or len(clean) <= validation_days:
        return baseline

    core = clean.iloc[:-validation_days]
    valid = clean.iloc[-validation_days:]
    baseline_score = float("inf")
    best_score = float("inf")
    best_config = baseline

    for candidate in configs:
        try:
            _, _, fc_future = _fit_prophet(core, len(valid), "B", candidate["params"])
            pred = pd.Series(
                fc_future["yhat"].to_numpy(dtype=float),
                index=pd.DatetimeIndex(fc_future["ds"].to_numpy()),
            )
            score = _mape_series(valid, pred)
        except Exception:
            continue

        if candidate["name"] == baseline["name"]:
            baseline_score = score
        if score < best_score:
            best_score = score
            best_config = candidate

    if not np.isfinite(best_score):
        return baseline
    if not np.isfinite(baseline_score):
        return best_config
    if best_config["name"] != baseline["name"] and best_score + min_improvement < baseline_score:
        return best_config
    return baseline


def run_prophet_forecast(
    series: pd.Series,
    periods: int,
    freq: str = "B",
    validation_days: int = 20,
    minimum_history: int = 120,
    min_improvement: float = 0.0,
    candidate_configs=None,
) -> dict:
    configs = tuple(candidate_configs or PROPHET_CANDIDATE_CONFIGS)
    baseline = configs[0]
    selected = select_prophet_config(
        series,
        validation_days=validation_days,
        minimum_history=minimum_history,
        min_improvement=min_improvement,
        candidate_configs=configs,
    )

    try:
        history_frame, forecast_all, forecast_future = _fit_prophet(
            series, periods, freq, selected["params"]
        )
    except Exception:
        if selected["name"] == baseline["name"]:
            raise
        history_frame, forecast_all, forecast_future = _fit_prophet(
            series, periods, freq, baseline["params"]
        )
        selected = baseline

    return {
        "history_frame": history_frame,
        "forecast_all": forecast_all,
        "forecast_future": forecast_future,
        "selected_config_name": selected["name"],
        "selected_config": selected["params"],
    }
