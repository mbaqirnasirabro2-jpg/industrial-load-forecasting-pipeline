from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_load_data(
    n_days: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic hourly industrial load data (kW) with daily & weekly cycles."""
    rng = np.random.default_rng(seed)
    periods = n_days * 24
    timestamps = pd.date_range("2026-01-01", periods=periods, freq="h")

    hour = timestamps.hour.to_numpy()
    day_of_week = timestamps.dayofweek.to_numpy()
    day_index = np.arange(periods) / 24.0

    # Base shift load + morning/evening industrial peaks + weekday vs weekend effect
    base_load = 420.0 + 0.35 * day_index
    daily_profile = 140.0 * np.exp(-0.5 * ((hour - 11) / 3.2) ** 2) + 95.0 * np.exp(
        -0.5 * ((hour - 20) / 2.5) ** 2
    )
    weekend_factor = np.where(day_of_week >= 5, 0.72, 1.0)
    weather_swing = 25.0 * np.sin(2 * np.pi * day_index / 14.0)
    noise = rng.normal(0.0, 18.0, size=periods)

    load_kw = np.maximum(80.0, (base_load + daily_profile + weather_swing) * weekend_factor + noise)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "load_kw": np.round(load_kw, 2),
            "ambient_temp_c": np.round(24.0 + 7.0 * np.sin(2 * np.pi * (hour - 9) / 24.0) + rng.normal(0, 1.5, periods), 1),
        }
    )
    return df


def build_features(
    df: pd.DataFrame,
    target_col: str = "load_kw",
    lags: list[int] | None = None,
    rolling_windows: list[int] | None = None,
) -> pd.DataFrame:
    """Create strictly past-only lag, rolling, and calendar features to prevent data leakage."""
    if lags is None:
        lags = [1, 24, 168]
    if rolling_windows is None:
        rolling_windows = [24, 168]

    out = df.sort_values("timestamp").reset_index(drop=True).copy()

    out["hour"] = out["timestamp"].dt.hour
    out["day_of_week"] = out["timestamp"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_peak_tariff_window"] = out["hour"].between(18, 22).astype(int)

    for lag in lags:
        out[f"lag_{lag}"] = out[target_col].shift(lag)

    # Shift target by 1 step before rolling so current/future values never leak
    shifted_target = out[target_col].shift(1)
    for win in rolling_windows:
        out[f"roll_mean_{win}"] = shifted_target.rolling(win, min_periods=win).mean()
        out[f"roll_std_{win}"] = shifted_target.rolling(win, min_periods=win).std()

    out = out.dropna().reset_index(drop=True)
    return out