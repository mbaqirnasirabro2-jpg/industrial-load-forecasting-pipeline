from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_forecast_plots(
    timestamps: pd.Series,
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    baseline_mae: float,
    model_mae: float,
    output_dir: Path,
) -> list[Path]:
    """Save actual-vs-predicted load curve and baseline vs model MAE chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    ts = pd.to_datetime(timestamps)

    # 1. Actual vs Forecast curve (last 7 days / 168 hours for clear visual inspection)
    window = min(168, len(y_true_arr))
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    ax.plot(ts.iloc[-window:], y_true_arr[-window:], label="Actual Load (kW)", linewidth=2)
    ax.plot(ts.iloc[-window:], y_pred_arr[-window:], label="Forecast Load (kW)", linewidth=1.8, linestyle="--")
    ax.set_title("Industrial Load Forecast vs Actual (Last 7 Days of Holdout)")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Load (kW)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    actual_vs_pred_path = output_dir / "actual_vs_forecast.png"
    fig.savefig(actual_vs_pred_path)
    plt.close(fig)
    saved_paths.append(actual_vs_pred_path)

    # 2. Baseline vs Model MAE comparison
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    labels = ["24h Persistence\nBaseline", "HistGradientBoosting\nModel"]
    values = [baseline_mae, model_mae]
    bars = ax.bar(labels, values, width=0.45)
    ax.set_title("Holdout MAE Comparison (Lower is Better)")
    ax.set_ylabel("MAE (kW)")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()

    mae_chart_path = output_dir / "model_comparison_mae.png"
    fig.savefig(mae_chart_path)
    plt.close(fig)
    saved_paths.append(mae_chart_path)

    return saved_paths