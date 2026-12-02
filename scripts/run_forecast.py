from __future__ import annotations
from src.plots import save_forecast_plots
from pathlib import Path
import sys
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluate import compute_regression_metrics
from src.features import build_features, generate_synthetic_load_data
from src.pipeline import build_load_forecast_pipeline, evaluate_cv


def main() -> None:
    config_path = ROOT_DIR / "config.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_df = generate_synthetic_load_data(
        n_days=cfg["data"]["n_days"],
        seed=cfg["data"]["random_seed"],
    )
    feat_df = build_features(
        raw_df,
        target_col="load_kw",
        lags=cfg["features"]["lags"],
        rolling_windows=cfg["features"]["rolling_windows"],
    )

    test_rows = cfg["data"]["test_days"] * 24
    train_df = feat_df.iloc[:-test_rows].copy()
    test_df = feat_df.iloc[-test_rows:].copy()

    categorical_cols = ["hour", "day_of_week", "is_weekend", "is_peak_tariff_window"]
    ignore_cols = {"timestamp", "load_kw"}
    numeric_cols = [c for c in feat_df.columns if c not in ignore_cols and c not in categorical_cols]
    feature_cols = numeric_cols + categorical_cols

    X_train, y_train = train_df[feature_cols], train_df["load_kw"]
    X_test, y_test = test_df[feature_cols], test_df["load_kw"]

    pipeline = build_load_forecast_pipeline(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        max_iter=cfg["model"]["max_iter"],
        learning_rate=cfg["model"]["learning_rate"],
        max_leaf_nodes=cfg["model"]["max_leaf_nodes"],
        min_samples_leaf=cfg["model"]["min_samples_leaf"],
        random_state=cfg["model"]["random_state"],
    )

    cv_mae = evaluate_cv(pipeline, X_train, y_train, n_splits=cfg["model"]["n_splits"])
    pipeline.fit(X_train, y_train)
    test_preds = pipeline.predict(X_test)

    # Naive 24-hour persistence baseline
    baseline_metrics = compute_regression_metrics(y_test, test_df["lag_24"])
    model_metrics = compute_regression_metrics(y_test, test_preds)

    mae_improvement_pct = round(
        ((baseline_metrics["mae"] - model_metrics["mae"]) / baseline_metrics["mae"]) * 100.0,
        2,
    )

    print(f"CV MAE (TimeSeriesSplit): {cv_mae:.2f} kW")
    print(f"Baseline (lag_24) Metrics: {baseline_metrics}")
    print(f"Model Metrics:             {model_metrics}")
    print(f"Test MAE Reduction:        {mae_improvement_pct}%")
    
    plot_paths = save_forecast_plots(
        timestamps=test_df["timestamp"],
        y_true=y_test,
        y_pred=test_preds,
        baseline_mae=baseline_metrics["mae"],
        model_mae=model_metrics["mae"],
        output_dir=ROOT_DIR / "outputs",
    )
    print("Saved plots:", [str(p.relative_to(ROOT_DIR)) for p in plot_paths])


if __name__ == "__main__":
    main()