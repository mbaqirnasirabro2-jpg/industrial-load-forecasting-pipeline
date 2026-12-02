# Industrial Load Forecasting Pipeline

A modular, leakage-safe Python and Scikit-Learn pipeline for short-horizon electrical load forecasting (`kW`), built to benchmark `HistGradientBoostingRegressor` against a 24-hour persistence baseline using expanding `TimeSeriesSplit` cross-validation.

## Key Engineering Choices
- **Leakage Prevention:** Lagged load values and rolling statistics are computed strictly from past observations (`shift(1)` prior to rolling windows), and train/test splitting is chronological.
- **Validation:** Uses `TimeSeriesSplit` during training and evaluates final holdout performance using MAE, RMSE, and MAPE.
- **Configuration Driven:** Data generation, feature windows, and model hyperparameters live in `config.yaml`.

## Quick Start (PowerShell)
```powershell
git clone [https://github.com/mbaqirnasirabro2-jpg/industrial-load-forecasting-pipeline.git](https://github.com/mbaqirnasirabro2-jpg/industrial-load-forecasting-pipeline.git)
cd industrial-load-forecasting-pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python .\scripts\run_forecast.py