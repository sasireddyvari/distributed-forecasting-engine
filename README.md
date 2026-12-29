# Distributed Forecasting Engine

A deterministic-first forecasting engine for multiple time series, with rolling-origin backtesting, adaptive model selection, weighted ensembles, holdout evaluation and parallel execution. Integrate statistical, machine-learning and foundation models through one forecasting contract.

## Architecture

```mermaid
flowchart TD
    A[Series portfolio] --> B[Local process pool or Ray tasks]
    B --> C[Rolling training and validation windows]
    C --> D[PyCaret regression / time series / custom candidates]
    D --> E[MAE, WAPE, MAPE, RMSE and bias]
    E --> F[Select or blend per series]
    F --> G[Independent final holdout evaluation]
    G --> H[Refit on full history and forecast]
    H --> I[Residual bands and bottom-up aggregation]
    H --> J[Optional MLflow logging]
```

## Implemented capabilities

- Designed a common model interface with seasonal naive, last-value and drift baselines.
- Implemented rolling-origin backtesting, per-series model selection and inverse-MAE weighting of near-tied candidates.
- Separated model-selection windows from the final holdout to prevent selection on the evaluation period.
- Developed parallel execution using local processes and optional Ray task dispatch.
- Integrated statistical and boosting adapters for Holt-Winters exponential smoothing, ARIMA, Prophet, LightGBM and XGBoost.
- Added adapters for preloaded Chronos-2 and TimesFM 2.5 models, residual-based uncertainty bands, bottom-up point forecast reconciliation and optional MLflow logging.
- Integrated dynamic discovery of PyCaret regression and time-series model registries, recursive lag forecasting and per-model failure reporting.
- Established automated tests and a reproducible synthetic benchmark.

## Advantages and trade-offs

| Design | Benefit |
| --- | --- |
| Per-series backtesting | Select models for the observed series rather than assuming one universal winner |
| Separate holdout | Evaluate selected weights on observations not used for selection |
| Deterministic baselines | Run the core engine without an LLM, GPU or external runtime dependencies |
| Pluggable models | Compare statistical, boosting and foundation models on the same windows |
| Local processes or Ray tasks | Execute independent series in parallel |

WAPE uses the sum of absolute actual values; it is undefined for all-zero targets. MAPE excludes zero actuals. Bias is mean forecast minus actual. All model candidates are evaluated on the same windows; the core engine raises on failed candidates by default. The AutoML path records validation failures and ranks only candidates that completed every selection fold. A selected-model failure during holdout or final fitting raises an error.

## Installation and usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,classical]'
python -m pytest -q
python -m examples.benchmark
```

```python
from forecast_engine import Config, SeasonalNaive, drift, naive, forecast_many

series = {'site-1': [100 + (t % 7) * 5 for t in range(84)]}
models = {'naive': naive, 'drift': drift, 'seasonal': SeasonalNaive(7)}
results = forecast_many(series, models, Config(horizon=7), workers=1)
print(results['site-1'].weights, results['site-1'].point)
```

For local multi-process execution, use `workers=2` or higher from a guarded script entry point (`if __name__ == '__main__':`). For Ray, install `.[ray]`, initialize Ray explicitly with the intended cluster configuration, then pass `backend='ray', workers=4`. Use serializable model configurations; the worker count limits outstanding Ray tasks. Live Ray cluster execution requires a configured environment.

## PyCaret AutoML — regression and time series

Use Python 3.11 in a dedicated environment for the pinned PyCaret 3.3.2 API and its dependencies:

```bash
python3.11 -m venv .venv-automl
source .venv-automl/bin/activate
pip install -e '.[dev,pycaret]'
```

```python
from forecast_engine import Config
from forecast_engine.automl import AutoMLConfig, forecast_many_pycaret

series = {'site-1': [100 + i * 0.5 + (i % 7) * 3 for i in range(120)]}
results = forecast_many_pycaret(
    series, Config(horizon=7, min_train=56),
    AutoMLConfig(lags=7, seasonal_period=7), workers=1,
)
result = results['site-1']
print(sorted(result.validation.items(), key=lambda item: item[1]['mae']))
print(result.failures, result.weights, result.holdout, result.point)
```

The default registry is **all eligible model IDs returned by `models()`** from both PyCaret experiments on the earliest training window. No fixed shortlist or turbo filter is applied. Regression candidates use lag features and recursive prediction; time-series candidates forecast directly. Each candidate is fitted on the full available training prefix using `create_model(cross_validation=False)` and `finalize_model`. The engine performs the outer rolling backtests and keeps the final holdout independent. Registry eligibility depends on installed libraries and training data. To include PyCaret's optional estimator dependencies (such as XGBoost, CatBoost and other supported models), install `pip install -e '.[dev,pycaret,pycaret-models]'` in the dedicated Python 3.11 environment. This expanded catalog is discovered automatically without changing source code. Candidate names are namespaced (for example, `regression:lr` and `time_series:naive`). Configure explicit `include` or `exclude` tuples only when required.

The engine shares setup per module and origin, logs validation failures in `Forecast.failures`, and compares successful candidates using the same windows. Naive, drift and seasonal baselines remain available; pass `extra_models` for additional adapters such as Chronos-2 and TimesFM. Use local processes or Ray for independent series, with serializable extra model configurations and controlled worker counts. Full-catalog training can be expensive; there is no hard per-model time budget. The PyCaret CI job uses two representative models for a bounded smoke test, not an exhaustive full-catalog run.

- [PyCaret regression API](https://pycaret.readthedocs.io/en/stable/api/regression.html)
- [PyCaret time-series API](https://pycaret.readthedocs.io/en/stable/api/time_series.html)

## Model integrations

Import `ETS`, `ARIMA` and `LagBoost` from `forecast_engine.adapters` after installing the classical extras. `ProphetDaily` requires `.[prophet]` and uses a synthetic daily index for equally spaced daily values; real calendar covariates and holidays are not modeled. `LagBoost('lightgbm')` and `LagBoost('xgboost')` train on historical lag features and recursively generate forecasts.

The foundation adapters accept operator-loaded models; they do not download weights automatically. Run these in a single process initially to avoid duplicating GPU model memory.

```python
from chronos import Chronos2Pipeline
from forecast_engine.adapters import Chronos2

pipeline = Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map='cpu')
models['chronos2'] = Chronos2(pipeline)
```

For TimesFM 2.5, load `TimesFM_2p5_200M_torch` and compile with a `ForecastConfig` matching the context and horizon; wrap it in `TimesFM25(model)`. Install the model-specific packages independently and validate the API versions against the upstream documentation:

- [Chronos-2 API](https://amazon-science.github.io/chronos-forecasting/latest/chronos-2/api-pipeline/)
- [TimesFM](https://github.com/google-research/timesfm)
- [Ray tasks](https://docs.ray.io/en/latest/ray-core/tasks.html)

For tracking, install `.[tracking]`, configure an approved MLflow tracking destination and call `log_mlflow(series_id, result)` from `forecast_engine.adapters`. It logs the selected weights, holdout metrics and forecast vectors. Do not log sensitive series to an unauthorized destination.

## Testing and benchmarks

The synthetic benchmark compares last-value forecasting with adaptive selection over 60 regular trend and weekly seasonal series. It compares serial and two-process outputs for exact equality and evaluates the final seven observations separately from model selection. Example local results: mean per-series holdout WAPE 0.00% adaptive versus 6.64% naive. The synthetic patterns are intentionally simple; these are not production accuracy or scaling guarantees. Process overhead can exceed the cost of these small tasks.

The test suite covers data validation, model selection, holdout separation, ensemble weights, reconciliation, multiprocessing, actual statistical and boosting forecasts, mocked foundation adapter contracts and mocked Ray dispatch. CI installs the classical model extras; a separate Python 3.11 job exercises the PyCaret integration.

## Repository structure

- `forecast_engine/core.py` — metrics, models, backtesting, ensembles, parallel execution and aggregation.
- `forecast_engine/automl.py` — dynamic PyCaret discovery, lag regression and native time-series integration.
- `forecast_engine/adapters.py` — optional model and tracking integrations.
- `examples/benchmark.py` — synthetic forecasting benchmark.
- `tests/` — automated regression tests.
- `.github/workflows/ci.yml` — Python 3.11–3.13 test matrix.

## Technical constraints

Inputs must be finite, equally spaced univariate observations in chronological order. Use sufficient history for every candidate. The engine does not impute missing values or enforce nonnegative forecasts. Residual bands are empirical symmetric error bands from selection folds, not calibrated prediction intervals or guaranteed coverage. Bottom-up reconciliation sums leaf point forecasts only. Ray cluster execution, live foundation inference, Prophet and MLflow are optional integrations requiring target-environment validation. Foundation models must be preloaded and are not recommended for the process pool without a dedicated worker lifecycle and resource allocation. The local benchmark measures small synthetic workloads, not distributed cluster throughput.
