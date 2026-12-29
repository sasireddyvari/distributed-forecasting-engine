from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from math import ceil, isfinite, sqrt
from multiprocessing import get_context
from statistics import mean
from typing import Callable


Model = Callable[[tuple[float, ...], int], list[float]]


def metrics(actual, predicted):
    a, p = tuple(actual), tuple(predicted)
    if not a or len(a) != len(p) or not all(map(isfinite, a + p)):
        raise ValueError('Expected equally sized, finite, nonempty vectors')
    errors = [y - x for x, y in zip(a, p)]
    absolute = [abs(e) for e in errors]
    denominator = sum(map(abs, a))
    percentage = [abs(e / x) for x, e in zip(a, errors) if x != 0]
    return {'mae': mean(absolute), 'rmse': sqrt(mean(e * e for e in errors)),
            'wape': 100 * sum(absolute) / denominator if denominator else None,
            'mape': 100 * mean(percentage) if percentage else None,
            'bias': mean(errors)}


def naive(history, horizon):
    return [history[-1]] * horizon


def drift(history, horizon):
    slope = (history[-1] - history[0]) / (len(history) - 1)
    return [history[-1] + slope * i for i in range(1, horizon + 1)]


@dataclass(frozen=True)
class SeasonalNaive:
    period: int = 7

    def __call__(self, history, horizon):
        if not 1 <= self.period <= len(history):
            raise ValueError('Invalid seasonal period')
        return [history[-self.period + i % self.period] for i in range(horizon)]


@dataclass(frozen=True)
class Config:
    horizon: int = 7
    folds: int = 3
    min_train: int = 28
    ensemble_tolerance: float = 0.05
    coverage: float = 0.9

    def __post_init__(self):
        if min(self.horizon, self.folds) < 1 or self.min_train < 2:
            raise ValueError('Invalid backtest window')
        if not 0 <= self.ensemble_tolerance <= 1 or not 0 < self.coverage < 1:
            raise ValueError('Invalid ensemble tolerance or coverage')


@dataclass(frozen=True)
class Forecast:
    weights: dict[str, float]
    validation: dict[str, dict]
    holdout: dict
    baseline: dict
    point: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    failures: dict[str, str] = field(default_factory=dict)


def _predict(model, history, horizon):
    result = tuple(float(x) for x in model(history, horizon))
    if len(result) != horizon or not all(map(isfinite, result)):
        raise ValueError('Model returned invalid forecasts')
    return result


def _blend(predictions, weights):
    return tuple(sum(weights[k] * value for k, value in zip(weights, row))
                 for row in zip(*(predictions[k] for k in weights)))


def forecast(values, models: dict[str, Model], config=Config(), *, skip_failed=False):
    y = tuple(float(x) for x in values)
    h = config.horizon
    if not models or not all(map(isfinite, y)) or len(y) < config.min_train + h * (config.folds + 1):
        raise ValueError('Insufficient finite history or missing models')
    # Final horizon is untouched until the model weights are fixed.
    origins = range(len(y) - h * (config.folds + 1), len(y) - h, h)
    actual = tuple(v for end in origins for v in y[end:end + h])
    predictions = {name: [] for name in models}
    failures = {}
    # All candidates see identical expanding training prefixes.
    for end in origins:
        for name, model in models.items():
            if name in failures:
                continue
            try:
                predictions[name].extend(_predict(model, y[:end], h))
            except Exception as exc:
                if not skip_failed:
                    raise
                failures[name] = f'validation origin {end}: {type(exc).__name__}: {exc}'
                del predictions[name]
    if not predictions:
        raise ValueError(f'No candidate completed validation: {failures}')
    scores = {name: metrics(actual, pred) for name, pred in predictions.items()}
    best = min(s['mae'] for s in scores.values())
    chosen = {name: s['mae'] for name, s in scores.items()
              if s['mae'] <= best * (1 + config.ensemble_tolerance)}
    raw = {name: 1 / max(error, 1e-12) for name, error in chosen.items()}
    weights = {name: w / sum(raw.values()) for name, w in raw.items()}
    fitted = _blend(predictions, weights)
    residuals = sorted(abs(a - p) for a, p in zip(actual, fitted))
    radius = residuals[ceil(config.coverage * len(residuals)) - 1]
    holdout = _blend({k: _predict(models[k], y[:-h], h) for k in weights}, weights)
    point = _blend({k: _predict(models[k], y, h) for k in weights}, weights)
    return Forecast(weights, scores, metrics(y[-h:], holdout), metrics(y[-h:], naive(y[:-h], h)),
                    point, tuple(p - radius for p in point), tuple(p + radius for p in point), failures)


def _job(args):
    key, values, models, config = args
    return key, forecast(values, models, config)


def forecast_many(series, models, config=Config(), *, workers=1, backend='local'):
    if workers < 1 or backend not in ('local', 'ray'):
        raise ValueError('Invalid execution configuration')
    jobs = [(key, tuple(values), models, config) for key, values in series.items()]
    return _dispatch(_job, jobs, workers, backend)


def _dispatch(job, jobs, workers, backend):
    if workers < 1 or backend not in ('local', 'ray'):
        raise ValueError('Invalid execution configuration')
    if backend == 'ray':
        import ray
        if not ray.is_initialized():
            raise RuntimeError('Initialize Ray explicitly before distributed execution')
        remote_job = ray.remote(job)
        # Bound outstanding tasks rather than submitting the entire portfolio at once.
        result = {}
        for start in range(0, len(jobs), workers):
            result.update(ray.get([remote_job.remote(job) for job in jobs[start:start + workers]]))
        return result
    if workers == 1:
        return dict(map(job, jobs))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        return dict(pool.map(job, jobs))


def reconcile_bottom_up(forecasts, groups):
    """Aggregate leaf point forecasts into explicitly supplied groups."""
    result = {}
    for group, leaves in groups.items():
        if not leaves or len(set(leaves)) != len(leaves):
            raise ValueError('Each group requires distinct leaves')
        points = [forecasts[leaf].point for leaf in leaves]
        if len({len(p) for p in points}) != 1:
            raise ValueError('Leaf horizons must match')
        result[group] = tuple(map(sum, zip(*points)))
    return result
