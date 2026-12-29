"""Dynamic model discovery using the pinned PyCaret 3.x experiment API."""
from dataclasses import dataclass
from functools import partial
from math import isfinite

from .core import Config, SeasonalNaive, _dispatch, drift, forecast, naive


@dataclass(frozen=True)
class AutoMLConfig:
    modules: tuple[str, ...] = ('regression', 'time_series')
    lags: int = 7
    seasonal_period: int = 7
    seed: int = 42
    n_jobs: int = 1
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    def __post_init__(self):
        if (not self.modules or len(set(self.modules)) != len(self.modules)
                or not set(self.modules) <= {'regression', 'time_series'}):
            raise ValueError('Choose regression and/or time_series')
        if min(self.lags, self.seasonal_period, self.n_jobs) < 1:
            raise ValueError('Positive lags, seasonal period and worker count required')


def _lag_frame(history, lags):
    import pandas as pd
    columns = [f'lag_{i}' for i in range(1, lags + 1)]
    rows = [[history[t-i] for i in range(1, lags + 1)] + [history[t]]
            for t in range(lags, len(history))]
    return pd.DataFrame(rows, columns=columns + ['target'])


def _experiment(module, history, horizon, options):
    import pandas as pd
    common = dict(session_id=options.seed, n_jobs=options.n_jobs,
                  verbose=False, html=False, system_log=False)
    if module == 'regression':
        from pycaret.regression import RegressionExperiment
        exp = RegressionExperiment()
        exp.setup(data=_lag_frame(history, options.lags), target='target',
                  data_split_shuffle=False, fold_strategy='timeseries',
                  fold_shuffle=False, fold=2, **common)
    else:
        from pycaret.time_series import TSForecastingExperiment
        exp = TSForecastingExperiment()
        y = pd.Series(history, index=pd.period_range('2000-01-01',
                      periods=len(history), freq='D'), name='target')
        exp.setup(data=y, fh=horizon, fold=2, fold_strategy='expanding',
                  seasonal_period=options.seasonal_period, **common)
    return exp


class _Pool:
    """Share experiment setup across candidates at one origin, not across series."""

    def __init__(self, options):
        self.options = options
        self.key = None
        self.experiments = {}

    def experiment(self, module, history, horizon):
        key = (history, horizon)
        if key != self.key:
            self.key, self.experiments = key, {}
        if module not in self.experiments:
            self.experiments[module] = _experiment(module, history, horizon, self.options)
        return self.experiments[module]

    def predict(self, module, model_id, history, horizon):
        exp = self.experiment(module, history, horizon)
        if model_id not in exp.models().index:
            raise ValueError('Model is not eligible at this origin')
        # Outer rolling windows perform selection; PyCaret's internal split
        # only sees the supplied training prefix.
        model = exp.create_model(model_id, cross_validation=False, verbose=False)
        final = exp.finalize_model(model)
        if module == 'time_series':
            return exp.predict_model(final, fh=horizon, verbose=False)['y_pred'].tolist()
        import pandas as pd
        context = list(history)
        lags = self.options.lags
        for _ in range(horizon):
            row = pd.DataFrame([{f'lag_{i}': context[-i] for i in range(1, lags + 1)}])
            context.append(float(exp.predict_model(final, data=row, verbose=False)['prediction_label'].iloc[0]))
        return context[-horizon:]

    def candidates(self, history, horizon):
        candidates = {}
        for module in self.options.modules:
            exp = self.experiment(module, history, horizon)
            for model_id in exp.models().index:
                name = f'{module}:{model_id}'
                if name in self.options.exclude:
                    continue
                if self.options.include and name not in self.options.include:
                    continue
                candidates[name] = partial(self.predict, module, model_id)
        missing = set(self.options.include) - candidates.keys()
        if missing:
            raise ValueError(f'Requested model IDs not eligible: {sorted(missing)}')
        if not candidates:
            raise ValueError('No eligible PyCaret models found')
        return candidates


def forecast_pycaret(values, config=Config(min_train=56), options=AutoMLConfig(), *,
                     extra_models=None):
    """Discover all eligible candidates on the earliest training prefix.

    Candidate fit failures during selection are reported; selected-model
    failures during holdout or final fit raise rather than change weights.
    """
    y = tuple(float(x) for x in values)
    first = len(y) - config.horizon * (config.folds + 1)
    if (first < config.min_train or first <= options.lags + 5
            or not all(map(isfinite, y))):
        raise ValueError('Insufficient finite history for AutoML')
    pool = _Pool(options)
    models = pool.candidates(y[:first], config.horizon)
    baselines = {'naive': naive, 'drift': drift,
                 'seasonal': SeasonalNaive(options.seasonal_period)}
    extras = dict(extra_models or {})
    if extras.keys() & (models.keys() | baselines.keys()):
        raise ValueError('Extra model names must be unique')
    return forecast(y, {**baselines, **models, **extras}, config, skip_failed=True)


def _auto_job(args):
    key, values, config, options, extras = args
    return key, forecast_pycaret(values, config, options, extra_models=extras)


def forecast_many_pycaret(series, config=Config(min_train=56), options=AutoMLConfig(),
                          *, workers=1, backend='local', extra_models=None):
    jobs = [(key, tuple(values), config, options, extra_models)
            for key, values in series.items()]
    return _dispatch(_auto_job, jobs, workers, backend)
