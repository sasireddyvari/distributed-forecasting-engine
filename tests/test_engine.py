from unittest.mock import Mock

import pytest

from forecast_engine import Config, SeasonalNaive, drift, forecast, forecast_many, metrics, naive, reconcile_bottom_up
from forecast_engine.adapters import ARIMA, ETS, LagBoost, Chronos2, TimesFM25
from examples.benchmark import workload

MODELS = {'naive': naive, 'drift': drift, 'seasonal': SeasonalNaive()}


def test_metrics():
    assert metrics([0, 2], [1, 1]) == {'mae': 1, 'rmse': 1, 'wape': 100, 'mape': 50, 'bias': 0}
    assert metrics([0], [1])['wape'] is None
    assert metrics([0], [1])['mape'] is None


@pytest.mark.parametrize('actual,predicted', [([], []), ([1], [1, 2]), ([float('nan')], [1])])
def test_invalid_metrics(actual, predicted):
    with pytest.raises(ValueError):
        metrics(actual, predicted)


def test_model_selection():
    trend, season = workload(2).values()
    assert forecast(trend, MODELS).weights == {'drift': 1}
    assert forecast(season, MODELS).weights == {'seasonal': 1}


def test_holdout_not_used_for_selection():
    trend = list(workload(1).values())[0]
    changed = trend[:-7] + [9000] * 7
    a, b = forecast(trend, MODELS), forecast(changed, MODELS)
    assert a.weights == b.weights and a.validation == b.validation
    assert a.holdout != b.holdout


def test_window_prefixes():
    lengths = []
    def model(history, h):
        lengths.append(len(history))
        return naive(history, h)
    forecast(list(range(84)), {'m': model})
    assert lengths == [56, 63, 70, 77, 84]


def test_ensemble_and_intervals():
    result = forecast(list(range(84)), {'a': drift, 'b': drift})
    assert result.weights == {'a': .5, 'b': .5}
    assert result.lower == result.point == result.upper


@pytest.mark.parametrize('values,models', [([1]*10, MODELS), ([1]*83+[float('inf')], MODELS), ([1]*84, {}), ([1]*84, {'bad': lambda y,h: []})])
def test_bad_inputs(values, models):
    with pytest.raises(ValueError):
        forecast(values, models)


def test_process_and_reconciliation():
    data = workload(4)
    results = forecast_many(data, MODELS, workers=2)
    assert results == forecast_many(data, MODELS)
    leaves = list(data)
    assert reconcile_bottom_up(results, {'all': leaves})['all'] == tuple(map(sum, zip(*(r.point for r in results.values()))))
    with pytest.raises(ValueError):
        reconcile_bottom_up(results, {'bad': [leaves[0], leaves[0]]})


@pytest.mark.parametrize('model,dependency', [(ETS(), 'statsmodels'), (ARIMA(), 'statsmodels'), (LagBoost(), 'lightgbm'), (LagBoost('xgboost'), 'xgboost')])
def test_optional_classical(model, dependency):
    pytest.importorskip(dependency)
    values = tuple(list(workload(2).values())[1])
    assert len(model(values, 3)) == 3


def test_foundation_contracts():
    np = pytest.importorskip('numpy')
    p = Mock()
    p.predict_quantiles.return_value = ([], [np.array([[1, 2]])])
    assert Chronos2(p)((1., 2.), 2) == [1, 2]
    p.forecast.return_value = (np.array([[3, 4]]), None)
    assert TimesFM25(p)((1., 2.), 2) == [3, 4]


def test_ray_dispatch(monkeypatch):
    import sys
    ray = Mock()
    ray.is_initialized.return_value = True
    ray.remote.side_effect = lambda fn: Mock(remote=fn)
    ray.get.side_effect = lambda items: items
    monkeypatch.setitem(sys.modules, 'ray', ray)
    assert forecast_many(workload(3), MODELS, workers=2, backend='ray') == forecast_many(workload(3), MODELS)
    assert ray.get.call_count == 2
