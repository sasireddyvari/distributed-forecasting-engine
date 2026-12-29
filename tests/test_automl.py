from unittest.mock import Mock

import pytest

from forecast_engine import Config, forecast
from forecast_engine.automl import AutoMLConfig, _Pool, _lag_frame, forecast_pycaret


def test_lags_use_past_only():
    pytest.importorskip('pandas')
    frame = _lag_frame((1, 2, 3, 4), 2)
    assert frame.to_dict('records') == [
        {'lag_1': 2, 'lag_2': 1, 'target': 3},
        {'lag_1': 3, 'lag_2': 2, 'target': 4}]


def test_discover_all_and_filter(monkeypatch):
    exp = Mock()
    exp.models.return_value.index = ['new_model', 'other_model']
    monkeypatch.setattr('forecast_engine.automl._experiment', lambda *args: exp)
    pool = _Pool(AutoMLConfig(exclude=('regression:other_model',)))
    assert set(pool.candidates(tuple(range(50)), 3)) == {
        'regression:new_model', 'time_series:new_model', 'time_series:other_model'}


def test_failed_candidate_not_ranked():
    def bad(history, horizon):
        if len(history) > 20:
            raise ValueError('not eligible')
        return [0] * horizon
    def good(history, horizon):
        return [history[-1]] * horizon
    cfg = Config(horizon=2, folds=2, min_train=10)
    result = forecast(list(range(27)), {'bad': bad, 'good': good}, cfg, skip_failed=True)
    assert result.weights == {'good': 1}
    assert 'bad' in result.failures and 'bad' not in result.validation


def test_holdout_failure_does_not_change_weights():
    def bad(history, horizon):
        if len(history) >= 25:
            raise ValueError('holdout fit')
        return [history[-1]+i+1 for i in range(horizon)]
    with pytest.raises(ValueError, match='holdout fit'):
        forecast(list(range(27)), {'bad': bad}, Config(horizon=2, folds=2, min_train=10),
                 skip_failed=True)


def test_automl_discovery_is_training_only(monkeypatch):
    seen = []
    def candidates(self, history, horizon):
        seen.append(history)
        return {'regression:dynamic': lambda y, h: [y[-1]] * h}
    monkeypatch.setattr(_Pool, 'candidates', candidates)
    values = list(range(90))
    cfg = Config(horizon=3, folds=2, min_train=56)
    a = forecast_pycaret(values, cfg)
    b = forecast_pycaret(values[:-3] + [9000] * 3, cfg)
    assert seen[0] == seen[1] == tuple(values[:81])
    assert a.weights == b.weights and a.validation == b.validation
    assert a.holdout != b.holdout


def test_real_pycaret_smoke():
    pytest.importorskip('pycaret')
    data = [100 + i * 0.5 + (i % 7) * 3 for i in range(90)]
    # Restrict this smoke test for CI runtime; normal usage discovers every ID.
    options = AutoMLConfig(include=('regression:lr', 'time_series:naive'))
    result = forecast_pycaret(data, Config(horizon=2, folds=2, min_train=56), options)
    assert 'regression:lr' in result.validation, result.failures
    assert 'time_series:naive' in result.validation, result.failures
    assert len(result.point) == 2
