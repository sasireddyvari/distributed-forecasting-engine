from dataclasses import dataclass


@dataclass(frozen=True)
class ETS:
    period: int = 7

    def __call__(self, history, horizon):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        return list(ExponentialSmoothing(list(history), trend='add', seasonal='add',
                                         seasonal_periods=self.period).fit().forecast(horizon))


@dataclass(frozen=True)
class ARIMA:
    order: tuple = (1, 1, 0)

    def __call__(self, history, horizon):
        from statsmodels.tsa.arima.model import ARIMA as Fit
        return list(Fit(list(history), order=self.order).fit().forecast(horizon))


@dataclass(frozen=True)
class ProphetDaily:
    def __call__(self, history, horizon):
        import pandas as pd
        from prophet import Prophet
        dates = pd.date_range('2000-01-01', periods=len(history), freq='D')
        model = Prophet(yearly_seasonality=False, daily_seasonality=False)
        model.fit(pd.DataFrame({'ds': dates, 'y': history}))
        return model.predict(model.make_future_dataframe(periods=horizon))['yhat'].tail(horizon).tolist()


@dataclass(frozen=True)
class LagBoost:
    kind: str = 'lightgbm'
    lags: int = 7

    def __call__(self, history, horizon):
        if not 1 <= self.lags < len(history):
            raise ValueError('Insufficient lag history')
        if self.kind == 'lightgbm':
            from lightgbm import LGBMRegressor
            model = LGBMRegressor(n_estimators=50, n_jobs=1, random_state=0, verbosity=-1, min_child_samples=5)
        elif self.kind == 'xgboost':
            from xgboost import XGBRegressor
            model = XGBRegressor(n_estimators=50, n_jobs=1, random_state=0, max_depth=3)
        else:
            raise ValueError('Unknown boosting model')
        import numpy as np
        x = [history[i-self.lags:i] for i in range(self.lags, len(history))]
        model.fit(np.asarray(x), np.asarray(history[self.lags:]))
        context = list(history)
        for _ in range(horizon):
            context.append(float(model.predict(np.asarray([context[-self.lags:]]))[0]))
        return context[-horizon:]


@dataclass
class Chronos2:
    pipeline: object

    def __call__(self, history, horizon):
        import numpy as np
        _, point = self.pipeline.predict_quantiles([np.asarray(history, dtype='float32')],
                                                    prediction_length=horizon, quantile_levels=[0.5])
        return point[0][0].tolist()


@dataclass
class TimesFM25:
    model: object

    def __call__(self, history, horizon):
        import numpy as np
        point, _ = self.model.forecast(horizon=horizon, inputs=[np.asarray(history, dtype='float32')])
        return point[0].tolist()


def log_mlflow(run_name, result):
    import mlflow
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({'weights': str(result.weights)})
        mlflow.log_metrics({f'holdout_{k}': v for k, v in result.holdout.items() if v is not None})
        mlflow.log_dict({'point': result.point, 'lower': result.lower, 'upper': result.upper}, 'forecast.json')
