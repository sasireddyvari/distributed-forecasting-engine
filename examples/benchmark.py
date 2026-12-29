from statistics import mean
from time import perf_counter

from forecast_engine import Config, SeasonalNaive, drift, forecast_many, naive


def workload(n=60):
    return {f'series-{i:03}': [100 + i + (2 * t if i % 2 == 0 else (t % 7) * 5)
                               for t in range(84)] for i in range(n)}


def main():
    models = {'naive': naive, 'drift': drift, 'seasonal': SeasonalNaive()}
    data = workload()
    start = perf_counter()
    results = forecast_many(data, models, Config(), workers=1)
    elapsed = perf_counter() - start
    start = perf_counter()
    parallel = forecast_many(data, models, Config(), workers=2)
    assert results == parallel
    print(f'Series: {len(data)}; serial: {elapsed:.3f}s; two workers: {perf_counter()-start:.3f}s')
    print(f'Mean holdout WAPE: adaptive={mean(r.holdout["wape"] for r in results.values()):.2f}% '
          f'naive={mean(r.baseline["wape"] for r in results.values()):.2f}%')
    print('Synthetic regular trend/seasonality; not a production accuracy or scaling claim.')


if __name__ == '__main__':
    main()
