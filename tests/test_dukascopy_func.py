from datetime import datetime
import polars as pl
from data_crawlers.dukascopy_func import make_M5_from_M1


def test_make_m5_from_m1_aggregates_ohlcv_correctly():
    df = pl.DataFrame(
        {
            "_time": [datetime(2024, 1, 1, 0, m, 0) for m in range(10)],
            "open": [1.0 + i * 0.01 for i in range(10)],
            "high": [1.05 + i * 0.01 for i in range(10)],
            "low": [0.95 + i * 0.01 for i in range(10)],
            "close": [1.0 + i * 0.01 for i in range(10)],
            "tick_volume": [10] * 10,
        }
    )
    out = make_M5_from_M1(df).sort("_time")

    assert out.shape[0] == 2
    first, second = out.to_dicts()
    assert first["open"] == 1.0
    assert first["close"] == 1.04
    assert first["high"] == max(1.05 + i * 0.01 for i in range(5))
    assert first["tick_volume"] == 50
    assert second["tick_volume"] == 50
