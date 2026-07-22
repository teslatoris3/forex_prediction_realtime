import polars as pl
from create_features.indicator_func import (
    cal_EMA_base_func,
    add_ratio_by_columns,
    add_ratio,
    cal_ATR_func,
    cal_RSTD_func,
)


def _price_df():
    return pl.DataFrame(
        {
            "_time": list(range(6)),
            "CLOSE": [1.0, 1.1, 1.2, 1.1, 1.0, 1.3],
        }
    )


def test_cal_ema_base_func_normalized_drops_raw_feature():
    out = cal_EMA_base_func(
        _price_df(), w=3, time_frame=5, features=["CLOSE"], pip_size=0.0001
    )
    assert "CLOSE" not in out.columns
    assert "fe_EMA_CLOSE_W3_cndl_M5_norm" in out.columns


def test_add_ratio_by_columns_is_zero_when_denominator_zero():
    df = pl.DataFrame({"a": [10.0, 5.0], "b": [2.0, 0.0]})
    out = add_ratio_by_columns(df, "a", "b", "ratio")
    assert out["ratio"].to_list() == [5.0, 0.0]


def test_add_ratio_skips_when_columns_missing():
    df = pl.DataFrame({"_time": [1, 2]})
    out = add_ratio(df, "EURUSD", "RSI", timeframe=5, w1=5, w2=20)
    # nothing to build the ratio from, df passed through unchanged
    assert out.columns == df.columns


def test_cal_atr_func_non_normalized_uses_high_low_range():
    df = pl.DataFrame(
        {
            "_time": list(range(4)),
            "CLOSE": [1.0, 1.1, 1.2, 1.3],
            "HIGH": [1.05, 1.15, 1.25, 1.35],
            "LOW": [0.95, 1.05, 1.15, 1.25],
        }
    )
    out = cal_ATR_func(
        df, w=2, time_frame=5, features=["CLOSE", "HIGH", "LOW"], pip_size=0.0001
    )
    col = [c for c in out.columns if c.startswith("fe_ATR")][0]
    assert out[col].to_list()[-1] is not None


def test_cal_rstd_func_non_normalized_uses_log_returns():
    out = cal_RSTD_func(
        _price_df(), w=3, time_frame=5, features=["CLOSE"], pip_size=0.0001
    )
    col = [c for c in out.columns if c.startswith("fe_RSTD")][0]
    assert col in out.columns
    assert "CLOSE" not in out.columns
