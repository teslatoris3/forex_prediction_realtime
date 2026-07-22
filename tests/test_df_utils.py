import pandas as pd
from utils.df_utils import generate_true_time_df_pandas, ffill_df_to_true_time_steps


def test_generate_true_time_df_pandas_fills_5min_grid():
    df = pd.DataFrame({"_time": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:15"])})
    out = generate_true_time_df_pandas(df)
    assert list(out["_time"]) == list(
        pd.date_range("2024-01-01 00:00", "2024-01-01 00:15", freq="5min")
    )


def test_ffill_df_to_true_time_steps_marks_filled_rows():
    df = pd.DataFrame(
        {
            "_time": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:10"]),
            "close": [1.10, 1.12],
        }
    )
    out = ffill_df_to_true_time_steps(df)

    assert out.shape[0] == 3
    assert out["was_ffilled"].tolist() == [False, True, False]
    assert out.loc[out["was_ffilled"], "close"].iloc[0] == 1.10
