import numpy as np
import pandas as pd
from utils.reduce_memory import reduce_mem_usage


def test_reduce_mem_usage_downcasts_small_ints_and_floats():
    df = pd.DataFrame(
        {
            "small_int": np.array([1, 2, 3, 4], dtype="int64"),
            "small_float": np.array([1.5, 2.5, 3.5, 4.5], dtype="float64"),
        }
    )
    out = reduce_mem_usage(df.copy(), verbose=False)

    assert out["small_int"].dtype == np.int8
    assert out["small_float"].dtype == np.float32
    assert out["small_int"].tolist() == df["small_int"].tolist()
