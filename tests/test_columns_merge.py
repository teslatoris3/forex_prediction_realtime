import polars as pl
from create_dataset.columns_merge_func import (
    categorize_keys,
    add_symbol,
    add_symbol_to_prefixes,
    group_by_symbol_and_rename,
)


def test_categorize_keys_uses_longest_prefix_match_order():
    data = {
        "fe_WIN_argmax_5": None,
        "fe_WIN_5": None,
        "fe_ATR_5": None,
        "not_a_feature": None,
    }
    categorized, uncategorized = categorize_keys(data)

    assert categorized["fe_WIN_argmax"] == ["fe_WIN_argmax_5"]
    assert categorized["fe_WIN"] == ["fe_WIN_5"]
    assert uncategorized == ["not_a_feature"]


def test_add_symbol_inserts_after_matching_prefix():
    assert add_symbol("fe_RSI_W5", "EURUSD", ["fe_RSI"]) == "fe_RSI_EURUSD_W5"


def test_add_symbol_leaves_unmatched_columns_untouched():
    assert add_symbol("_time", "EURUSD", ["fe_RSI"]) == "_time"


def test_add_symbol_to_prefixes_builds_rename_map():
    cols = ["fe_RSI_W5", "_time"]
    mapping = add_symbol_to_prefixes(cols, "EURUSD", prefixes=["fe_RSI"])
    assert mapping == {"fe_RSI_W5": "fe_RSI_EURUSD_W5", "_time": "_time"}


def test_group_by_symbol_and_rename_merges_on_time():
    df = pl.DataFrame(
        {
            "_time": [1, 2, 1, 2],
            "fe_RSI_W5": [10, 20, 30, 40],
            "symbol": ["EURUSD", "EURUSD", "USDJPY", "USDJPY"],
        }
    )
    out = group_by_symbol_and_rename(df, symbol_col="symbol")

    assert set(out.columns) == {"_time", "fe_RSI_EURUSD_W5", "fe_RSI_USDJPY_W5"}
    assert out.sort("_time")["fe_RSI_EURUSD_W5"].to_list() == [10, 20]
