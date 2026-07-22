from utils.feature_config_extractor.extract_config_from_features import (
    get_fe_timeframe,
    get_fe_windowsize,
    get_fe_ratio_windowsize,
    get_fe_shift_size,
    get_fe_symbol,
    get_fe_type,
    get_fe_ratio_subtype,
)


def test_get_fe_timeframe_reads_M_number():
    assert get_fe_timeframe("fe_RSI_EURUSD_M15_W5_cndl_M15") == 15


def test_get_fe_timeframe_returns_none_when_absent():
    assert get_fe_timeframe("fe_time_hour") is None


def test_get_fe_windowsize_reads_first_W_number():
    assert get_fe_windowsize("fe_RSI_EURUSD_M15_W5_cndl_M15") == 5


def test_get_fe_ratio_windowsize_reads_second_W_when_ratio():
    name = "fe_ratio_RSI_M15_CLOSE_W5_W20_cndl_M15"
    assert get_fe_ratio_windowsize(name) == 20


def test_get_fe_ratio_windowsize_none_when_not_ratio():
    assert get_fe_ratio_windowsize("fe_RSI_EURUSD_M15_W5_cndl_M15") is None


def test_get_fe_shift_size_reads_number_after_dash():
    assert get_fe_shift_size("fe_cndl_shift_OPEN_M5-1") == 1


def test_get_fe_shift_size_none_when_not_shift():
    assert get_fe_shift_size("fe_RSI_EURUSD_M15_W5_cndl_M15") is None


def test_get_fe_symbol_matches_known_symbol():
    assert get_fe_symbol("fe_RSI_EURUSD_M15_W5_cndl_M15", selected_symbol={"EURUSD": {}, "AUDUSD": {}}) == "EURUSD"


def test_get_fe_symbol_none_when_unmatched():
    assert get_fe_symbol("_time", selected_symbol={"EURUSD": {}}) is None


def test_get_fe_type_classifies_known_families():
    assert get_fe_type("_time") == "_time"
    assert get_fe_type("fe_ratio_RSI_M15") == "fe_ratio"
    assert get_fe_type("fe_RSTD_CLOSE_W5") == "fe_RSTD"
    assert get_fe_type("something_unrecognized") == "other!"


def test_get_fe_ratio_subtype_matches_known_subtype():
    assert get_fe_ratio_subtype("fe_ratio_RSTD_M15_CLOSE_W5_W20") == "RSTD"


def test_get_fe_ratio_subtype_none_when_not_ratio():
    assert get_fe_ratio_subtype("fe_RSTD_CLOSE_W5") is None
