from utils.general_utils import cal_eval


def test_cal_eval_reports_class_1_metrics():
    y_real = [0, 0, 1, 1, 1, 0]
    y_pred = [0, 0, 1, 1, 0, 1]

    _f1, precision, recall, tp, fp, tn, fn = cal_eval(y_real, y_pred)

    assert tp == 2
    assert fp == 1
    assert fn == 1
    assert tn == 2
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1


def test_cal_eval_handles_no_positive_predictions():
    y_real = [0, 0, 1, 0]
    y_pred = [0, 0, 0, 0]

    _f1, precision, recall, tp, _fp, _tn, _fn = cal_eval(y_real, y_pred)

    assert tp == 0
    assert precision == 0.0
    assert recall == 0.0
