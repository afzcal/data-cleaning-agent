import math

import numpy as np
import pandas as pd

from data_cleaning_agent.utils import outlier_bounds, whole_number_columns


def test_whole_number_columns():
    df = pd.DataFrame({
        "age": [28.0, np.nan, 45.0],
        "score": [85.5, 90.0, np.nan],
        "name": ["a", "b", "c"],
        "flag": [True, False, True],
        "empty": [np.nan, np.nan, np.nan],
    })
    assert whole_number_columns(df) == ["age"]


def test_outlier_bounds_high_side():
    age = pd.Series([22, 24, 25, 26, 27, 28, 29, 30, 31, 200], dtype=float)
    bounds = outlier_bounds(pd.DataFrame({"age": age}))
    assert list(bounds) == ["age"]
    b = bounds["age"]
    q1, q3 = age.quantile(0.25), age.quantile(0.75)
    assert b["lower"] == q1 - 1.5 * (q3 - q1)
    assert b["upper"] == q3 + 1.5 * (q3 - q1)
    assert (b["n_low"], b["n_high"]) == (0, 1)
    assert b["cap_low"] is None
    assert b["cap_high"] == math.floor(age.quantile(0.95))


def test_outlier_bounds_both_sides():
    score = pd.Series([15.0, 80.5, 81.0, 82.5, 83.0, 84.0, 85.5, 86.0, 87.0, 250.0])
    b = outlier_bounds(pd.DataFrame({"score": score}))["score"]
    assert (b["n_low"], b["n_high"]) == (1, 1)
    assert b["cap_low"] == score.quantile(0.05)
    assert b["cap_high"] == score.quantile(0.95)


def test_outlier_bounds_skips_clean_constant_blank_and_text():
    df = pd.DataFrame({
        "constant": [5] * 10,
        "empty": [np.nan] * 10,
        "text": list("abcdefghij"),
        "flag": [True, False] * 5,
    })
    assert outlier_bounds(df) == {}
