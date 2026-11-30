"""Tests for the followup-fixes review findings, each from the reviewer's failing input."""
import numpy as np
import pandas as pd

from data_cleaning_agent.data_cleaning_agent import build_cleaning_steps
from data_cleaning_agent.utils import (
    check_cleaned_data,
    cleaning_changes,
    execute_agent_code,
    outlier_bounds,
    quality_issues,
    text_number_columns,
    to_number,
)

PRICES = pd.DataFrame({"item": [f"item {i}" for i in range(20)],
                       "price": [f"${100 * i:,}" for i in range(1, 20)] + ["20% off"]})
FEES = pd.DataFrame({"fee": [f"{0.10 + 0.01 * i:.2f}%" for i in range(11)] + ["5%"]})


def exact(x):
    return np.format_float_positional(float(x), trim="-")


def test_a_stray_percent_sign_does_not_make_a_column_percentages():
    assert text_number_columns(PRICES)["price"]["percent"] is False
    assert to_number(PRICES["price"]).iloc[0] == 100
    assert any(i.startswith('price: numbers stored as text (for example "$100"), to be converted;')
               for i in quality_issues(PRICES))
    steps = build_cleaning_steps(False, "nothing", text_numbers=text_number_columns(PRICES))
    assert "divide" not in steps
    cleaned = PRICES.assign(price=to_number(PRICES["price"]))
    assert check_cleaned_data(PRICES, cleaned, False, "nothing") == []


def test_only_values_with_a_percent_sign_are_divided():
    assert to_number(pd.Series(["10%", "0.2", None])).tolist()[:2] == [0.1, 0.2]


def test_what_changed_ignores_the_conversion_when_percent_rows_are_removed():
    raw = pd.DataFrame({"p": ["10%", "0.2", "0.3"]})
    cleaned = pd.DataFrame({"p": [0.2, 0.3]}, index=[1, 2])
    assert cleaning_changes(raw, cleaned)["cells_changed"].empty


def test_limits_for_proportions_are_shown_exactly():
    from data_cleaning_agent.utils import with_conversions

    b = outlier_bounds(with_conversions(FEES))["fee"]
    assert f"fee: 1 high outlier (above {exact(b['upper'])})" in quality_issues(FEES)
    failures = check_cleaned_data(FEES, FEES.assign(fee=to_number(FEES["fee"])), False, "set_na")
    assert any(f"keep values within {exact(b['lower'])} to {exact(b['upper'])}" in f for f in failures)


def test_set_na_limits_in_the_steps_keep_every_digit():
    bounds = {"pay": {"lower": 1.5, "upper": 1258032.125, "n_low": 0, "n_high": 1, "cap_low": None, "cap_high": 1200000.0}}
    assert "pay: below 1.5 or above 1258032.125" in build_cleaning_steps(False, "set_na", bounds)


def test_conversion_message_shows_small_values_exactly():
    raw = pd.DataFrame({"rate": ["0.005%", "0.010%", "0.020%"]})
    failures = check_cleaned_data(raw, raw.assign(rate=[0.005, 0.01, 0.02]), False, "nothing")
    assert any('Row 0: "0.005%" should be 0.00005, got 0.005.' in f for f in failures)


def test_conversion_message_names_a_row_that_is_wrong():
    raw = pd.DataFrame({"pay": ["$52,000", "$61,500", "$48,250"]})
    cleaned = raw.assign(pay=pd.Series([52000, 61500, "$48,250"], dtype=object))
    message = next(f for f in check_cleaned_data(raw, cleaned, False, "nothing") if "Column 'pay'" in f)
    assert message.endswith('Row 2: "$48,250" should be 48250, got "$48,250".')


def test_repeated_column_names_are_caught_before_the_hand_off():
    raw = pd.DataFrame({"age": [30.0, np.nan, 50.0]}, index=[1, 2, 3])
    code = "def data_cleaner(data_raw):\n    import pandas as pd\n    return pd.concat([data_raw, data_raw.isna()], axis=1)"
    out = execute_agent_code({"data_raw": raw.to_dict(), "code": code}, "data_raw", "code", "data_cleaned", "error",
                             "data_cleaner")
    assert out["data_cleaned"] is None
    assert "column name" in (out["error"] or "")
