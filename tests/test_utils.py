import math

import numpy as np
import pandas as pd

from data_cleaning_agent.utils import (
    check_cleaned_data,
    cleaning_report,
    execute_agent_code,
    outlier_bounds,
    quality_issues,
    quality_metrics,
    whole_number_columns,
)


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
    assert b["cap_low"] == round(score.quantile(0.05), 6)
    assert b["cap_high"] == round(score.quantile(0.95), 6)


def test_outlier_bounds_skips_clean_constant_blank_and_text():
    df = pd.DataFrame({
        "constant": [5] * 10,
        "empty": [np.nan] * 10,
        "text": list("abcdefghij"),
        "flag": [True, False] * 5,
    })
    assert outlier_bounds(df) == {}


AGES = [22, 24, 25, 26, 27, 28, 29, 30, 31, 200]


def test_check_mostly_blank_rows():
    raw = pd.DataFrame({"name": ["a", "b", "c"], "age": [1.0, np.nan, 3.0], "city": ["x", np.nan, "z"]})
    failures = check_cleaned_data(raw, raw, fill_missing=False, outlier_action="nothing")
    assert any("more than half" in f for f in failures)
    assert check_cleaned_data(raw, raw.drop(index=1), False, "nothing") == []


def test_check_whole_numbers():
    raw = pd.DataFrame({"age": [28.0, 30.0, 45.0]})
    filled_with_decimal = pd.DataFrame({"age": [28.0, 33.0632, 45.0]})
    failures = check_cleaned_data(raw, filled_with_decimal, False, "nothing")
    assert any("'age'" in f and "whole" in f for f in failures)
    assert check_cleaned_data(raw, raw.copy(), False, "nothing") == []


def test_check_fill_on_needs_no_blanks_and_flags():
    raw = pd.DataFrame({
        "name": list("abcdef"),
        "salary": [50.0, np.nan, 60.0, np.nan, 70.0, 80.0],
        "age": [30.0, 31.0, 32.0, np.nan, 34.0, 35.0],
    })
    good = raw.drop(index=3).copy()
    good["salary_missing"] = good["salary"].isna()
    good["salary"] = good["salary"].fillna(65.0)
    assert check_cleaned_data(raw, good, fill_missing=True, outlier_action="nothing") == []

    no_flag = good.drop(columns="salary_missing")
    assert any("salary_missing" in f for f in check_cleaned_data(raw, no_flag, True, "nothing"))

    blank_left = good.copy()
    blank_left.loc[1, "salary"] = np.nan
    assert any("blank" in f for f in check_cleaned_data(raw, blank_left, True, "nothing"))


def test_check_fill_off_rejects_missing_flags():
    raw = pd.DataFrame({"name": ["a", "b"], "salary": [50.0, np.nan]})
    flagged = raw.assign(salary_missing=[False, True])
    assert any("salary_missing" in f for f in check_cleaned_data(raw, flagged, False, "nothing"))


def test_check_outliers_set_na_and_winsorize():
    raw = pd.DataFrame({"name": list("abcdefghij"), "age": [float(a) for a in AGES]})
    cap_high = outlier_bounds(raw)["age"]["cap_high"]

    def with_last_age(value):
        return raw.assign(age=[float(a) for a in AGES[:-1]] + [value])

    assert check_cleaned_data(raw, with_last_age(200.0), False, "nothing") == []
    assert any("'age'" in f for f in check_cleaned_data(raw, with_last_age(200.0), False, "set_na"))
    assert check_cleaned_data(raw, with_last_age(np.nan), False, "set_na") == []
    assert any("'age'" in f for f in check_cleaned_data(raw, with_last_age(200.0), False, "winsorize"))
    assert check_cleaned_data(raw, with_last_age(float(cap_high)), False, "winsorize") == []
    assert any("'age'" in f for f in check_cleaned_data(raw, with_last_age(float(cap_high + 1)), False, "winsorize"))


def test_check_passes_on_text_only_data():
    raw = pd.DataFrame({"name": ["a", "b"], "city": ["x", None]})
    assert check_cleaned_data(raw, raw, fill_missing=False, outlier_action="winsorize") == []


def test_report_columns_statuses():
    raw = pd.DataFrame({"name": ["a", "b", "c"], "age": [28.0, np.nan, 45.0], "employee_id": ["E1", np.nan, np.nan]})
    cleaned = pd.DataFrame({"name": ["a", "b", "c"], "age": [28.0, 37.0, 45.0], "age_missing": [False, True, False]})
    report = cleaning_report(raw, cleaned, "nothing")
    assert (report["rows_before"], report["rows_after"]) == (3, 3)
    table = report["columns"]
    assert list(table["column"]) == ["name", "age", "employee_id", "age_missing"]
    assert list(table["status"]) == ["kept", "kept", "dropped", "added"]
    by_col = table.set_index("column")
    assert (by_col.loc["age", "blanks_before"], by_col.loc["age", "blanks_after"]) == (1, 0)
    assert by_col.loc["employee_id", "blanks_before"] == 2
    assert pd.isna(by_col.loc["employee_id", "blanks_after"])
    assert pd.isna(by_col.loc["age_missing", "type_before"])


def test_report_outliers_section():
    raw = pd.DataFrame({"name": list("abcdefghij"), "age": [float(a) for a in AGES]})
    cap = outlier_bounds(raw)["age"]["cap_high"]
    cleaned = raw.assign(age=[float(a) for a in AGES[:-1]] + [float(cap)])
    row = cleaning_report(raw, cleaned, "winsorize")["outliers"].iloc[0]
    assert row["column"] == "age"
    assert (row["n_low"], row["n_high"]) == (0, 1)
    assert row["action"] == "winsorize"
    assert row["cap_high"] == cap
    assert (row["max_before"], row["max_after"]) == (200, cap)


def test_report_no_outliers_is_empty_with_columns():
    outliers = cleaning_report(pd.DataFrame({"x": [1, 2, 3]}), pd.DataFrame({"x": [1, 2, 3]}), "nothing")["outliers"]
    assert outliers.empty
    assert list(outliers.columns) == [
        "column", "n_low", "n_high", "lower", "upper", "action",
        "cap_low", "cap_high", "min_before", "max_before", "min_after", "max_after",
    ]


def run_code(code):
    state = {"data_raw": pd.DataFrame({"x": [1, 2]}).to_dict(), "code": code}
    return execute_agent_code(state, "data_raw", "code", "result", "error", "data_cleaner")


def test_execute_syntax_error_returns_error():
    out = run_code("def data_cleaner(data_raw)\n    return data_raw")
    assert out["result"] is None
    assert "error" in out["error"].lower()


def test_execute_missing_function_returns_error():
    out = run_code("def other_name(data_raw):\n    return data_raw")
    assert out["result"] is None
    assert "data_cleaner" in out["error"]


def test_quality_metrics():
    df = pd.DataFrame({
        "name": ["a", "b", "b", "c", "d"],
        "x": [10.0, 11.0, 11.0, 12.0, 100.0],
        "city": ["p", np.nan, np.nan, "q", "r"],
    })
    assert quality_metrics(df) == {"rows": 5, "columns": 3, "blank_cells": 2, "duplicate_rows": 1, "outliers": 1}


def test_quality_issues_lists_each_problem_in_plain_words():
    df = pd.DataFrame({
        "name": ["a", "b", "b", "c", "d", "e"],
        "age": [23.0, 25.0, 25.0, 24.0, np.nan, 200.0],
        "employee_id": ["E1", np.nan, np.nan, np.nan, np.nan, np.nan],
        "city": ["p", "q", "q", "r", np.nan, "s"],
    })
    assert quality_issues(df) == [
        "employee_id: 5 of 6 blank (83%)",
        "age: 1 of 6 blank (17%)",
        "city: 1 of 6 blank (17%)",
        "1 duplicate row",
        "1 row with more than half its fields blank",
        "age: 1 high outlier (above 26.5)",
    ]


def test_quality_issues_none_on_clean_data():
    assert quality_issues(pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})) == []


def test_quality_issues_outliers_on_both_sides():
    df = pd.DataFrame({"score": [15.0, 80.5, 81.0, 82.5, 83.0, 84.0, 85.5, 86.0, 87.0, 250.0]})
    assert quality_issues(df) == ["score: 1 low and 1 high outliers (outside 74.625 to 92.625)"]


def test_check_winsorize_only_moves_values_beyond_the_cap():
    # Two high outliers (150, 200); the 95th percentile cap falls between them,
    # so only 200 may change. Raising 150 to the cap is a failure.
    ages = [22.0, 23, 24, 24, 25, 26, 27, 27, 28, 28, 29, 29, 30, 31, 33, 35, 150, 200]
    raw = pd.DataFrame({"name": [str(i) for i in range(len(ages))], "age": ages})
    cap = outlier_bounds(raw)["age"]["cap_high"]
    assert 150 < cap < 200
    right = raw.assign(age=ages[:-1] + [float(cap)])
    wrong = raw.assign(age=ages[:-2] + [float(cap), float(cap)])
    assert check_cleaned_data(raw, right, False, "winsorize") == []
    assert any("'age'" in f for f in check_cleaned_data(raw, wrong, False, "winsorize"))


def test_check_fill_off_keeps_blanks_blank():
    raw = pd.DataFrame({"name": list("abcde"), "age": [28.0, np.nan, 45.0, np.nan, 30.0]})
    kept = raw.copy()
    zero_filled = raw.assign(age=[28.0, 0.0, 45.0, 0.0, 30.0])
    assert check_cleaned_data(raw, kept, fill_missing=False, outlier_action="nothing") == []
    assert any("'age'" in f and "blank" in f for f in check_cleaned_data(raw, zero_filled, False, "nothing"))


def test_outlier_bounds_skips_columns_whose_middle_half_is_one_value():
    # A mostly-0 label or count has Q1 == Q3, so 1.5 x IQR would flag every non-zero value.
    df = pd.DataFrame({
        "churned": [0] * 97 + [1] * 3,
        "visits": [0.0] * 90 + [5.0, 7, 9, 12, 15, 20, 30, 40, 60, 90],
    })
    assert outlier_bounds(df) == {}


def test_check_rejects_rows_removed_beyond_duplicates_and_mostly_blank():
    raw = pd.DataFrame({"name": list("abcde"), "age": [28.0, np.nan, 45.0, 30.0, 33.0]})
    assert any("rows were removed" in f for f in check_cleaned_data(raw, raw.dropna(), False, "nothing"))
    assert any("rows were removed" in f for f in check_cleaned_data(raw, raw.iloc[0:0], False, "nothing"))


def test_check_fill_off_allows_no_new_values_except_caps():
    # No low outliers in age, so 22 must stay 22; only 200 may become the cap.
    ages = [22.0, 23, 25, 26, 27, 28, 29, 30, 31, 200]
    raw = pd.DataFrame({"name": list("abcdefghij"), "age": ages})
    cap = outlier_bounds(raw)["age"]["cap_high"]
    right = raw.assign(age=ages[:-1] + [float(cap)])
    low_side_moved = raw.assign(age=[23.0] + ages[1:-1] + [float(cap)])
    assert check_cleaned_data(raw, right, False, "winsorize") == []
    assert any("'age'" in f and "weren't in the data" in f for f in check_cleaned_data(raw, low_side_moved, False, "winsorize"))


def test_check_fill_on_allows_only_the_fill_value_as_new():
    raw = pd.DataFrame({"score": [85.5, 91.5, np.nan, 78.0, 90.0]})
    filled = raw.fillna(86.25)
    assert check_cleaned_data(raw, filled.assign(score_missing=raw["score"].isna()), True, "nothing") == []
    rounded = filled.round().assign(score_missing=raw["score"].isna())
    failures = check_cleaned_data(raw, rounded, True, "nothing")
    assert any("Column 'score' has values that weren't in the data" in f for f in failures)
