import numpy as np
import pandas as pd
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.data_cleaning_agent import build_cleaning_steps
from data_cleaning_agent.utils import (
    KNOWN_RANGES,
    check_cleaned_data,
    cleaning_report,
    known_field_ranges,
    outlier_bounds,
    quality_issues,
)

AGE_RANGE = {"age": (0, 100)}
RAW = pd.DataFrame({
    "name": list("abcdefgh"),
    "age": [25.0, 30.0, 28.0, np.nan, 22.0, 150.0, 27.0, 200.0],
})
IN_RANGE = RAW.assign(age=[25.0, 30.0, 28.0, np.nan, 22.0, np.nan, 27.0, np.nan])


def test_known_ranges_hold_all_and_adult_ages():
    assert KNOWN_RANGES["All ages"] == (0, 100)
    assert KNOWN_RANGES["Adult ages"] == (18, 100)


def test_known_field_ranges_match_numeric_columns_by_name_in_any_case():
    df = pd.DataFrame({"Age": [30, 40], "page": [1, 2], "name": ["a", "b"]})
    assert known_field_ranges(df) == {"Age": "All ages"}
    assert known_field_ranges(pd.DataFrame({"age": ["thirty", "forty"]})) == {}


def test_outlier_bounds_skips_columns_with_a_range():
    assert "age" in outlier_bounds(RAW)
    assert "age" not in outlier_bounds(RAW, skip=AGE_RANGE)


def test_check_values_outside_a_range_must_become_blank():
    failures = check_cleaned_data(RAW, RAW, False, "nothing", AGE_RANGE)
    assert any("outside 0 to 100" in f for f in failures)
    assert check_cleaned_data(RAW, IN_RANGE, False, "nothing", AGE_RANGE) == []


def test_check_column_with_a_range_skips_the_outlier_setting():
    # 60 and 95 are IQR outliers but valid ages, so they stay.
    raw = pd.DataFrame({"age": [20.0, 21, 22, 22, 23, 24, 25, 60, 95]})
    for action in ("set_na", "winsorize"):
        assert check_cleaned_data(raw, raw, False, action, AGE_RANGE) == []


def test_report_ranges_table():
    report = cleaning_report(RAW, IN_RANGE, "nothing", AGE_RANGE)
    row = report["ranges"].iloc[0]
    assert (row["column"], row["low"], row["high"]) == ("age", 0, 100)
    assert (row["outside_before"], row["outside_after"], row["values_outside"]) == (2, 0, "150, 200")
    assert report["outliers"].empty


def test_quality_issues_list_values_outside_a_range_instead_of_outliers():
    issues = quality_issues(RAW, AGE_RANGE)
    assert "age: 2 values outside 0 to 100 (150, 200), to be set blank" in issues
    assert not any("outlier" in issue for issue in issues)


def test_steps_give_the_range_limits_and_set_na():
    steps = build_cleaning_steps(False, "winsorize", {}, AGE_RANGE)
    assert "Set values outside these valid ranges to NA" in steps
    assert "age: below 0 or above 100" in steps
    assert "valid ranges" not in build_cleaning_steps(False, "winsorize", {})


UNCHANGED = "```python\ndef data_cleaner(data_raw):\n    return data_raw.copy()\n```"
SET_OUTSIDE_TO_NA = (
    "```python\ndef data_cleaner(data_raw):\n"
    "    df = data_raw.copy()\n"
    "    df['age'] = df['age'].where(df['age'].between(0, 100))\n"
    "    return df\n```"
)


def test_agent_retries_until_values_outside_the_range_are_blank():
    agent = LightweightDataCleaningAgent(model=FakeListChatModel(responses=[UNCHANGED, SET_OUTSIDE_TO_NA]))
    agent.invoke_agent(data_raw=RAW, known_ranges=AGE_RANGE)
    assert agent.response["retry_count"] == 1
    assert agent.get_data_cleaner_error() is None
    assert agent.get_data_cleaned()["age"].isna().sum() == 3
    assert agent.get_cleaning_report()["ranges"].iloc[0]["outside_after"] == 0
