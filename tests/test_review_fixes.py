"""Tests for the fixes from the plan-c final review, each from the reviewer's failing input."""
import numpy as np
import pandas as pd
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.data_cleaning_agent import build_cleaning_steps
from data_cleaning_agent.utils import check_cleaned_data, cleaning_changes, quality_issues, text_number_columns

MESSY = pd.read_csv("data/messy_types.csv")
RAW = pd.DataFrame({"name": ["a", "b", "c", "d"], "age": [28.0, np.nan, 45.0, 30.0], "city": ["x", np.nan, "z", "w"]})
DROP_MOSTLY_BLANK = (
    "```python\ndef data_cleaner(data_raw):\n    df = data_raw.copy()\n"
    "    return df[df.isna().sum(axis=1) <= df.shape[1] / 2]\n```"
)
DROP_AND_RESET = (
    "```python\ndef data_cleaner(data_raw):\n    df = data_raw.copy()\n"
    "    return df[df.isna().sum(axis=1) <= df.shape[1] / 2].reset_index(drop=True)\n```"
)


def money(values):
    return [f"${v:,}" if isinstance(v, int) else v for v in values]


def test_agent_numbers_rows_from_1_so_a_reset_index_is_caught():
    agent = LightweightDataCleaningAgent(model=FakeListChatModel(responses=[DROP_AND_RESET, DROP_MOSTLY_BLANK]))
    agent.invoke_agent(data_raw=RAW)
    assert agent.response["retry_count"] == 1  # the reset index failed the check, the fix passed
    assert agent.get_data_cleaned().index.tolist() == [1, 3, 4]
    assert agent.get_cleaning_report()["changes"]["rows_removed"].index.tolist() == [2]


def test_text_number_columns_skip_commas_that_are_not_thousands_separators():
    df = pd.DataFrame({
        "choices": ["1,3", "1,2,5", "2,4"],
        "eu_decimal": ["3,5", "4,25", "2,0"],
        "eu_money": ["€1.234,56", "€999,99", "€12,50"],
        "us_money": ["$1,234.50", "$52,000", "$999"],
    })
    assert list(text_number_columns(df)) == ["us_money"]


def test_check_fails_when_a_column_to_convert_is_dropped():
    converted = MESSY.copy()
    converted["discount"] = pd.to_numeric(converted["discount"].str.rstrip("%"), errors="coerce") / 100
    converted["joined"] = pd.to_datetime(converted["joined"], format="%Y-%m-%d", errors="coerce")
    failures = check_cleaned_data(MESSY, converted.drop(columns=["salary"]), False, "nothing")
    assert any("Column 'salary' was removed" in f for f in failures)
    failures = check_cleaned_data(MESSY, converted.drop(columns=["joined"]).assign(
        salary=pd.to_numeric(MESSY["salary"].str.replace(r"[$,]", "", regex=True), errors="coerce")), False, "nothing")
    assert any("Column 'joined' was removed" in f for f in failures)


def test_check_allows_removing_duplicates_that_conversion_creates():
    raw = pd.DataFrame({"name": ["a", "a", "b"], "pay": ["$52,000", "$52000", "$61,000"]})
    cleaned = raw.assign(pay=[52000.0, 52000.0, 61000.0]).drop_duplicates()
    assert check_cleaned_data(raw, cleaned, False, "nothing") == []


def test_check_allows_removing_rows_that_conversion_leaves_mostly_blank():
    n = 20
    raw = pd.DataFrame({
        "name": [f"p{i}" for i in range(n)],
        "pay": money(list(range(1000, 1000 + n - 1)) + ["n.a."]),
        "b": [1.0] * (n - 1) + [np.nan],
        "c": [2.0] * (n - 1) + [np.nan],
    })
    assert "pay" in text_number_columns(raw)
    cleaned = raw.assign(pay=pd.to_numeric(raw["pay"].str.replace(r"[$,]", "", regex=True), errors="coerce")).iloc[:-1]
    assert check_cleaned_data(raw, cleaned, False, "nothing") == []


def test_fill_step_says_how_date_columns_are_filled():
    steps = build_cleaning_steps(True, "nothing")
    assert "date columns with the median date" in steps


def test_changes_list_small_edits_on_large_numbers():
    raw = pd.DataFrame({"pay": [120000.0, 52000.0]})
    cleaned = raw.assign(pay=[120001.0, 52000.0])
    assert cleaning_changes(raw, cleaned)["cells_changed"]["after"].tolist() == ["120001"]


def test_issues_list_values_that_wont_convert():
    raw = pd.DataFrame({
        "amount": money([100 + i for i in range(19)] + ["($300)"]),
        "day": ["2024-01-%02d" % (i + 1) for i in range(19)] + ["15/03/2024"],
    })
    issues = quality_issues(raw)
    assert any(i.startswith("amount: numbers stored as text") and '"($300)" won\'t convert' in i for i in issues)
    assert any(i.startswith("day: dates stored as text") and '"15/03/2024" won\'t convert' in i for i in issues)


def test_repeated_row_labels_are_caught_before_the_hand_off():
    from data_cleaning_agent.utils import execute_agent_code

    raw = pd.DataFrame({"age": [30, 40, 50]}, index=[1, 2, 3])
    code = "def data_cleaner(data_raw):\n    import pandas as pd\n    return pd.concat([data_raw, data_raw.loc[[2]]])"
    out = execute_agent_code({"data_raw": raw.to_dict(), "code": code}, "data_raw", "code", "data_cleaned", "error",
                             "data_cleaner")
    assert out["data_cleaned"] is None
    assert "row label" in (out["error"] or "")
