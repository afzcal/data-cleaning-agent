import numpy as np
import pandas as pd

from data_cleaning_agent.data_cleaning_agent import build_cleaning_steps
from data_cleaning_agent.utils import (
    check_cleaned_data,
    cleaning_changes,
    cleaning_report,
    date_columns,
    outlier_bounds,
    quality_issues,
    quality_metrics,
    text_number_columns,
    to_number,
)

RAW = pd.read_csv("data/messy_types.csv")


def converted(raw=RAW):
    out = raw.copy()
    out["salary"] = pd.to_numeric(out["salary"].str.replace(r"[\s,$]", "", regex=True), errors="coerce")
    out["discount"] = pd.to_numeric(out["discount"].str.replace(r"[\s%]", "", regex=True), errors="coerce") / 100
    out["joined"] = pd.to_datetime(out["joined"], format="%Y-%m-%d", errors="coerce")
    return out


def test_text_number_columns_finds_currency_and_percent():
    found = text_number_columns(RAW)
    assert set(found) == {"salary", "discount"}
    assert found["salary"]["strip"] == ["$", ","]
    assert found["discount"]["strip"] == ["%"]


def test_text_number_columns_skips_leading_zeros_and_words():
    df = pd.DataFrame({"zip": ["02139", "10001", "94103"], "name": ["a", "b", "c"], "id": ["A1", "B2", "C3"]})
    assert text_number_columns(df) == {}


def test_date_columns_needs_one_clear_format():
    # joined is ISO; signup's days are all 12 or less, so month/day vs day/month is ambiguous
    assert date_columns(RAW) == {"joined": "%Y-%m-%d"}
    clear = pd.DataFrame({"d": ["01/15/2024", "02/20/2024", "03/25/2024"]})
    assert date_columns(clear) == {"d": "%m/%d/%Y"}


def test_check_converted_columns_hold_the_numbers_and_dates():
    assert check_cleaned_data(RAW, converted(), False, "nothing") == []
    failures = check_cleaned_data(RAW, RAW, False, "nothing")
    for col in ("salary", "discount", "joined"):
        assert any(f"Column '{col}'" in f for f in failures)
    wrong = converted().assign(salary=lambda d: d["salary"] / 1000)
    assert any("Column 'salary'" in f for f in check_cleaned_data(RAW, wrong, False, "nothing"))


def test_percentages_become_proportions():
    assert to_number(pd.Series(["10%", "15%", None])).tolist()[:2] == [0.1, 0.15]
    assert to_number(pd.Series(["$52,000", "$61,500"])).tolist() == [52000.0, 61500.0]


def test_check_wants_percentages_as_proportions():
    as_percent = converted().assign(discount=lambda d: d["discount"] * 100)
    assert any("Column 'discount'" in f for f in check_cleaned_data(RAW, as_percent, False, "nothing"))


def test_check_rejects_blanking_values_that_convert():
    blanked = converted().assign(salary=np.nan)
    assert any("Column 'salary'" in f for f in check_cleaned_data(RAW, blanked, False, "nothing"))


def test_steps_name_the_columns_and_the_conversion():
    steps = build_cleaning_steps(False, "nothing", text_numbers=text_number_columns(RAW), dates=date_columns(RAW))
    assert 'salary (remove "$", ",")' in steps
    assert 'discount (remove "%", then divide the values that had a % sign by 100: 10% becomes 0.1)' in steps
    assert 'joined: format "%Y-%m-%d"' in steps
    assert steps.splitlines()[0].startswith("1. Before changing anything, find the whole-number columns")


def test_issues_mention_text_numbers_and_dates():
    issues = quality_issues(RAW)
    assert 'salary: numbers stored as text (for example "$52,000"), to be converted' in issues
    assert 'discount: percentages stored as text (for example "10%"), to be converted to proportions (10% becomes 0.1)' in issues
    assert 'joined: dates stored as text (for example "2024-01-15"), to be converted' in issues


def test_format_only_conversion_is_not_a_change():
    assert cleaning_changes(RAW, converted())["cells_changed"].empty


CONVERT_CODE = '''```python
def data_cleaner(data_raw):
    import pandas as pd
    df = data_raw.copy()
    df["salary"] = pd.to_numeric(df["salary"].str.replace(r"[\\s,$]", "", regex=True), errors="coerce")
    df["discount"] = pd.to_numeric(df["discount"].str.replace(r"[\\s%]", "", regex=True), errors="coerce") / 100
    df["joined"] = pd.to_datetime(df["joined"], format="%Y-%m-%d", errors="coerce")
    return df
```'''


def test_converted_types_survive_the_graph():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from data_cleaning_agent import LightweightDataCleaningAgent

    agent = LightweightDataCleaningAgent(model=FakeListChatModel(responses=[CONVERT_CODE]))
    agent.invoke_agent(data_raw=RAW)
    assert agent.get_data_cleaner_error() is None and agent.response["retry_count"] == 0
    cleaned = agent.get_data_cleaned()
    assert cleaned["salary"].dtype == "Int64" and cleaned.loc[1, "salary"] == 52000
    assert pd.api.types.is_datetime64_any_dtype(cleaned["joined"])
    assert agent.get_cleaning_report()["changes"]["cells_changed"].empty


def with_big_salary():
    """messy_types.csv with Cal's salary at "$900,000", a high outlier once converted."""
    raw = RAW.copy()
    raw.loc[2, "salary"] = "$900,000"
    return raw


def test_steps_give_outlier_limits_for_converted_columns():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from data_cleaning_agent import LightweightDataCleaningAgent

    agent = LightweightDataCleaningAgent(model=FakeListChatModel(responses=[CONVERT_CODE] * 4))
    agent.invoke_agent(data_raw=with_big_salary(), outlier_action="set_na", max_retries=0)
    assert "salary: below 39550 or above 91150" in agent.get_cleaning_steps()


def test_check_treats_outliers_in_converted_columns():
    from data_cleaning_agent.utils import with_conversions

    raw = with_big_salary()
    untreated = converted(raw)
    assert any("Outliers in column 'salary'" in f for f in check_cleaned_data(raw, untreated, False, "set_na"))
    set_na = untreated.assign(salary=untreated["salary"].where(untreated["salary"] < 900000))
    assert check_cleaned_data(raw, set_na, False, "set_na") == []
    cap = outlier_bounds(with_conversions(raw))["salary"]["cap_high"]
    winsorized = untreated.assign(salary=untreated["salary"].clip(upper=cap))
    assert check_cleaned_data(raw, winsorized, False, "winsorize") == []


def test_issues_metrics_and_report_count_outliers_in_converted_columns():
    raw = with_big_salary()
    assert "salary: 1 high outlier (above 91150)" in quality_issues(raw)
    assert quality_metrics(raw)["outliers"] == 1
    report = cleaning_report(raw, converted(raw), "set_na")
    assert report["outliers"].set_index("column").loc["salary", "max_before"] == 900000


def test_conversion_message_names_the_first_wrong_value():
    def message(cleaned):
        return next(f for f in check_cleaned_data(RAW, cleaned, False, "nothing") if "should hold the numbers" in f)

    assert message(converted().assign(discount=lambda d: d["discount"] * 100)).endswith(
        'Row 0: "10%" should be 0.1, got 10.')
    assert message(converted().assign(salary=RAW["salary"])).endswith('Row 0: "$52,000" should be 52000, got "$52,000".')
    assert message(converted().assign(salary=np.nan)).endswith('Row 0: "$52,000" should be 52000, got blank.')
