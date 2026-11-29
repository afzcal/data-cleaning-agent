import numpy as np
import pandas as pd
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from data_cleaning_agent import LightweightDataCleaningAgent

# Code the fake LLM "writes". The first response is the generated code; later ones are the fixes.
UNCHANGED = "```python\ndef data_cleaner(data_raw):\n    return data_raw.copy()\n```"
DROP_MOSTLY_BLANK_ROWS = (
    "```python\ndef data_cleaner(data_raw):\n"
    "    df = data_raw.copy()\n"
    "    return df[df.isna().sum(axis=1) <= df.shape[1] / 2]\n```"
)
RETURNS_NONE = "```python\ndef data_cleaner(data_raw):\n    return None\n```"

RAW = pd.DataFrame({
    "name": ["a", "b", "c", "d"],
    "age": [28.0, np.nan, 45.0, 30.0],
    "city": ["x", np.nan, "z", "w"],
})


def run_agent(responses, raw=RAW):
    agent = LightweightDataCleaningAgent(model=FakeListChatModel(responses=responses))
    agent.invoke_agent(data_raw=raw)
    return agent


def test_failed_check_goes_to_fix_then_passes():
    agent = run_agent([UNCHANGED, DROP_MOSTLY_BLANK_ROWS])
    assert agent.response["retry_count"] == 1
    assert agent.get_data_cleaner_error() is None
    assert len(agent.get_data_cleaned()) == 3
    report = agent.get_cleaning_report()
    assert (report["rows_before"], report["rows_after"]) == (4, 3)


def test_returning_none_is_a_check_failure():
    agent = run_agent([RETURNS_NONE])
    assert agent.response["retry_count"] == 3
    assert agent.get_data_cleaner_error().startswith("Checks failed")


def test_whole_numbers_come_back_as_integers():
    raw = pd.DataFrame({"name": ["a", "b", "c"], "age": [28.0, np.nan, 45.0]})
    agent = run_agent([UNCHANGED], raw=raw)
    assert agent.get_data_cleaned()["age"].dtype == "Int64"
