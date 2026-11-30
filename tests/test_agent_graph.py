import numpy as np
import pandas as pd
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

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


def recording_llm(responses):
    """A fake LLM that answers with the next canned response and records every prompt."""
    prompts, queue = [], list(responses)

    def respond(prompt):
        prompts.append(prompt.to_string() if hasattr(prompt, "to_string") else str(prompt))
        return queue.pop(0)

    return RunnableLambda(respond), prompts


def test_fix_prompt_includes_the_cleaning_steps():
    llm, prompts = recording_llm([UNCHANGED, DROP_MOSTLY_BLANK_ROWS])
    agent = LightweightDataCleaningAgent(model=llm)
    agent.invoke_agent(data_raw=RAW, user_instructions="trim extra spaces")
    assert agent.response["retry_count"] == 1
    fix_prompt = prompts[1]
    assert "Fix the broken" in fix_prompt
    for phrase in ("Leave missing values as they are", "Remove duplicate rows", "trim extra spaces"):
        assert phrase in fix_prompt


def test_cleaning_steps_are_kept_in_the_response():
    agent = run_agent([UNCHANGED])
    steps = agent.get_cleaning_steps()
    assert steps.startswith("1. ") and "Remove duplicate rows" in steps


def test_what_changed_matches_rows_through_the_graph():
    agent = run_agent([DROP_MOSTLY_BLANK_ROWS])
    assert agent.get_data_cleaned().index.tolist() == [1, 3, 4]  # rows are numbered from 1
    changes = agent.get_cleaning_report()["changes"]
    assert changes["rows_removed"].index.tolist() == [2]
    assert changes["cells_changed"].empty
