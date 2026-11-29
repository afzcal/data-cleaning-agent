import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from data_cleaning_agent.data_cleaning_agent import (
    OUTLIER_ACTIONS,
    LightweightDataCleaningAgent,
    build_cleaning_steps,
)


def test_steps_fill_off_keeps_blanks():
    steps = build_cleaning_steps(fill_missing=False, outlier_action="nothing")
    assert "Leave missing values" in steps
    assert "_missing" not in steps


def test_steps_fill_on_flags_and_unknown():
    steps = build_cleaning_steps(fill_missing=True, outlier_action="nothing")
    for phrase in ("_missing", "mean", "Unknown"):
        assert phrase in steps


BOUNDS = {
    "age": {"lower": 17.0, "upper": 39.0, "n_low": 0, "n_high": 2, "cap_low": None, "cap_high": 157},
    "score": {"lower": 70.0, "upper": 102.0, "n_low": 1, "n_high": 1, "cap_low": 64.6, "cap_high": 123.6},
}


def test_steps_outlier_actions():
    assert "Leave outliers unchanged" in build_cleaning_steps(False, "nothing", BOUNDS)
    set_na = build_cleaning_steps(False, "set_na", BOUNDS)
    assert "to NA" in set_na and "above 39" in set_na and "below 70" in set_na
    winsorize = build_cleaning_steps(False, "winsorize", BOUNDS)
    for phrase in ("95th percentile", "5th percentile", "every other value", ".clip(",
                   "age: lower=None, upper=157", "score: lower=64.6, upper=123.6"):
        assert phrase in winsorize


def test_steps_without_outliers_change_nothing():
    for action in ("set_na", "winsorize"):
        assert "No column has outliers" in build_cleaning_steps(False, action, {})


def test_steps_always_forbid_inplace_and_round_whole_numbers():
    for fill_missing in (False, True):
        for action in OUTLIER_ACTIONS:
            steps = build_cleaning_steps(fill_missing, action)
            assert "inplace=True" in steps
            assert "whole" in steps
            assert "Keep column names as they are" in steps


def test_invoke_agent_rejects_unknown_outlier_action():
    agent = LightweightDataCleaningAgent(model=FakeListChatModel(responses=["unused"]))
    with pytest.raises(ValueError):
        agent.invoke_agent(data_raw=pd.DataFrame({"x": [1, 2]}), outlier_action="drop")
