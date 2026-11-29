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


def test_steps_outlier_actions():
    assert "Leave outliers unchanged" in build_cleaning_steps(False, "nothing")
    assert "to NA" in build_cleaning_steps(False, "set_na")
    winsorize = build_cleaning_steps(False, "winsorize")
    assert "95th percentile" in winsorize
    assert "5th percentile" in winsorize
    assert "every other value" in winsorize
    assert ".clip(" in winsorize


def test_steps_always_forbid_inplace_and_round_whole_numbers():
    for fill_missing in (False, True):
        for action in OUTLIER_ACTIONS:
            steps = build_cleaning_steps(fill_missing, action)
            assert "inplace=True" in steps
            assert "whole" in steps


def test_invoke_agent_rejects_unknown_outlier_action():
    agent = LightweightDataCleaningAgent(model=FakeListChatModel(responses=["unused"]))
    with pytest.raises(ValueError):
        agent.invoke_agent(data_raw=pd.DataFrame({"x": [1, 2]}), outlier_action="drop")
