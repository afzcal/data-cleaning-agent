from datetime import date
from pathlib import Path

from data_cleaning_agent.utils import output_paths

DAY = date(2026, 11, 29)


def test_output_paths_sit_next_to_the_original(tmp_path):
    original = tmp_path / "survey.csv"
    target, versioned = output_paths(original, DAY)
    assert target == tmp_path / "survey_cleaned.csv"
    assert versioned == tmp_path / "survey_cleaned-v2-20261129.csv"


def test_output_paths_take_the_next_free_version_across_dates(tmp_path):
    original = tmp_path / "survey.csv"
    for name in ("survey_cleaned.csv", "survey_cleaned-v2-20261128.csv", "survey_cleaned-v3-20261129.csv"):
        (tmp_path / name).write_text("x")
    _, versioned = output_paths(original, DAY)
    assert versioned.name == "survey_cleaned-v4-20261129.csv"


def test_output_paths_never_name_the_original(tmp_path):
    original = tmp_path / "survey_cleaned.csv"
    target, versioned = output_paths(original, DAY)
    assert Path(original) not in (target, versioned)
