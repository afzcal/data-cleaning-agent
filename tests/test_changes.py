import numpy as np
import pandas as pd

from data_cleaning_agent.data_cleaning_agent import OUTLIER_ACTIONS, build_cleaning_steps
from data_cleaning_agent.utils import check_cleaned_data, cleaning_changes, cleaning_report

RAW = pd.DataFrame({
    "name": ["a", "b", "c", "d"],
    "age": [28.0, np.nan, 45.0, 200.0],
    "city": ["x", "y", np.nan, "w"],
})


def changed_cells(raw, cleaned):
    cells = cleaning_changes(raw, cleaned)["cells_changed"]
    return {(r.row, r.column, r.before, r.after) for r in cells.itertuples()}


def test_changes_blank_to_zero_is_a_change():
    cleaned = RAW.assign(age=[28.0, 0.0, 45.0, 200.0])
    assert changed_cells(RAW, cleaned) == {(1, "age", "blank", "0")}


def test_changes_list_a_capped_value_before_and_after():
    cleaned = RAW.assign(age=[28.0, np.nan, 45.0, 157.0])
    assert changed_cells(RAW, cleaned) == {(3, "age", "200", "157")}


def test_changes_ignore_type_only_differences():
    cleaned = RAW.convert_dtypes()  # 28.0 -> 28 (Int64), NaN -> <NA>, object -> string
    assert changed_cells(RAW, cleaned) == set()


def test_changes_list_removed_rows_and_columns():
    cleaned = RAW.drop(index=[1]).drop(columns=["city"])
    changes = cleaning_changes(RAW, cleaned)
    assert changes["rows_removed"].index.tolist() == [1]
    assert changes["columns_removed"] == ["city"]
    assert changes["cells_changed"].empty


def test_changes_skip_added_flag_columns():
    cleaned = RAW.assign(age_missing=RAW["age"].isna())
    changes = cleaning_changes(RAW, cleaned)
    assert changes["cells_changed"].empty
    assert changes["columns_added"] == ["age_missing"]


def test_report_includes_the_changes():
    cleaned = RAW.assign(age=[28.0, np.nan, 45.0, 157.0])
    assert len(cleaning_report(RAW, cleaned, "nothing")["changes"]["cells_changed"]) == 1


def test_check_rejects_a_renumbered_index():
    duplicated = RAW.iloc[[0, 2, 3]].set_axis([0, 1, 1])
    renamed = RAW.set_axis([0, 1, 2, 9])
    for cleaned in (duplicated, renamed):
        failures = check_cleaned_data(RAW, cleaned, False, "nothing")
        assert any("row index" in f for f in failures)


def test_index_survives_the_dict_round_trip():
    dropped = RAW.drop(index=[1])
    assert pd.DataFrame.from_dict(dropped.to_dict()).index.tolist() == [0, 2, 3]


def test_steps_keep_the_row_index():
    for action in OUTLIER_ACTIONS:
        assert "reset_index()" in build_cleaning_steps(False, action)


def test_changes_show_filled_means_rounded():
    cleaned = RAW.assign(age=[28.0, 91.1470588235294, 45.0, 200.0])
    assert changed_cells(RAW, cleaned) == {(1, "age", "blank", "91.1471")}
