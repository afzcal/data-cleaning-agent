"""Streamlit interface for the Data Cleaning Agent."""

import json
import os
from datetime import date, datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.utils import KNOWN_RANGES, known_field_ranges, output_paths, quality_issues, quality_metrics

load_dotenv()

OUTLIER_OPTIONS = {"Nothing": "nothing", "Set as NA": "set_na", "Winsorize at 95%": "winsorize"}
RANGE_OPTIONS = {f"{name} ({low:g} to {high:g})": (low, high) for name, (low, high) in KNOWN_RANGES.items()}
NO_RANGE = "No range"
# Recent files: uploads are kept as copies in RECENT_DIR (the browser never says where a file
# lives); files opened by path are remembered by their path. recent.json lists both.
# Set RECENT_FILES_DIR to an empty value to turn this off (the Dockerfile does).
RECENT_DIR = os.getenv("RECENT_FILES_DIR", "recent_files")
RECENT_LIMIT = 5
# Opening a file by its path, and saving the cleaned data next to it, only make sense when
# the app runs on your own computer; the Dockerfile sets ALLOW_FILE_PATHS=0.
ALLOW_FILE_PATHS = os.getenv("ALLOW_FILE_PATHS", "1") == "1"
METRIC_LABELS = {
    "rows": "Rows", "columns": "Columns", "blank_cells": "Blank cells",
    "duplicate_rows": "Duplicate rows", "outliers": "Outliers (1.5 × IQR)",
}
CHECK_RULES = [
    "No row has more than half its fields blank",
    "Whole-number columns hold only whole numbers",
    "Blanks handled as set: kept, or filled with <column>_missing flags",
    "Outliers handled as set",
    "No values outside the known ranges",
    "Rows keep their original index",
    "Numbers and dates stored as text are converted as found",
]
# Before / after colors: series 2 and 1 of the Berkeley palette; they pass the
# colorblind and contrast checks on light and dark backgrounds.
WHEN_COLORS = alt.Scale(domain=["Before", "After"], range=["#EB6834", "#2A78D6"])


def blanks_dumbbell(columns_table: pd.DataFrame):
    """Blank cells per kept column, before and after, as dots joined by a line."""
    kept = columns_table[
        (columns_table["status"] == "kept")
        & ((columns_table["blanks_before"] > 0) | (columns_table["blanks_after"] > 0))
    ]
    if kept.empty:
        return None
    long = kept.melt(id_vars="column", value_vars=["blanks_before", "blanks_after"], var_name="when", value_name="blanks")
    long["when"] = long["when"].map({"blanks_before": "Before", "blanks_after": "After"})
    y = alt.Y("column:N", sort=kept.sort_values("blanks_before", ascending=False)["column"].tolist(), title=None)
    line = alt.Chart(kept).mark_rule(color="#C3C2B7", strokeWidth=2).encode(y=y, x="blanks_before:Q", x2="blanks_after:Q")
    encoding = dict(
        y=y,
        x=alt.X("blanks:Q", title="Blank cells", axis=alt.Axis(format="d", tickMinStep=1)),
        color=alt.Color("when:N", scale=WHEN_COLORS, legend=alt.Legend(title=None, orient="top")),
        tooltip=["column", "when", "blanks"],
    )
    # Before is a ring and After a dot inside it, so both show when the count didn't change.
    before = alt.Chart(long[long["when"] == "Before"]).mark_point(
        shape="circle", filled=False, size=220, strokeWidth=2.5, opacity=1
    ).encode(**encoding)
    after = alt.Chart(long[long["when"] == "After"]).mark_circle(size=90, opacity=1).encode(**encoding)
    # Streamlit counts the legend and axis in the height, so leave room for them.
    return (line + before + after).properties(height=60 * len(kept) + 100)


def before_after_boxplot(raw: pd.Series, cleaned: pd.Series):
    """Box plots of one column before and after, on one axis (whiskers at 1.5 × IQR)."""
    data = pd.concat([
        pd.DataFrame({"when": "Before", "value": pd.to_numeric(raw, errors="coerce").astype("float64")}),
        pd.DataFrame({"when": "After", "value": pd.to_numeric(cleaned, errors="coerce").astype("float64")}),
    ]).dropna()
    return alt.Chart(data).mark_boxplot(extent=1.5, size=28).encode(
        x=alt.X("value:Q", title=raw.name),
        y=alt.Y("when:N", sort=["Before", "After"], title=None),
        color=alt.Color("when:N", scale=WHEN_COLORS, legend=None),
    ).properties(height=150)

st.set_page_config(page_title="Data Cleaning Agent", page_icon="🧹", layout="wide")
st.title("🧹 Data Cleaning Agent")

# Settings
with st.sidebar:
    st.header("Settings")
    fill_missing = st.checkbox(
        "Fill missing values",
        value=False,
        help="Unchecked: blanks stay blank. Checked: blanks are filled, and a <column>_missing column marks which ones.",
    )
    outlier_label = st.selectbox(
        "Outliers",
        list(OUTLIER_OPTIONS),
        help="Outliers are values beyond 1.5 × IQR. Winsorize caps only the side that has them.",
    )
    user_instructions = st.text_area(
        "Custom instructions",
        placeholder="For example: trim extra spaces in text columns",
        help="Extra instructions for the agent. The settings above win if they conflict.",
    )
    clean_clicked = st.button("Clean data", type="primary", use_container_width=True)

# Upload, open by path, or pick a recent file; clear old results when a different file comes in
def load_recent():
    index = Path(RECENT_DIR) / "recent.json"
    if index.exists():
        try:
            return json.loads(index.read_text())
        except ValueError:
            return []
    # Before recent.json existed, uploads were only kept as copies.
    copies = sorted(Path(RECENT_DIR).glob("*.csv"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [{"path": str(f), "original": False,
             "opened": datetime.fromtimestamp(f.stat().st_mtime).strftime("%b %d, %H:%M")} for f in copies]


def remember(path, original):
    if not RECENT_DIR:
        return
    Path(RECENT_DIR).mkdir(exist_ok=True)
    entries = [e for e in load_recent() if e["path"] != str(path)]
    entries.insert(0, {"path": str(path), "original": original, "opened": datetime.now().strftime("%b %d, %H:%M")})
    (Path(RECENT_DIR) / "recent.json").write_text(json.dumps(entries[:RECENT_LIMIT], indent=1))


def open_path(path, original):
    st.session_state.picked = {"path": str(path), "original": original}
    st.session_state.uploader_key += 1  # empties the uploader, so the pick is used
    if original:
        remember(path, True)
    st.rerun()


st.session_state.setdefault("uploader_key", 0)
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"], key=f"uploader_{st.session_state.uploader_key}")
if uploaded_file:
    st.session_state.pop("picked", None)
    # Every upload gets its own id, so re-uploading an edited file with the same name and size
    # still clears the old results.
    file_key = uploaded_file.file_id
    if RECENT_DIR and st.session_state.get("saved_key") != file_key:
        Path(RECENT_DIR).mkdir(exist_ok=True)
        copy = Path(RECENT_DIR) / Path(uploaded_file.name).name
        copy.write_bytes(uploaded_file.getvalue())
        remember(copy, False)
        st.session_state.saved_key = file_key

if ALLOW_FILE_PATHS:
    path_col, button_col = st.columns([5, 1], vertical_alignment="bottom")
    typed = path_col.text_input(
        "Or open a CSV by its path on this computer",
        placeholder="/Users/you/data/survey.csv",
        help="Opened this way, the cleaned data can be saved next to the original file.",
    )
    if button_col.button("Open", use_container_width=True) and typed.strip():
        path = Path(typed.strip().strip("'\"")).expanduser()
        if path.is_file() and path.suffix.lower() == ".csv":
            open_path(path, True)
        else:
            st.error(f"No CSV file at {path}.")

if RECENT_DIR:
    recent = [e for e in load_recent() if Path(e["path"]).exists()][:RECENT_LIMIT]
    if recent:
        with st.container(border=True):
            st.markdown("**Recent files**")
            for e in recent:
                where = e["path"] if e["original"] else "copy of an upload"
                if st.button(f"{Path(e['path']).name} · {e['opened']}", key=f"recent_{e['path']}", help=where):
                    open_path(Path(e["path"]), e["original"])

picked = st.session_state.get("picked")
source, original_path = uploaded_file, None
if not uploaded_file and picked and Path(picked["path"]).exists():
    pick = Path(picked["path"])
    source = str(pick)
    file_key = ("path", str(pick), pick.stat().st_mtime)
    if picked["original"]:
        original_path = pick
        st.caption(f"Opened: {pick}")
    else:
        st.caption(f"Opened from recent files (a copy of an upload): {pick.name}")
if source is None:
    st.info("Upload a CSV file, open one by its path, or pick a recent one, to start.")
    st.stop()

if st.session_state.get("file_key") != file_key:
    st.session_state.file_key = file_key
    st.session_state.pop("agent", None)

try:
    df_raw = pd.read_csv(source)
except Exception as e:
    st.error(f"Couldn't read this file as a CSV: {e}")
    st.stop()
if df_raw.empty:
    st.error("This file has no rows.")
    st.stop()

# Raw data and the issues found in it
st.subheader("Raw data")
st.dataframe(df_raw.head(), hide_index=True)

# Known fields: columns whose name has a known valid range, with that range picked by default
known_ranges = {}
defaults = known_field_ranges(df_raw)
if defaults:
    st.markdown("**Known fields**")
    st.caption("Values outside a column's range are set blank, and the column skips the Outliers setting.")
    for column_ui, (col, default) in zip(st.columns(4), defaults.items()):
        options = list(RANGE_OPTIONS) + [NO_RANGE]
        default_label = next(label for label in RANGE_OPTIONS if label.startswith(f"{default} ("))
        picked = column_ui.selectbox(col, options, index=options.index(default_label), key=f"range_{col}")
        if picked != NO_RANGE:
            known_ranges[col] = RANGE_OPTIONS[picked]

st.markdown("**Issues found**")
# Worked out once per file and choice of ranges, not on every click (slow on large files).
issues_key = (file_key, tuple(sorted(known_ranges.items())))
if st.session_state.get("issues_key") != issues_key:
    st.session_state.issues = quality_issues(df_raw, known_ranges)
    st.session_state.issues_key = issues_key
issues = st.session_state.issues
# "\$" keeps Streamlit from reading text between two dollar signs as math.
st.markdown("\n".join(f"- {issue}".replace("$", "\\$") for issue in issues) if issues else "No issues found.")

# Run the agent only when "Clean data" is clicked; keep the result between clicks
if clean_clicked:
    if not os.getenv("OPENAI_API_KEY"):
        st.error("No OpenAI API key found. Set OPENAI_API_KEY in .env (with Docker, pass --env-file .env).")
        st.stop()
    with st.spinner("Cleaning..."):
        try:
            # Hard limits, so one run can't hang or spend more than expected.
            agent = LightweightDataCleaningAgent(model=ChatOpenAI(model="gpt-4o-mini", temperature=0, max_tokens=2000, timeout=90, max_retries=0), log=True)
            agent.invoke_agent(
                data_raw=df_raw,
                user_instructions=user_instructions.strip() or None,
                fill_missing=fill_missing,
                outlier_action=OUTLIER_OPTIONS[outlier_label],
                known_ranges=known_ranges,
            )
            st.session_state.agent = agent
        except Exception as e:
            st.session_state.pop("agent", None)
            st.error(f"The agent couldn't run: {e}")

agent = st.session_state.get("agent")
if agent is None:
    st.stop()

# Results, worked out once per run of the agent rather than on every click (slow on large files)
if st.session_state.get("results_for") is not agent:
    st.session_state.results = {"df_cleaned": agent.get_data_cleaned()}
    st.session_state.results_for = agent
results = st.session_state.results
error = agent.get_data_cleaner_error()
df_cleaned = results["df_cleaned"]
if error and df_cleaned.empty:
    st.error(f"The agent couldn't produce cleaned data after {agent.response['retry_count']} retries: {error}")
    st.stop()
if error:
    st.warning(f"Some checks still failed after the retries: {error}")
else:
    st.success("Done!")

settings_used = {value: label for label, value in OUTLIER_OPTIONS.items()}
ranges_used = ", ".join(
    f"{col} {low:g} to {high:g}" for col, (low, high) in agent.response["known_ranges"].items()
) or "none"
st.caption(
    f"Results for: Fill missing values {'checked' if agent.response['fill_missing'] else 'unchecked'} · "
    f"Outliers: {settings_used[agent.response['outlier_action']]} · Known ranges: {ranges_used}"
)

if original_path:
    # Save next to the original; never over it. Ask before replacing an earlier output.
    target, versioned = output_paths(original_path, date.today())

    def save(path):
        if path.resolve() != original_path.resolve():
            df_cleaned.to_csv(path, index=False)
            st.success(f"Saved {path}")

    if not target.exists():
        if st.button(f"Save as {target.name} next to the original", type="primary"):
            save(target)
    else:
        st.warning(f"{target.name} already exists next to the original. Replace it, or save a new version?")
        replace_col, version_col = st.columns(2)
        if replace_col.button(f"Replace {target.name}"):
            save(target)
        if version_col.button(f"Save as {versioned.name}", type="primary"):
            save(versioned)

overview_tab, data_tab, changes_tab, report_tab, code_tab = st.tabs(
    ["Overview", "Cleaned data", "What changed", "Report", "Code"]
)
if "report" not in results:
    results.update(
        report=agent.get_cleaning_report(), before=quality_metrics(df_raw), after=quality_metrics(df_cleaned),
        csv=df_cleaned.to_csv(index=False),
    )
report, before, after = results["report"], results["before"], results["after"]

with overview_tab:
    for column_ui, (key, label) in zip(st.columns(len(METRIC_LABELS)), METRIC_LABELS.items()):
        change = after[key] - before[key]
        column_ui.metric(
            label,
            after[key],
            delta=change or None,
            delta_color="off" if key in ("rows", "columns") else "inverse",
            help=f"Before cleaning: {before[key]}",
        )
    st.markdown("**Blank cells per column, before and after**")
    chart = blanks_dumbbell(report["columns"])
    if chart is None:
        st.write("No blanks in the kept columns.")
    else:
        st.altair_chart(chart, use_container_width=True)
    dropped = report["columns"][report["columns"]["status"] == "dropped"]
    if not dropped.empty:
        st.caption("Dropped columns: " + ", ".join(
            f"{row.column} ({int(row.blanks_before)} blank)" for row in dropped.itertuples()
        ))

with data_tab:
    st.write(f"Shape: {df_cleaned.shape[0]} rows × {df_cleaned.shape[1]} columns")
    st.dataframe(df_cleaned, hide_index=True)
    st.download_button(
        "Download Cleaned Data",
        data=results["csv"],
        file_name="cleaned_data.csv",
        mime="text/csv",
    )

with changes_tab:
    changes = report["changes"]
    cells, rows_removed = changes["cells_changed"], changes["rows_removed"]
    st.write(
        f"Rows removed: {len(rows_removed)} · Columns removed: {len(changes['columns_removed'])} · "
        f"Cells changed: {len(cells)}"
    )
    if changes["columns_removed"]:
        st.caption("Columns removed: " + ", ".join(map(str, changes["columns_removed"])))
    if changes["columns_added"]:
        st.caption("Columns added: " + ", ".join(map(str, changes["columns_added"])))
    if cells.empty:
        st.write("No cell changed.")
    else:
        counts = cells["column"].value_counts().rename_axis("column").reset_index(name="cells")
        most = int(counts["cells"].max())
        ticks = list(range(0, most + 1, max(1, -(-most // 8))))  # whole numbers only, at most about 8
        st.markdown("**Changed cells per column**")
        st.altair_chart(
            alt.Chart(counts).mark_bar(color="#2A78D6", cornerRadiusEnd=4).encode(
                x=alt.X("cells:Q", title="Cells changed", axis=alt.Axis(format="d", values=ticks)),
                y=alt.Y("column:N", sort="-x", title=None),
                tooltip=["column", "cells"],
            ).properties(height=40 * len(counts) + 60),
            use_container_width=True,
        )
        st.markdown("**Changed cells** (row 1 is the first row of data in the file)")
        st.dataframe(cells, hide_index=True)
    if not rows_removed.empty:
        with st.expander(f"Rows removed ({len(rows_removed)})"):
            st.dataframe(rows_removed)

with report_tab:
    st.markdown("**Checks**")
    if error:
        st.error("Failed after the retries:\n" + "\n".join(
            f"- {failure}" for failure in error.removeprefix("Checks failed: ").split("; ")
        ))
    else:
        st.success(f"All {len(CHECK_RULES)} checks passed.")
    st.caption(" · ".join(CHECK_RULES))

    st.markdown(f"**Columns** (rows: {report['rows_before']} → {report['rows_after']})")
    st.dataframe(report["columns"], hide_index=True)

    if not report["ranges"].empty:
        st.markdown("**Known ranges**")
        st.dataframe(report["ranges"], hide_index=True)

    st.markdown("**Outliers**")
    if report["outliers"].empty:
        st.write("No outliers found.")
    else:
        st.dataframe(report["outliers"], hide_index=True)
        for row in report["outliers"].itertuples():
            flagged, total = row.n_low + row.n_high, int(df_raw[row.column].notna().sum())
            if flagged / total > 0.05:
                st.info(
                    f"{row.column}: {flagged} of {total} values ({flagged / total:.0%}) are outliers. "
                    "With more than 5% flagged, winsorizing at 95% can't cap them all; Set as NA may suit this column better."
                )

    numeric = [c for c in df_raw.select_dtypes("number").columns if c in df_cleaned.columns]
    st.markdown("**Distribution before and after**")
    if not numeric:
        st.write("No numeric columns.")
    else:
        picked = st.selectbox("Column", numeric)
        st.altair_chart(before_after_boxplot(df_raw[picked], df_cleaned[picked]), use_container_width=True)

with code_tab:
    st.markdown("**Steps the agent was given**")
    st.code(agent.get_cleaning_steps() or "", language=None, wrap_lines=True)
    st.markdown("**The code it wrote**")
    st.code(agent.get_data_cleaner_function() or "", language="python")
    st.caption(f"Retries used: {agent.response['retry_count']} of {agent.response['max_retries']}.")
