# Utility functions for lightweight data cleaning agent

import re
import math
import logging
from collections import Counter
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from langchain_core.output_parsers import BaseOutputParser

logger = logging.getLogger(__name__)


class PythonOutputParser(BaseOutputParser):
    """Extract Python code from LLM responses."""
    
    def parse(self, text: str):
        """Extract code from ```python``` blocks or return text as-is."""
        python_code_match = re.search(r'```python(.*?)```', text, re.DOTALL)
        if python_code_match:
            return python_code_match.group(1).strip()
        return text


def get_dataframe_summary(df: pd.DataFrame) -> str:
    """
    Generate a simple summary of a DataFrame for the LLM.
    
    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to summarize.
    
    Returns
    -------
    str
        A text summary of the DataFrame.
    """
    missing_stats = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
    missing_summary = "\n".join([f"{col}: {val:.2f}%" for col, val in missing_stats.items()])
    
    column_types = "\n".join([f"{col}: {dtype}" for col, dtype in df.dtypes.items()])
    
    summary = f"""
        Dataset Summary:
        ----------------
        Column Data Types:
        {column_types}

        Missing Value Percentage:
        {missing_summary}"""

    return summary.strip()


def execute_agent_code(state, data_key, code_snippet_key, result_key, error_key, agent_function_name):
    """
    Execute the generated agent code on the data.
    
    Parameters
    ----------
    state : dict
        The current state containing data and code.
    data_key : str
        Key in state where the input data is stored.
    code_snippet_key : str
        Key in state where the generated code is stored.
    result_key : str
        Key to store the result in.
    error_key : str
        Key to store any error message in.
    agent_function_name : str
        Name of the function to execute from the generated code.
    
    Returns
    -------
    dict
        Dictionary with result and error keys.
    """
    logger.info("Executing agent code")
    
    data = state.get(data_key)
    agent_code = state.get(code_snippet_key)
    df = pd.DataFrame.from_dict(data)
    
    # Load and run the LLM-generated code. Any failure, including code that
    # doesn't load, becomes an error for the fix step instead of a crash.
    # Note: exec() can be risky - only use with trusted LLM-generated code
    agent_error = None
    result = None
    try:
        local_vars = {}
        global_vars = {}
        exec(agent_code, global_vars, local_vars)

        agent_function = local_vars.get(agent_function_name)
        if not agent_function or not callable(agent_function):
            raise ValueError(f"Function '{agent_function_name}' not found in generated code.")

        output = agent_function(df)
        if isinstance(output, pd.DataFrame):
            # The data passes between steps as a dict keyed by row label, which would keep only
            # one of two rows that share a label, so repeated labels are caught here.
            repeated = output.index[output.index.duplicated()].unique().tolist()
            if repeated:
                raise ValueError(
                    f"rows share a row label ({', '.join(map(str, repeated[:3]))}); keep the original row "
                    "index, and don't add or copy rows."
                )
            repeated = output.columns[output.columns.duplicated()].unique().tolist()
            if repeated:
                raise ValueError(
                    f"columns share a column name ({', '.join(map(str, repeated[:3]))}); give each column its "
                    "own name (flag columns are named <column>_missing)."
                )
            output = output.to_dict()
        result = output
    except Exception as e:
        logger.error(f"Execution failed: {e}")
        agent_error = f"An error occurred during data cleaning: {str(e)}"
    
    return {result_key: result, error_key: agent_error}


def fix_agent_code(state, code_snippet_key, error_key, llm, prompt_template, function_name, retry_count_key="retry_count",
                   cleaning_steps=""):
    """
    Fix errors in the generated agent code using the LLM.
    
    Parameters
    ----------
    state : dict
        The current state containing code and error information.
    code_snippet_key : str
        Key in state where the broken code is stored.
    error_key : str
        Key in state where the error message is stored.
    llm : LLM
        The language model to use for fixing the code.
    prompt_template : str
        Template for the fix prompt (should have {code_snippet}, {error}, {function_name} placeholders).
    function_name : str
        Name of the function being fixed.
    retry_count_key : str, optional
        Key in state for tracking retry count. Defaults to "retry_count".
    cleaning_steps : str, optional
        The steps the code was written from, for a {cleaning_steps} placeholder, so a fix
        can't quietly drop one.
    
    Returns
    -------
    dict
        Dictionary with updated code, cleared error, and incremented retry count.
    """
    logger.info("Fixing agent code")
    logger.debug(f"Retry count: {state.get(retry_count_key)}")
    
    code_snippet = state.get(code_snippet_key)
    error_message = state.get(error_key)
    
    # Create the fix prompt
    prompt = prompt_template.format(
        code_snippet=code_snippet,
        error=error_message,
        function_name=function_name,
        cleaning_steps=cleaning_steps,
    )
    
    # Get fixed code from LLM
    response = (llm | PythonOutputParser()).invoke(prompt)
    
    return {
        code_snippet_key: response,
        error_key: None,
        retry_count_key: state.get(retry_count_key) + 1
    }


# Valid ranges for known fields. A numeric column whose name is a known field (any case)
# gets that field's range by default, and the app lets you pick another range or none.
# Values outside a column's range are set blank, and that column skips the outlier setting.
KNOWN_RANGES = {"All ages": (0, 100), "Adult ages": (18, 100)}
KNOWN_FIELDS = {"age": "All ages"}


def known_field_ranges(df: pd.DataFrame) -> dict:
    """The default range name for each numeric column whose name is a known field."""
    return {
        col: KNOWN_FIELDS[str(col).strip().lower()]
        for col in df.select_dtypes("number").columns
        if str(col).strip().lower() in KNOWN_FIELDS
    }


def values_outside_ranges(df: pd.DataFrame, known_ranges: dict) -> dict:
    """The values outside each column's range, for the columns in df."""
    outside = {}
    for col, (low, high) in (known_ranges or {}).items():
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce").dropna()
            outside[col] = values[(values < low) | (values > high)]
    return outside


# Characters removed before reading text as a number: currency signs, thousands separators,
# percent signs, and spaces.
TEXT_NUMBER_JUNK = r"[\s,$€£¥%]"
DATE_FORMATS = ["%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d/%m/%Y", "%d.%m.%Y", "%b %d, %Y", "%B %d, %Y", "%d %b %Y"]


def _text_columns(df: pd.DataFrame):
    """(column, its non-blank values as stripped text) for each text column that has values."""
    for col in df.select_dtypes(include=["object", "string"]).columns:
        values = df[col].dropna().astype(str).str.strip()
        if len(values):
            yield col, values


def to_number(series: pd.Series) -> pd.Series:
    """
    Numbers from text like "$52,000" or "10%" (blank where it won't convert). A value with a
    percent sign is a percentage and becomes a proportion: "10%" is 0.1, and "0.2" stays 0.2.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    text = series.astype("string")
    numbers = pd.to_numeric(text.str.replace(TEXT_NUMBER_JUNK, "", regex=True), errors="coerce").astype("float64")
    percent = text.str.contains("%", regex=False).fillna(False).to_numpy(dtype=bool)
    return numbers.where(~percent, numbers / 100)


PERCENT_STEP = "then divide the values that had a % sign by 100: 10% becomes 0.1"


def exact_number(x) -> str:
    """A number written out in full, with no rounding: 1258032.125, 0.00005, 91150."""
    return np.format_float_positional(float(x), trim="-")


def text_number_columns(df: pd.DataFrame) -> dict:
    """
    Text columns holding numbers, like "$52,000" or "10%": some values carry a currency
    sign, separator, or percent sign, and at least 95% of the non-blank values convert once
    those are removed. A column
    with a leading zero ("02139") stays text: zip codes and IDs. Returns, per column, the
    characters to remove, whether any value that converts is a percentage, and the values
    that won't convert.
    """
    found = {}
    for col, values in _text_columns(df):
        # Each distinct value is tested once (much faster on large files), weighted by its count.
        counts = values.value_counts()
        distinct = counts.index.to_series()
        if distinct.str.match(r"^-?0\d").any():
            continue
        # A comma must be a thousands separator ("1,234"): "3,5" or "1,3" isn't a number to strip.
        no_signs = distinct.str.replace(r"[\s$€£¥%]", "", regex=True)
        with_comma = no_signs[no_signs.str.contains(",", regex=False)]
        if not with_comma.str.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?").all():
            continue
        # Only text that needs cleaning: plain numbers in a CSV are already read as numbers.
        strip = sorted({c for v in distinct for c in v if c in "$€£¥,%"}, key="$€£¥,%".index)
        converts = to_number(distinct).notna().to_numpy()
        if strip and counts[converts].sum() >= 0.95 * len(values):
            bad = set(distinct[~converts])
            found[col] = {
                "strip": strip,
                "percent": bool(distinct[converts].str.contains("%", regex=False).any()),
                "unconvertible": values[values.isin(bad)].tolist(),
            }
    return found


def date_columns(df: pd.DataFrame) -> dict:
    """
    Text columns holding dates in exactly one of DATE_FORMATS (at least 95% of the non-blank
    values parse). A column that fits two formats, such as 03/04/2024 (March 4 or April 3),
    is left alone. Returns the format per column.
    """
    found = {}
    for col, values in _text_columns(df):
        # Each distinct value is parsed once (much faster on large files), weighted by its count.
        counts = values.value_counts()
        fits = [f for f in DATE_FORMATS
                if counts[pd.to_datetime(counts.index, format=f, errors="coerce").notna()].sum() >= 0.95 * len(values)]
        if len(fits) == 1:
            found[col] = fits[0]
    return found


def with_conversions(df: pd.DataFrame, text_numbers: dict = None, dates: dict = None) -> pd.DataFrame:
    """
    A copy of df with its numbers and dates stored as text converted, the way the cleaning
    steps convert them, so outliers are worked out on the values the cleaned data will hold.
    `text_numbers` and `dates` are text_number_columns() and date_columns() of df, if known.
    """
    text_numbers = text_number_columns(df) if text_numbers is None else text_numbers
    dates = date_columns(df) if dates is None else dates
    out = df.copy()
    for col in text_numbers:
        out[col] = to_number(df[col])
    for col, fmt in dates.items():
        out[col] = pd.to_datetime(df[col], format=fmt, errors="coerce")
    return out


def whole_number_columns(df: pd.DataFrame) -> list:
    """Numeric (not True/False) columns whose non-blank values are all whole numbers."""
    columns = []
    for col in df.select_dtypes("number").columns:
        values = df[col].dropna()
        if len(values) > 0 and (values % 1 == 0).all():
            columns.append(col)
    return columns


def outlier_bounds(df: pd.DataFrame, skip=()) -> dict:
    """
    IQR bounds and winsorizing caps for each numeric column that has outliers,
    leaving out the columns in `skip` (those with a known range).

    Outliers are values beyond 1.5 x IQR. A side is capped (at the 5th or 95th
    percentile) only if it has outliers. In whole-number columns the caps round
    inward, so a capped value stays inside the percentile.
    """
    whole = whole_number_columns(df)
    bounds = {}
    for col in df.select_dtypes("number").columns:
        values = df[col].dropna()
        if values.empty or col in skip:
            continue
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        if q3 == q1:
            # The middle half is one value (a constant, or a mostly-0 label or count):
            # 1.5 x IQR would flag every other value, so no outliers are called here.
            continue
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n_low, n_high = int((values < lower).sum()), int((values > upper).sum())
        if n_low == 0 and n_high == 0:
            continue
        # Rounded to 6 decimals so the numbers in the prompt and in the checks match exactly.
        cap_low = round(float(values.quantile(0.05)), 6) if n_low else None
        cap_high = round(float(values.quantile(0.95)), 6) if n_high else None
        if col in whole:
            cap_low = math.ceil(cap_low) if cap_low is not None else None
            cap_high = math.floor(cap_high) if cap_high is not None else None
        bounds[col] = {
            "lower": round(float(lower), 6), "upper": round(float(upper), 6),
            "n_low": n_low, "n_high": n_high,
            "cap_low": cap_low, "cap_high": cap_high,
        }
    return bounds


def check_cleaned_data(raw: pd.DataFrame, cleaned: pd.DataFrame, fill_missing: bool, outlier_action: str,
                       known_ranges: dict = None) -> list:
    """
    Check the cleaned data against the cleaning rules. Returns a list of failures,
    each a plain sentence for the LLM that fixes the code; empty means all passed.
    """
    failures = []
    known_ranges = known_ranges or {}

    for col, outside in values_outside_ranges(cleaned, known_ranges).items():
        if len(outside):
            low, high = known_ranges[col]
            failures.append(f"Column '{col}' still has values outside {low:g} to {high:g}; set them to NA (np.nan).")

    rows = raw.index.intersection(cleaned.index)
    text_numbers, dates = text_number_columns(raw), date_columns(raw)
    # The input as it is after the conversions: what the converted columns should hold, and
    # what the rows that may go and the outliers are worked out on.
    converted = with_conversions(raw, text_numbers, dates)
    bounds = outlier_bounds(converted, skip=known_ranges)
    for col, info in text_numbers.items():
        remove = ", ".join(f'"{c}"' for c in info["strip"])
        how = f"remove {remove} (str.replace with regex=False) and use pd.to_numeric(errors='coerce')"
        if info["percent"]:
            how += f", {PERCENT_STEP}"
        if col not in cleaned.columns:
            if converted[col].isna().mean() <= 0.4:
                failures.append(f"Column '{col}' was removed, but it holds numbers stored as text; convert it instead: {how}.")
            continue
        expected, actual = converted.loc[rows, col], cleaned.loc[rows, col]
        if outlier_action != "nothing" and col in bounds:
            # Values beyond the outlier limits are the outlier step's to change; its check covers them.
            b = bounds[col]
            low, high = (b["lower"], b["upper"]) if outlier_action == "set_na" else (b["cap_low"], b["cap_high"])
            treated = pd.Series(False, index=expected.index)
            if low is not None:
                treated |= expected < low
            if high is not None:
                treated |= expected > high
            expected, actual = expected[~treated], actual[~treated]
        numeric = pd.api.types.is_numeric_dtype(actual)
        # The rows that are wrong: still text, a different number, or (blanks kept) blanked.
        got = pd.to_numeric(actual, errors="coerce").astype("float64")
        both = expected.notna() & got.notna()
        wrong = pd.Series(False, index=expected.index)
        wrong[both] = ~np.isclose(expected[both], got[both], rtol=0, atol=1e-9)
        if not numeric:
            wrong |= actual.map(lambda v: isinstance(v, str))
        if not fill_missing:
            wrong |= expected.notna() & actual.isna()
        if not numeric or wrong.any():
            message = f"Column '{col}' should hold the numbers in its text: {how}, keeping every value that converts."
            if wrong.any():
                # The first wrong value, so the fix knows what it got wrong, not only the rule.
                row = wrong.idxmax()
                got = actual[row]
                got = "blank" if pd.isna(got) else (f'"{got}"' if isinstance(got, str) else exact_number(got))
                message += f' Row {row}: "{raw.at[row, col]}" should be {exact_number(expected[row])}, got {got}.'
            failures.append(message)
    for col, fmt in dates.items():
        how = f"use pd.to_datetime(df['{col}'], format=\"{fmt}\", errors='coerce')"
        if col not in cleaned.columns:
            if converted[col].isna().mean() <= 0.4:
                failures.append(f"Column '{col}' was removed, but it holds dates stored as text; convert it instead: {how}.")
            continue
        expected, actual = converted.loc[rows, col], cleaned.loc[rows, col]
        both = expected.notna() & actual.notna()
        if (not pd.api.types.is_datetime64_any_dtype(actual) or not (expected[both] == actual[both]).all()
                or (not fill_missing and (expected.notna() & actual.isna()).any())):
            failures.append(f"Column '{col}' should hold dates: {how}.")

    if cleaned.index.has_duplicates or not cleaned.index.isin(raw.index).all():
        failures.append("Keep the original row index; don't reset or renumber it (never call reset_index()).")

    mostly_blank = int((cleaned.isna().sum(axis=1) > cleaned.shape[1] / 2).sum())
    if mostly_blank:
        failures.append(f"{mostly_blank} row(s) still have more than half their fields blank; remove those rows.")

    kept = [c for c in raw.columns if c in cleaned.columns]
    if kept:
        # Only duplicates and mostly-blank rows may go, counted after the conversions ("$52,000" and
        # "$52000" become duplicates) on the kept columns; overlap makes this generous.
        allowed = (int(converted[kept].duplicated().sum())
                   + int((converted[kept].isna().sum(axis=1) > len(kept) / 2).sum()))
        removed = len(raw) - len(cleaned)
        if removed > allowed:
            failures.append(
                f"{removed} rows were removed, but only duplicate and mostly-blank rows should be "
                f"(at most {allowed} here); don't drop rows just because they have a blank."
            )

    for col in whole_number_columns(raw):
        if col in cleaned.columns:
            values = pd.to_numeric(cleaned[col], errors="coerce").dropna()
            if not (values % 1 == 0).all():
                failures.append(f"Column '{col}' held only whole numbers but now has decimals; round any value set in it.")

    added_flags = [c for c in cleaned.columns if str(c).endswith("_missing") and c not in raw.columns]
    if fill_missing:
        blanks_left = int(cleaned.isna().sum().sum())
        if blanks_left:
            failures.append(f"Blanks should be filled, but {blanks_left} blank value(s) are left.")
        rows_removed = len(raw) - len(cleaned)
        for col in raw.columns:
            # More blanks than removed rows means at least one blank survived and was filled.
            if col in cleaned.columns and raw[col].isna().sum() > rows_removed and f"{col}_missing" not in cleaned.columns:
                failures.append(f"Column '{col}' had blanks that were filled, but there is no '{col}_missing' flag column.")
    else:
        if added_flags:
            failures.append(f"Blanks should be left as they are, so there should be no flag columns, but found: {', '.join(added_flags)}.")
        rows_removed = len(raw) - len(cleaned)
        for col in raw.columns:
            # Removing rows can drop at most one blank per row; any other missing blank was filled.
            if col in cleaned.columns and cleaned[col].isna().sum() < raw[col].isna().sum() - rows_removed:
                failures.append(
                    f"Blanks in column '{col}' were filled, but they should be left as they are "
                    "(blank outliers are not outliers, and casting to an integer type must keep blanks)."
                )

    # Every number left must come from the input, apart from winsorizing caps and,
    # when blanks are filled, one fill value per column.
    for col in converted.select_dtypes("number").columns:
        if col not in cleaned.columns:
            continue
        after = pd.to_numeric(cleaned[col], errors="coerce").dropna().astype("float64")
        if outlier_action == "winsorize" and col in bounds:
            caps = [c for c in (bounds[col]["cap_low"], bounds[col]["cap_high"]) if c is not None]
            after = after[[not any(math.isclose(v, c) for c in caps) for v in after]]
        before = pd.to_numeric(converted[col], errors="coerce").dropna().astype("float64")
        new_values = Counter(after.round(9)) - Counter(before.round(9))
        if len(new_values) > (1 if fill_missing else 0):
            failures.append(
                f"Column '{col}' has values that weren't in the data ({', '.join(f'{v:g}' for v in list(new_values)[:3])}). "
                "Leave every existing value as it is: only the outlier step may change values, and only beyond "
                "its caps or bounds" + (", and blanks get one fill value per column." if fill_missing else ".")
            )

    if outlier_action in ("set_na", "winsorize"):
        for col, b in bounds.items():
            if col not in cleaned.columns:
                continue
            values = pd.to_numeric(cleaned[col], errors="coerce")
            if outlier_action == "set_na":
                low, high = b["lower"], b["upper"]
                rule = f"set to NA (keep values within {exact_number(low)} to {exact_number(high)})"
            else:
                low, high = b["cap_low"], b["cap_high"]
                rule = f"capped (low cap: {low}, high cap: {high})"
            if (low is not None and (values < low).any()) or (high is not None and (values > high).any()):
                failures.append(f"Outliers in column '{col}' should be {rule}, but values beyond that remain.")
            if outlier_action == "winsorize":
                # Only values beyond a cap may become the cap; more values at a cap than
                # raw values at or beyond it means something inside the caps was moved.
                raw_values = pd.to_numeric(converted[col], errors="coerce")
                moved_up = high is not None and (values == high).sum() > (raw_values >= high).sum()
                moved_down = low is not None and (values == low).sum() > (raw_values <= low).sum()
                if moved_up or moved_down:
                    failures.append(
                        f"Winsorizing in column '{col}' should change only values beyond the caps "
                        f"(low cap: {low}, high cap: {high}); every other value, including outliers "
                        "inside the caps, must stay as it is. Use df[col].clip(lower=low cap, upper=high cap) "
                        "instead of selecting values by the outlier bounds."
                    )

    return failures


OUTLIER_REPORT_COLUMNS = [
    "column", "n_low", "n_high", "lower", "upper", "action",
    "cap_low", "cap_high", "min_before", "max_before", "min_after", "max_after",
]


RANGE_REPORT_COLUMNS = ["column", "low", "high", "outside_before", "outside_after", "values_outside"]


def cleaning_report(raw: pd.DataFrame, cleaned: pd.DataFrame, outlier_action: str, known_ranges: dict = None) -> dict:
    """
    What the cleaning changed: row counts, a table of columns (kept, dropped, or
    added, with blanks and types before and after), a table of known ranges, and
    a table of outliers.
    """
    columns = []
    for col in list(raw.columns) + [c for c in cleaned.columns if c not in raw.columns]:
        in_raw, in_cleaned = col in raw.columns, col in cleaned.columns
        columns.append({
            "column": col,
            "status": "kept" if in_raw and in_cleaned else ("dropped" if in_raw else "added"),
            "blanks_before": int(raw[col].isna().sum()) if in_raw else None,
            "blanks_after": int(cleaned[col].isna().sum()) if in_cleaned else None,
            "type_before": str(raw[col].dtype) if in_raw else None,
            "type_after": str(cleaned[col].dtype) if in_cleaned else None,
        })

    winsorized = outlier_action == "winsorize"
    outliers = []
    converted = with_conversions(raw)
    for col, b in outlier_bounds(converted, skip=known_ranges or {}).items():
        after = pd.to_numeric(cleaned[col], errors="coerce") if col in cleaned.columns else pd.Series(dtype=float)
        outliers.append({
            "column": col, "n_low": b["n_low"], "n_high": b["n_high"],
            "lower": b["lower"], "upper": b["upper"], "action": outlier_action,
            "cap_low": b["cap_low"] if winsorized else None,
            "cap_high": b["cap_high"] if winsorized else None,
            "min_before": converted[col].min(), "max_before": converted[col].max(),
            "min_after": after.min(), "max_after": after.max(),
        })

    outside_after = values_outside_ranges(cleaned, known_ranges)
    ranges = [
        {
            "column": col, "low": known_ranges[col][0], "high": known_ranges[col][1],
            "outside_before": len(outside),
            "outside_after": len(outside_after[col]) if col in outside_after else None,
            "values_outside": ", ".join(f"{v:g}" for v in outside),
        }
        for col, outside in values_outside_ranges(raw, known_ranges).items()
    ]

    return {
        "rows_before": len(raw),
        "rows_after": len(cleaned),
        "changes": cleaning_changes(raw, cleaned),
        "columns": pd.DataFrame(columns),
        "ranges": pd.DataFrame(ranges, columns=RANGE_REPORT_COLUMNS),
        "outliers": pd.DataFrame(outliers, columns=OUTLIER_REPORT_COLUMNS),
    }


def _show(value) -> str:
    """A cell value as plain text for the changes table: "blank", 200 rather than 200.0, at most 4 decimals."""
    if pd.isna(value):
        return "blank"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}".rstrip("0").rstrip(".")
    return str(value)


def cleaning_changes(raw: pd.DataFrame, cleaned: pd.DataFrame) -> dict:
    """
    Every change the cleaning made, matched by row index (the generated code keeps it):
    the rows and columns removed, the columns added, and each changed cell with its value
    before and after. A cell that only changed type (28.0 to 28, NaN to <NA>) doesn't count.
    """
    rows = raw.index.intersection(cleaned.index)
    kept = [c for c in raw.columns if c in cleaned.columns]
    cells = []
    for col in kept:
        before, after = raw.loc[rows, col], cleaned.loc[rows, col]
        before_num, after_num = to_number(before), to_number(after)
        same_number = before_num.notna() & after_num.notna() & np.isclose(before_num, after_num, rtol=0, atol=1e-9)
        same_text = before.astype(str) == after.astype(str)
        if pd.api.types.is_datetime64_any_dtype(after):  # text dates converted to real dates
            same_text |= pd.to_datetime(before, errors="coerce", format="mixed") == after
        both_blank, one_blank = before.isna() & after.isna(), before.isna() ^ after.isna()
        changed = ~both_blank & (one_blank | ~(same_text | same_number))
        for row in changed.index[changed.to_numpy()]:
            cells.append({"row": row, "column": col, "before": _show(before[row]), "after": _show(after[row])})
    return {
        "rows_removed": raw.loc[~raw.index.isin(cleaned.index)],
        "columns_removed": [c for c in raw.columns if c not in cleaned.columns],
        "columns_added": [c for c in cleaned.columns if c not in raw.columns],
        "cells_changed": pd.DataFrame(cells, columns=["row", "column", "before", "after"]),
    }


def quality_metrics(df: pd.DataFrame) -> dict:
    """Headline data quality numbers for a table, shown before and after cleaning."""
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "blank_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "outliers": sum(b["n_low"] + b["n_high"] for b in outlier_bounds(with_conversions(df)).values()),
    }


def quality_issues(df: pd.DataFrame, known_ranges: dict = None) -> list:
    """Data quality problems in plain sentences, shown before cleaning."""
    issues = []
    rows = len(df)

    blanks = df.isna().sum()
    for col in blanks[blanks > 0].sort_values(ascending=False, kind="stable").index:
        issues.append(f"{col}: {blanks[col]} of {rows} blank ({blanks[col] / rows:.0%})")

    duplicates = int(df.duplicated().sum())
    if duplicates:
        issues.append(f"{duplicates} duplicate row{'s' if duplicates > 1 else ''}")

    mostly_blank = int((df.isna().sum(axis=1) > df.shape[1] / 2).sum())
    if mostly_blank:
        issues.append(
            f"{mostly_blank} row with more than half its fields blank" if mostly_blank == 1
            else f"{mostly_blank} rows with more than half their fields blank"
        )

    def wont_convert(bad):
        shown = ", ".join(f'"{v}"' for v in bad[:3]) + (f" and {len(bad) - 3} more" if len(bad) > 3 else "")
        return f"; {shown} won't convert and will be blank" if bad else ""

    text_numbers, dates = text_number_columns(df), date_columns(df)
    for col, info in text_numbers.items():
        kind, to = ("percentages", " to proportions (10% becomes 0.1)") if info["percent"] else ("numbers", "")
        issues.append(f'{col}: {kind} stored as text (for example "{df[col].dropna().iloc[0]}"), to be converted{to}'
                      + wont_convert(info["unconvertible"]))
    for col, fmt in dates.items():
        values = df[col].dropna().astype(str).str.strip()
        bad = values[pd.to_datetime(values, format=fmt, errors="coerce").isna()].tolist()
        issues.append(f'{col}: dates stored as text (for example "{df[col].dropna().iloc[0]}"), to be converted'
                      + wont_convert(bad))

    for col, outside in values_outside_ranges(df, known_ranges).items():
        if len(outside):
            low, high = known_ranges[col]
            values = ", ".join(f"{v:g}" for v in outside)
            issues.append(
                f"{col}: {len(outside)} value{'s' if len(outside) > 1 else ''} outside {low:g} to {high:g} "
                f"({values}), to be set blank"
            )

    for col, b in outlier_bounds(with_conversions(df, text_numbers, dates), skip=known_ranges or {}).items():
        lower, upper = exact_number(b["lower"]), exact_number(b["upper"])
        if b["n_low"] and b["n_high"]:
            issues.append(f"{col}: {b['n_low']} low and {b['n_high']} high outliers (outside {lower} to {upper})")
        elif b["n_high"]:
            issues.append(f"{col}: {b['n_high']} high outlier{'s' if b['n_high'] > 1 else ''} (above {upper})")
        else:
            issues.append(f"{col}: {b['n_low']} low outlier{'s' if b['n_low'] > 1 else ''} (below {lower})")

    return issues


def output_paths(original: Path, today: date) -> tuple:
    """
    Where to save cleaned data next to the original file: "<name>_cleaned.csv", and the
    name to use instead when that one exists, "<name>_cleaned-v<N>-<YYYYMMDD>.csv". The
    plain file counts as version 1, so N starts at 2 and goes one past the highest version
    already there, whatever its date.
    """
    original = Path(original)
    stem = original.stem
    target = original.with_name(f"{stem}_cleaned.csv")
    versions = [
        int(m.group(1))
        for f in original.parent.glob(f"{stem}_cleaned-v*-*.csv")
        if (m := re.fullmatch(re.escape(stem) + r"_cleaned-v(\d+)-\d{8}\.csv", f.name))
    ]
    versioned = original.with_name(f"{stem}_cleaned-v{max(versions, default=1) + 1}-{today:%Y%m%d}.csv")
    return target, versioned
