# Data Cleaning Agent

An AI-powered data cleaning agent built with LangChain and LangGraph. An LLM writes Python (pandas) code to clean a CSV, the agent runs that code, checks the result against the cleaning rules, and retries with a fix when the code fails or breaks a rule.

This version extends the bootcamp starter. By default it leaves blanks and outliers alone (many models handle them well, and an invented value is worse than an honest blank), makes filling and outlier treatment opt-in settings, checks the generated code's output with plain pandas, and shows what changed.

![Known fields with their range, the issues found in the raw data, and the settings](docs/app_issues_found.png)

## What's new

**Cleaning features**

- **Blanks: leave them, or fill them (Fill missing values checkbox).** Unchecked by default. When checked, numeric columns get the mean (rounded in whole-number columns) and text columns the most common value, or "Unknown" when the top value is tied. A `<column>_missing` True/False column records which values were filled.
- **Outliers: nothing, set as NA, or winsorize (setting).** Outliers are values beyond 1.5 × IQR. Winsorizing caps at the 95th percentile only if a column has high outliers, at the 5th only if it has low ones, and changes nothing else.
- **Known ranges for known fields (picker after upload).** A column whose name is a known field gets a valid range by default: `age` gets All ages (0 to 100), and you can pick Adult ages (18 to 100) or No range instead. Values outside the range become blank, because an age of 150 is impossible rather than unusual, and that column skips the Outliers setting. The ranges are one dictionary (`KNOWN_RANGES` and `KNOWN_FIELDS` in `data_cleaning_agent/utils.py`), so adding a field is one line.
- **Numbers stored as text, and dates, are converted.** A text column like `"$52,000"` or `"10%"` becomes numbers, with percentages as proportions (`"10%"` becomes 0.1; a value without a `%` sign stays as it is), and a text column of dates in one clear format becomes dates. Python finds the columns and the exact conversion and puts them in the prompt. A comma counts only as a thousands separator ("1,234", not "3,5"), a text column with a leading zero ("02139") stays text, and a date column that fits two formats (03/04/2024: March 4 or April 3?) is left alone. Values that won't convert are listed under Issues found. (A CSV column made only of digits is read as numbers when the file is loaded, so zip codes in such a column lose their leading zero before any cleaning.) A converted column gets the Outliers setting in the same run: Python works out its outlier limits on the converted values. Known ranges apply only to columns that are already numbers when the file is loaded.
- **Whole-number columns stay whole.** `age` or `salary` come out as integers, with blanks allowed, instead of 33.0632.
- **Mostly-blank rows are removed** (more than half their fields blank), on top of the starter's rules: drop columns over 40% blank, and remove duplicate rows.
- **Checks in the retry loop.** A new `validate_cleaned_data` step checks the output in plain pandas: no mostly-blank rows left, whole numbers stay whole, blanks are handled as the setting says, existing values stay as they are (filling adds one fill value per column), outliers are handled as the setting says (only values beyond a cap may move), no value is outside a known range, converted columns hold the numbers and dates in their text, and rows keep their original index. A broken rule goes back to the LLM like a code error, up to 3 retries, and the fix prompt repeats the cleaning steps so a fix can't drop one.
- **Code that won't load is retried too.** A syntax error in the generated code used to crash the app.

**Interface**

- **Known fields:** after upload, a range picker for each column whose name has a known range.
- **Issues found:** plain sentences per problem (blanks per column, duplicates, mostly-blank rows, values outside a known range, outliers), before you choose the settings.
- **Settings in the sidebar,** plus custom instructions for the agent. The settings win if they conflict.
- **Five tabs of results.** Overview: rows, columns, blank cells, duplicates, and outliers, before and after, plus a chart of blanks per column. Cleaned data: the table and a download. What changed: every changed cell with its value before and after (row 1 is the first row of data), a chart of changed cells per column, and the rows and columns removed or added (a cell that only changed type or format doesn't count). Report: the checks, a table of what happened to each column, the known ranges, the outliers with their caps, and before/after box plots. Code: the numbered steps the agent was given, the function it wrote, and how many retries it took.
- **Results stay put** when you download or change a setting, and clear when you upload another file. Unreadable files and a missing API key show a plain message.
- **Open a file by its path, and save next to it** (when the app runs on your own computer). Uploaded files reach the app without their location, so they can only be downloaded. A file opened by its path gets a button that saves `<name>_cleaned.csv` in the same folder. If that file already exists, you choose: replace it, or save `<name>_cleaned-v2-YYYYMMDD.csv` (the next free version). The original file is never written to.
- **Recent files** under the uploader: the last 5 files, so you can reopen one without browsing. Uploads are kept as copies in `recent_files/` (left out of Git and the image); files opened by path are remembered by their path. The Docker image turns off both this and opening by path.

![Report tab: known ranges, outliers table, the 5% note, and before/after box plots](docs/app_report_outliers.png)

## How it works

```
create code → execute → validate → end   (when the checks pass, or after 3 retries)
                 ↑          │
                 │          │ error or failed check, retries left
                 └── fix ←──┘
```

1. **Create:** the LLM gets a summary of the data (column types and missing percentages) and a numbered list of cleaning steps, built from the settings and the known ranges. The range limits and the outlier bounds and caps are computed in Python and written into those steps, so the LLM only has to apply them. It writes a `data_cleaner()` function.
2. **Execute:** the function runs on the data.
3. **Validate:** plain pandas checks compare the output with the input and the settings.
4. **Fix:** on an error or a failed check, the LLM gets its code, the message, and the same cleaning steps, and tries again (up to 3 times).

The data passes between steps as a dict, which loses column types, so `get_data_cleaned()` restores them (`convert_dtypes()`).

## Setup

Prerequisites: Python 3.9 or newer (not 3.9.7), [Poetry](https://python-poetry.org/), and an OpenAI API key.

```bash
poetry install
cp .env.example .env    # then put your key in .env: OPENAI_API_KEY=sk-...
```

If you have several Pythons, pick one first: `poetry env use python3.11`.

## Usage

### Streamlit app

```bash
poetry run streamlit run app.py
```

Open http://localhost:8501, upload a CSV, check the range picked for each known field, choose the settings in the sidebar, and click **Clean data**. Three test files are in `data/`: `sample_data.csv` (blanks, a duplicate, and a mostly-blank row), `missing_and_outliers.csv` (blanks and outliers on both sides), and `messy_types.csv` (money and percentages stored as text, and two date columns, one clear and one ambiguous).

### Python API

```python
import pandas as pd
from langchain_openai import ChatOpenAI
from data_cleaning_agent import LightweightDataCleaningAgent

# The limits keep one run from hanging or spending more than expected.
agent = LightweightDataCleaningAgent(model=ChatOpenAI(model="gpt-4o-mini", temperature=0, max_tokens=2000, timeout=90, max_retries=0))
agent.invoke_agent(
    data_raw=pd.read_csv("data/missing_and_outliers.csv"),
    fill_missing=False,              # True: fill blanks and add <column>_missing flags
    outlier_action="winsorize",      # "nothing" (default), "set_na", or "winsorize"
    known_ranges={"age": (0, 100)},  # optional: values outside become blank; age skips outlier_action
    user_instructions=None,          # optional extra instructions
)

cleaned = agent.get_data_cleaned()           # the cleaned DataFrame
report = agent.get_cleaning_report()         # rows before/after, changes, columns, ranges, and outliers tables
steps = agent.get_cleaning_steps()           # the numbered steps the LLM was given
error = agent.get_data_cleaner_error()       # None, or what still failed after the retries
code = agent.get_data_cleaner_function()     # the code the LLM wrote
```

### Tests

```bash
poetry run pytest -q
```

The tests cover the checks, the report, the What changed tables, the type conversions, the prompt's steps, and the retry loop (with a fake LLM, so they make no API calls).

## Docker

The image installs only the app's runtime dependencies. The API key is passed in when the container starts and is never built into the image (`.dockerignore` keeps `.env` out).

```bash
docker build -t data-cleaning-agent .
docker run --rm -p 8501:8501 --env-file .env data-cleaning-agent
```

Then open http://localhost:8501. Without `--env-file`, the app opens but asks for a key when you click **Clean data**.

## Deploying (Render, not done yet)

The container listens on the `PORT` environment variable when a host sets it, and on 8501 otherwise, so it can run on a container host such as Render without changes: create a web service from this repo with the Docker runtime, and set `OPENAI_API_KEY` in the service's environment settings. Before making it public, know the risk: anyone with the URL spends your OpenAI key, and because the Custom instructions box steers code that the app runs, a visitor could get that code to read the key or run commands inside the container. Put it behind a password (or keep it private), and suspend it after use. The container runs as a regular user, not root.

## Project structure

```
data-cleaning-agent/
├── data_cleaning_agent/
│   ├── data_cleaning_agent.py  # The agent: settings, prompt steps, graph (create, execute, validate, fix)
│   └── utils.py                # Checks, report, quality metrics and issues, code execution
├── app.py                      # Streamlit interface
├── tests/                      # pytest tests (no API calls)
├── data/                       # Test CSV files
├── docs/                       # Screenshots for this README
├── AGENTS.md                   # Rules and commands for AI coding tools working on this repo
├── Dockerfile
├── pyproject.toml
└── poetry.lock
```
