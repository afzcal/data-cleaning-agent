# Data Cleaning Agent

A LangGraph agent that has an LLM write a pandas `data_cleaner()` function to clean a CSV, runs it, checks the result in plain pandas, and retries with a fix when the code fails or breaks a rule. A Streamlit app sits on top. `README.md` covers setup and features.

## Commands

- `poetry install`: install
- `poetry run streamlit run app.py`: run the app at http://localhost:8501
- `poetry run pytest -q`: tests (no API calls)
- `poetry run python ../scripts/run_agent_checks.py`: real runs on the test files (uses the OpenAI key, costs a few API calls)
- `docker build -t data-cleaning-agent .` and `docker run --rm -p 8501:8501 --env-file .env data-cleaning-agent`: the container

## Where things live

- `data_cleaning_agent/data_cleaning_agent.py`: the agent, its graph (create, execute, validate, fix), and `build_cleaning_steps`, which writes the prompt's numbered steps
- `data_cleaning_agent/utils.py`: the checks (`check_cleaned_data`), the numbers the prompt hands the LLM (`outlier_bounds`, `KNOWN_RANGES`, `text_number_columns`, `date_columns`), the report and What changed tables, and code execution
- `app.py`: the Streamlit interface
- `tests/`: pytest tests, with fake LLMs
- `data/`: test CSV files

## Rules

1. The prompt's cleaning steps are built only in `build_cleaning_steps`. Don't list steps anywhere else.
2. Any number the LLM has to apply (caps, limits, formats, column lists) is computed in Python and written into the steps. The LLM applies it; it never works it out.
3. Every cleaning rule has a check in `check_cleaned_data`. A new rule needs a new check, with a test that fails first.
4. Generated code keeps the original row index and the column names. What changed matches rows by index.
5. The fix step gets the same cleaning steps as the first try (`cleaning_steps` in the graph state).
6. Every `ChatOpenAI` client sets `max_tokens`, `timeout`, and `max_retries=0`.
7. Tests use fake LLMs (`FakeListChatModel`, or a `RunnableLambda` that records prompts), never the API.
8. Never commit `.env` or build it into the image. The key is passed in at run time.
9. Name settings by their on-screen labels ("Fill missing values" checked or unchecked), in code messages and docs.
