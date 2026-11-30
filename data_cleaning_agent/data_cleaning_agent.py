# Libraries
from typing import TypedDict
import os
import logging

import pandas as pd

from langchain.prompts import PromptTemplate
from langgraph.types import Checkpointer
from langgraph.graph import StateGraph, END

from .utils import (
    PythonOutputParser,
    get_dataframe_summary,
    execute_agent_code,
    fix_agent_code,
    check_cleaned_data,
    cleaning_report,
    outlier_bounds,
    text_number_columns,
    date_columns,
    with_conversions,
    exact_number,
    PERCENT_STEP,
)

# Setup
logger = logging.getLogger(__name__)
AGENT_NAME = "lightweight_data_cleaning_agent"
LOG_PATH = os.path.join(os.getcwd(), "logs/")
OUTLIER_ACTIONS = ("nothing", "set_na", "winsorize")


def build_cleaning_steps(fill_missing: bool, outlier_action: str, bounds: dict = None, known_ranges: dict = None,
                         text_numbers: dict = None, dates: dict = None) -> str:
    """
    The numbered cleaning steps for the prompt, worded for the settings. `bounds` is
    utils.outlier_bounds() of the input: the outlier bounds and winsorizing caps are
    computed in Python and handed to the LLM, which only has to apply them.
    `known_ranges` maps columns to their valid (low, high) range. `text_numbers` and `dates`
    are utils.text_number_columns() and utils.date_columns() of the input.
    """
    bounds = bounds or {}
    if outlier_action == "nothing":
        outliers = "Leave outliers unchanged."
    elif not bounds:
        outliers = "No column has outliers; leave every value unchanged."
    elif outlier_action == "set_na":
        limits = ", ".join(f"{col}: below {exact_number(b['lower'])} or above {exact_number(b['upper'])}"
                           for col, b in bounds.items())
        outliers = f"Set these outliers to NA (np.nan) and change nothing else: {limits}."
    else:
        caps = ", ".join(f"{col}: lower={b['cap_low']!r}, upper={b['cap_high']!r}" for col, b in bounds.items())
        outliers = (
            "Winsorize these columns at their 5th and 95th percentile caps, already computed (None means that side "
            f"has no outliers): {caps}. For each, use df[col] = df[col].clip(lower=..., upper=...) with exactly these "
            "values. clip changes only values beyond a cap; every other value stays as it is. Change no other column."
        )

    if fill_missing:
        missing = (
            "For each column that still has missing values, first add a True/False column named "
            "<column>_missing that marks them. Then fill numeric columns with the column mean "
            "(rounded to a whole number in whole-number columns), and text columns with the most "
            "common value, or with \"Unknown\" if two or more values tie for most common, and date columns with the "
            "median date."
        )
    else:
        missing = "Leave missing values as they are (blank / NaN). Do not fill them and do not add flag columns."

    steps = [
        "Before changing anything, find the whole-number columns in the input: numeric columns (not True/False) "
        "whose non-blank values are all whole numbers.",
        *([
            "Convert these text columns to numbers: remove the listed characters and spaces, then use "
            "pd.to_numeric(errors=\"coerce\"); a value that still won't convert becomes blank: "
            + ", ".join(f"{col} (remove {', '.join(chr(34) + c + chr(34) for c in info['strip'])}"
                        + (f", {PERCENT_STEP}" if info["percent"] else "") + ")"
                        for col, info in text_numbers.items()) + "."
        ] if text_numbers else []),
        *([
            "Convert these text columns to dates with pd.to_datetime(df[col], format=..., errors=\"coerce\"): "
            + ", ".join(f'{col}: format "{fmt}"' for col, fmt in dates.items()) + "."
        ] if dates else []),
        "Remove columns with more than 40% missing values.",
        "Remove rows where more than half of the remaining fields are blank.",
        "Remove duplicate rows.",
        *([
            "Set values outside these valid ranges to NA (np.nan), and change nothing else in these columns: "
            + ", ".join(f"{col}: below {low:g} or above {high:g}" for col, (low, high) in known_ranges.items()) + "."
        ] if known_ranges else []),
        outliers,
        missing,
        "Whole-number columns from step 1 must hold only whole numbers: round any value you set in them.",
        "Start from data_raw.copy() and assign results back (for example df[col] = df[col].fillna(value)); "
        "never use inplace=True. Keep column names as they are; rename nothing. Keep the original row "
        "index; never call reset_index().",
    ]
    return "\n".join(f"{i}. {step}" for i, step in enumerate(steps, start=1))


class LightweightDataCleaningAgent:
    """
    LLM-powered agent that generates and executes Python code to clean pandas DataFrames.
    
    Uses an LLM to create data cleaning functions based on user instructions. The agent
    automatically retries with error correction if the generated code fails.
    
    Parameters
    ----------
    model : LLM
        Language model for generating cleaning code (e.g., ChatOpenAI).
    log : bool, default=False
        Whether to save generated code to a file.
    log_path : str, optional
        Directory for log files. Defaults to './logs/' if log=True and not specified.
    file_name : str, default="data_cleaner.py"
        Name of the log file when log=True.
    function_name : str, default="data_cleaner"
        Name of the generated cleaning function.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving agent state.
    
    Attributes
    ----------
    response : dict or None
        Stores the full response after invoke_agent() is called.
    """
    
    def __init__(
        self, 
        model, 
        log=False, 
        log_path=None, 
        file_name="data_cleaner.py", 
        function_name="data_cleaner",
        checkpointer: Checkpointer = None
    ):
        self.model = model
        self.log = log
        self.log_path = log_path
        self.file_name = file_name
        self.function_name = function_name
        self.checkpointer = checkpointer
        self.response = None
        # Build the LangGraph workflow with code generation, execution, and error fixing nodes
        self._compiled_graph = make_lightweight_data_cleaning_agent(
            model=model,
            log=log,
            log_path=log_path,
            file_name=file_name,
            function_name=function_name,
            checkpointer=checkpointer
        )
    
    def invoke_agent(self, data_raw: pd.DataFrame, user_instructions: str=None, max_retries:int=3, retry_count:int=0, fill_missing: bool=False, outlier_action: str="nothing", known_ranges: dict=None, **kwargs):
        """
        Generate and execute data cleaning code on the provided DataFrame.
        
        Parameters
        ----------
        data_raw : pd.DataFrame
            Raw dataset to clean.
        user_instructions : str, optional
            Custom cleaning instructions. If None, applies default cleaning steps:
            removing columns with >40% missing values, imputing missing values,
            and removing duplicates.
        max_retries : int, default=3
            Maximum number of retry attempts if generated code fails.
        retry_count : int, default=0
            Starting retry count (typically left at 0).
        fill_missing : bool, default=False
            Fill missing values (with flag columns) instead of leaving them blank.
        outlier_action : str, default="nothing"
            What to do with outliers: "nothing", "set_na", or "winsorize".
        known_ranges : dict, optional
            Valid (low, high) range per column, e.g. {"age": (0, 100)}. Values outside
            are set to NA, and these columns skip the outlier setting.
        **kwargs
            Additional arguments passed to the underlying graph invoke method.
        
        Returns
        -------
        None
            Results are stored in self.response and accessed via getter methods.
        """
        if outlier_action not in OUTLIER_ACTIONS:
            raise ValueError(f"outlier_action must be one of {OUTLIER_ACTIONS}, got {outlier_action!r}")
        # Rows are numbered from 1 (the file's first data row), so code that resets the index to
        # 0, 1, 2, ... is caught by the index check, and What changed can match rows reliably.
        data_raw = data_raw.reset_index(drop=True)
        data_raw.index += 1
        response = self._compiled_graph.invoke({
            "user_instructions": user_instructions,
            "fill_missing": fill_missing,
            "outlier_action": outlier_action,
            "known_ranges": {col: r for col, r in (known_ranges or {}).items() if col in data_raw.columns},
            "data_raw": data_raw.to_dict(),
            "max_retries": max_retries,
            "retry_count": retry_count,
        }, **kwargs)
        self.response = response  # Store full workflow response for getter methods
        return None
    
    def get_data_cleaned(self):
        """
        Retrieves the cleaned data stored after running invoke_agent.
        """
        if self.response:
            # Types are lost when data passes between nodes as a dict; this restores
            # whole-number columns as integers (Int64, blanks allowed).
            return pd.DataFrame(self.response.get("data_cleaned")).convert_dtypes()
        
    def get_data_raw(self):
        """
        Retrieves the raw data.
        """
        if self.response:
            return pd.DataFrame(self.response.get("data_raw"))
    
    def get_cleaning_report(self):
        """
        Retrieves what the cleaning changed: row counts, columns, and outliers.
        """
        if self.response:
            return cleaning_report(
                self.get_data_raw(), self.get_data_cleaned(),
                self.response.get("outlier_action"), self.response.get("known_ranges"),
            )

    def get_data_cleaner_error(self):
        """
        Retrieves the error or failed checks left after the last try, or None.
        """
        if self.response:
            return self.response.get("data_cleaner_error")

    def get_cleaning_steps(self):
        """
        Retrieves the numbered cleaning steps the agent was given.
        """
        if self.response:
            return self.response.get("cleaning_steps")

    def get_data_cleaner_function(self):
        """
        Retrieves the agent's cleaning function code.
        """
        if self.response:
            return self.response.get("data_cleaner_function")


# Agent Factory Function

def make_lightweight_data_cleaning_agent(
    model, 
    log=False, 
    log_path=None, 
    file_name="data_cleaner.py",
    function_name="data_cleaner",
    checkpointer: Checkpointer = None
):
    """
    Factory function that creates a compiled LangGraph workflow for data cleaning.
    
    Builds a state graph with three nodes: code generation, execution, and error fixing.
    The workflow automatically retries with corrections if generated code fails.
    
    Parameters
    ----------
    model : LLM
        Language model for generating cleaning code.
    log : bool, default=False
        Whether to save generated code to a file.
    log_path : str, optional
        Directory for log files. Defaults to './logs/' if log=True and not specified.
    file_name : str, default="data_cleaner.py"
        Name of the log file when log=True.
    function_name : str, default="data_cleaner"
        Name of the generated cleaning function.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Returns
    -------
    CompiledStateGraph
        Compiled LangGraph workflow ready to process cleaning requests.
    """
    # Setup Log Directory
    if log:
        if log_path is None:
            log_path = LOG_PATH
        if not os.path.exists(log_path):
            os.makedirs(log_path)    

    # Define state schema for the workflow graph
    class GraphState(TypedDict):
        user_instructions: str
        data_raw: dict
        data_cleaned: dict
        data_cleaner_function: str
        data_cleaner_function_path: str
        data_cleaner_function_name: str
        data_cleaner_error: str
        max_retries: int
        retry_count: int
        fill_missing: bool
        outlier_action: str
        known_ranges: dict
        cleaning_steps: str

    
    def create_data_cleaner_code(state: GraphState):
        """
        Generate the data cleaning code based on user instructions.
        """
        logger.info("Creating data cleaner code")
        
        data_raw = state.get("data_raw")
        df = pd.DataFrame.from_dict(data_raw)

        dataset_summary = get_dataframe_summary(df)
        
        data_cleaning_prompt = PromptTemplate(
            template="""
            You are a Data Cleaning Agent. Create a {function_name}() function to clean the data.

            Cleaning steps to implement, in this order:
            {cleaning_steps}

            User Instructions:
            {user_instructions}
            If these instructions conflict with the cleaning steps above, follow the cleaning steps.

            Dataset Summary:
            {all_datasets_summary}

            Return Python code in ```python``` format with a single function:

            def {function_name}(data_raw):
                import pandas as pd
                import numpy as np
                # Your cleaning code here
                return data_cleaned

            Important: Ensure fit_transform() outputs are flattened with .ravel() when assigning to DataFrame columns.
            """,
            input_variables=["user_instructions", "all_datasets_summary", "function_name", "cleaning_steps"]
        )

        data_cleaning_agent = data_cleaning_prompt | model | PythonOutputParser()

        # Built once and kept in state, so every retry gets the same steps. Outlier limits
        # come from the data with its text columns converted, as the code will convert them.
        text_numbers, dates = text_number_columns(df), date_columns(df)
        cleaning_steps = build_cleaning_steps(
            state.get("fill_missing", False),
            state.get("outlier_action", "nothing"),
            outlier_bounds(with_conversions(df, text_numbers, dates), skip=state.get("known_ranges") or {}),
            state.get("known_ranges"),
            text_numbers,
            dates,
        )
        response = data_cleaning_agent.invoke({
            "user_instructions": state.get("user_instructions") or "Follow the basic cleaning steps.",
            "all_datasets_summary": dataset_summary,
            "function_name": function_name,
            "cleaning_steps": cleaning_steps,
        })
        
        # Simple logging if enabled
        file_path = None
        if log:
            file_path = os.path.join(log_path, file_name)
            with open(file_path, 'w') as f:
                f.write(response)
            logger.info(f"Code saved to: {file_path}")
   
        return {
            "cleaning_steps": cleaning_steps,
            "data_cleaner_function": response,
            "data_cleaner_function_path": file_path,
            "data_cleaner_function_name": function_name,
        }
        
    def execute_data_cleaner_code(state):
        """
        Execute the generated cleaning code on the data.
        """
        return execute_agent_code(
            state=state,
            data_key="data_raw",
            result_key="data_cleaned",
            error_key="data_cleaner_error",
            code_snippet_key="data_cleaner_function",
            agent_function_name=state.get("data_cleaner_function_name")
        )
        
    def fix_data_cleaner_code(state: GraphState):
        """
        Fix errors in the generated data cleaning code.
        """
        data_cleaner_prompt = """
        You are a Data Cleaning Agent. Fix the broken {function_name}() function.
        
        Return Python code in ```python``` format with the corrected function definition.

        Keep following all of these cleaning steps:
        {cleaning_steps}

        Broken code: 
        {code_snippet}

        Error:
        {error}
        """

        return fix_agent_code(
            state=state,
            code_snippet_key="data_cleaner_function",
            error_key="data_cleaner_error",
            llm=model,  
            prompt_template=data_cleaner_prompt,
            function_name=state.get("data_cleaner_function_name"),
            cleaning_steps=state.get("cleaning_steps", "") + (
                f"\n\nUser instructions (the steps above win if they conflict): {state['user_instructions']}"
                if state.get("user_instructions") else ""
            ),
        )

    def validate_cleaned_data(state: GraphState):
        """
        Check the cleaned data against the cleaning rules. A failed check is
        handled like a code error, so the fix step gets to correct it.
        """
        if state.get("data_cleaner_error"):
            return {}
        if state.get("data_cleaned") is None:
            return {"data_cleaner_error": "Checks failed: the cleaning function returned no data"}
        failures = check_cleaned_data(
            pd.DataFrame.from_dict(state["data_raw"]),
            pd.DataFrame.from_dict(state["data_cleaned"]),
            state.get("fill_missing", False),
            state.get("outlier_action", "nothing"),
            state.get("known_ranges"),
        )
        if failures:
            return {"data_cleaner_error": "Checks failed: " + "; ".join(failures)}
        return {}

    # Build the workflow graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("create_data_cleaner_code", create_data_cleaner_code)
    workflow.add_node("execute_data_cleaner_code", execute_data_cleaner_code)
    workflow.add_node("fix_data_cleaner_code", fix_data_cleaner_code)
    workflow.add_node("validate_cleaned_data", validate_cleaned_data)
    
    # Set entry point
    workflow.set_entry_point("create_data_cleaner_code")
    
    # Add edges
    workflow.add_edge("create_data_cleaner_code", "execute_data_cleaner_code")
    workflow.add_edge("execute_data_cleaner_code", "validate_cleaned_data")
    workflow.add_edge("fix_data_cleaner_code", "execute_data_cleaner_code")
    
    # Conditional routing: retry with fixes if error occurs and retries remain
    def should_retry(state):
        has_error = state.get("data_cleaner_error") is not None
        can_retry = (
            state.get("retry_count") is not None
            and state.get("max_retries") is not None
            and state["retry_count"] < state["max_retries"]
        )
        return "fix_code" if (has_error and can_retry) else "end"
    
    workflow.add_conditional_edges(
        "validate_cleaned_data",
        should_retry,
        {
            "fix_code": "fix_data_cleaner_code",
            "end": END,
        },
    )
    
    # Compile the workflow
    app = workflow.compile(checkpointer=checkpointer, name=AGENT_NAME)
    
    return app
