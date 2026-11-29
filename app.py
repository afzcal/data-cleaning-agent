"""Streamlit interface for the Data Cleaning Agent."""

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from data_cleaning_agent import LightweightDataCleaningAgent
from data_cleaning_agent.utils import quality_issues

load_dotenv()

OUTLIER_OPTIONS = {"Nothing": "nothing", "Set as NA": "set_na", "Winsorize at 95%": "winsorize"}

st.set_page_config(page_title="Data Cleaning Agent", page_icon="🧹", layout="wide")
st.title("🧹 Data Cleaning Agent")

# Settings
with st.sidebar:
    st.header("Settings")
    fill_missing = st.checkbox(
        "Fill missing values",
        value=False,
        help="Off: blanks stay blank. On: blanks are filled, and a <column>_missing column marks which ones.",
    )
    outlier_label = st.selectbox(
        "Outliers",
        list(OUTLIER_OPTIONS),
        help="Outliers are values beyond 1.5 × IQR. Winsorize caps only the side that has them.",
    )
    user_instructions = st.text_area(
        "Custom instructions",
        placeholder="For example: rename columns to snake_case",
        help="Extra instructions for the agent. The settings above win if they conflict.",
    )
    clean_clicked = st.button("Clean data", type="primary", use_container_width=True)

# Upload, and clear old results when a different file comes in
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if not uploaded_file:
    st.info("Upload a CSV file to start.")
    st.stop()

file_key = (uploaded_file.name, uploaded_file.size)
if st.session_state.get("file_key") != file_key:
    st.session_state.file_key = file_key
    st.session_state.pop("agent", None)

try:
    df_raw = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Couldn't read this file as a CSV: {e}")
    st.stop()
if df_raw.empty:
    st.error("This file has no rows.")
    st.stop()

# Raw data and the issues found in it
st.subheader("Raw data")
st.dataframe(df_raw.head(), hide_index=True)
st.markdown("**Issues found**")
issues = quality_issues(df_raw)
st.markdown("\n".join(f"- {issue}" for issue in issues) if issues else "No issues found.")

# Run the agent only when "Clean data" is clicked; keep the result between clicks
if clean_clicked:
    if not os.getenv("OPENAI_API_KEY"):
        st.error("No OpenAI API key found. Set OPENAI_API_KEY in .env (with Docker, pass --env-file .env).")
        st.stop()
    with st.spinner("Cleaning..."):
        try:
            agent = LightweightDataCleaningAgent(model=ChatOpenAI(model="gpt-4o-mini", temperature=0), log=True)
            agent.invoke_agent(
                data_raw=df_raw,
                user_instructions=user_instructions.strip() or None,
                fill_missing=fill_missing,
                outlier_action=OUTLIER_OPTIONS[outlier_label],
            )
            st.session_state.agent = agent
        except Exception as e:
            st.session_state.pop("agent", None)
            st.error(f"The agent couldn't run: {e}")

agent = st.session_state.get("agent")
if agent is None:
    st.stop()

# Results
error = agent.get_data_cleaner_error()
df_cleaned = agent.get_data_cleaned()
if error and df_cleaned.empty:
    st.error(f"The agent couldn't produce cleaned data after {agent.response['retry_count']} retries: {error}")
    st.stop()
if error:
    st.warning(f"Some checks still failed after the retries: {error}")
else:
    st.success("Done!")

settings_used = {value: label for label, value in OUTLIER_OPTIONS.items()}
st.caption(
    f"Results for: fill missing values {'on' if agent.response['fill_missing'] else 'off'}, "
    f"outliers {settings_used[agent.response['outlier_action']]}."
)

st.subheader("Cleaned Data")
st.write(f"Shape: {df_cleaned.shape[0]} rows × {df_cleaned.shape[1]} columns")
st.dataframe(df_cleaned.head(), hide_index=True)
st.download_button(
    "Download Cleaned Data",
    data=df_cleaned.to_csv(index=False),
    file_name="cleaned_data.csv",
    mime="text/csv",
)

report = agent.get_cleaning_report()
st.subheader("Cleaning Report")
st.write(f"Rows: {report['rows_before']} → {report['rows_after']}")
st.dataframe(report["columns"], hide_index=True)
st.markdown("**Outliers**")
if report["outliers"].empty:
    st.write("No outliers found.")
else:
    st.dataframe(report["outliers"], hide_index=True)
