"""Streamlit interface for the Data Cleaning Agent."""

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from data_cleaning_agent import LightweightDataCleaningAgent

load_dotenv()

OUTLIER_OPTIONS = {"Nothing": "nothing", "Set as NA": "set_na", "Winsorize at 95%": "winsorize"}

st.title("🧹 Data Cleaning Agent")

# Upload file
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    # Load data
    df_raw = pd.read_csv(uploaded_file)

    # Settings
    fill_missing = st.checkbox("Fill missing values", value=False)
    outlier_label = st.selectbox("Outliers", list(OUTLIER_OPTIONS))
    
    # Clean button
    if st.button("Clean Data"):
        with st.spinner("Cleaning..."):
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            agent = LightweightDataCleaningAgent(model=llm, log=True)
            agent.invoke_agent(
                data_raw=df_raw,
                fill_missing=fill_missing,
                outlier_action=OUTLIER_OPTIONS[outlier_label],
            )
            df_cleaned = agent.get_data_cleaned()
            error = agent.get_data_cleaner_error()
            
            if error:
                st.warning(f"Some checks still failed after the retries: {error}")
            else:
                st.success("Done!")
            
            st.subheader("Cleaned Data")
            st.write(f"Shape: {df_cleaned.shape[0]} rows × {df_cleaned.shape[1]} columns")
            st.dataframe(df_cleaned.head())
            
            # Download
            csv = df_cleaned.to_csv(index=False)
            st.download_button(
                "Download Cleaned Data",
                data=csv,
                file_name="cleaned_data.csv",
                mime="text/csv"
            )

            # Cleaning report
            report = agent.get_cleaning_report()
            st.subheader("Cleaning Report")
            st.write(f"Rows: {report['rows_before']} → {report['rows_after']}")
            st.dataframe(report["columns"], hide_index=True)
            st.markdown("**Outliers**")
            if report["outliers"].empty:
                st.write("No outliers found.")
            else:
                st.dataframe(report["outliers"], hide_index=True)
