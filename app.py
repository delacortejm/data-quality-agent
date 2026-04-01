import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from agent import run_agent

load_dotenv()

st.set_page_config(page_title="Data Quality Agent", page_icon="🔍", layout="wide")

st.title("🔍 Data Quality Agent")
st.markdown("Upload a CSV file and an AI agent will analyze its quality.")

# API key: primero busca en .env, si no hay pide por UI
api_key = os.getenv("ANTHROPIC_API_KEY")

if not api_key:
    api_key = st.text_input("Anthropic API Key:", type="password")

if not api_key:
    st.warning("Add your API key in .env or enter it above to continue.")
    st.stop()

# Upload del archivo
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("📋 Preview")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", len(df))
    col2.metric("Columns", len(df.columns))
    col3.metric("Nulls", int(df.isnull().sum().sum()))

    if st.button("🚀 Run Quality Analysis", type="primary"):
        with st.spinner("Agent is analyzing your data..."):
            try:
                report = run_agent(df, api_key)
                st.subheader("📊 Quality Report")
                st.markdown(report)
            except Exception as e:
                st.error(f"Error: {str(e)}")