import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from agent import run_agent

load_dotenv()

st.set_page_config(page_title="Data Quality Agent", page_icon="🔍", layout="wide")

st.title("🔍 Data Quality Agent")
st.markdown("Upload a CSV file and an AI agent will analyze its quality.")

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    api_key = st.text_input("OpenRouter API Key:", type="password")

if not api_key:
    st.warning("Add your API key in .env or enter it above to continue.")
    st.stop()

uploaded_file = st.file_uploader("Subí un archivo CSV o Parquet", type=["csv", "parquet"])

if uploaded_file:
    if uploaded_file.name.endswith(".parquet"):
        df = pd.read_parquet(uploaded_file)
    else:
        df = pd.read_csv(uploaded_file)

    st.subheader("📋 Preview")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", len(df))
    col2.metric("Columns", len(df.columns))
    col3.metric("Nulls", int(df.isnull().sum().sum()))

    language = st.selectbox("Idioma del reporte", ["Español", "English", "Português", "Français", "Deutsch"])

    if st.button("🚀 Ejecutar Análisis de Calidad", type="primary"):
        with st.spinner("El agente está analizando tus datos..."):
            try:
                report = run_agent(df, api_key, language)
                st.subheader("📊 Reporte de Calidad")
                st.markdown(report)
            except Exception as e:
                st.error(f"Error: {str(e)}")