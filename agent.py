import anthropic
import pandas as pd
import json
from tools import (
    get_schema, get_null_report, get_statistics,
    detect_outliers, check_duplicates, check_date_formats,
    get_correlations,
)

# Mapeo de nombre de tool → función real
TOOL_FUNCTIONS = {
    "get_schema": get_schema,
    "get_null_report": get_null_report,
    "get_statistics": get_statistics,
    "detect_outliers": detect_outliers,
    "check_duplicates": check_duplicates,
    "check_date_formats": check_date_formats,
    "get_correlations": get_correlations,
}

# Definición de tools para la API de Anthropic
TOOLS = [
    {
        "name": "get_schema",
        "description": "Returns column names, data types, and row/column count of the dataset.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_null_report",
        "description": "Returns null count and percentage for each column that has missing values.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_statistics",
        "description": "Returns descriptive statistics (mean, std, min, max, quartiles) for numeric columns.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "detect_outliers",
        "description": "Detects outliers in numeric columns using the IQR method.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "check_duplicates",
        "description": "Checks for duplicate rows in the dataset.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "check_date_formats",
        "description": "Checks for columns that appear to contain dates and reports format consistency.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_correlations",
        "description": "Finds pairs of numeric columns with high correlation (>0.9).",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]

SYSTEM_PROMPT = """You are a Data Quality Agent. You receive a dataset and must analyze its quality.

You have tools available to inspect the data. Decide which tools to call and in what order.
Always start with get_schema to understand the dataset structure, then use other tools as needed.

After gathering enough information, write a comprehensive Data Quality Report in markdown with these sections:
- **Overview**: dataset size, column count, general impression
- **Schema**: column types and any type issues
- **Missing Values**: null analysis
- **Outliers**: any detected anomalies
- **Duplicates**: duplicate row analysis
- **Date Consistency**: date format issues if any
- **Correlations**: highly correlated columns
- **Recommendations**: actionable suggestions to improve data quality

Be specific with numbers and column names. Be concise but thorough."""


def run_agent(df: pd.DataFrame, api_key: str) -> str:
    """Ejecuta el loop agéntico: Claude decide qué tools llamar hasta generar el reporte."""
    client = anthropic.Anthropic(api_key=api_key)

    messages = [
        {"role": "user", "content": "Analyze the quality of this dataset. Use your tools to inspect it and then generate a complete Data Quality Report."}
    ]

    # Loop agéntico
    while True:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # Si Claude terminó (no quiere llamar más tools), devolvemos el texto
        if response.stop_reason == "end_turn":
            final_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_text += block.text
            return final_text

        # Si Claude quiere llamar tools, las ejecutamos
        tool_results = []
        assistant_content = response.content

        for block in assistant_content:
            if block.type == "tool_use":
                tool_name = block.name
                tool_id = block.id

                # Ejecutar la función real con el DataFrame
                if tool_name in TOOL_FUNCTIONS:
                    result = TOOL_FUNCTIONS[tool_name](df)
                else:
                    result = f"Error: tool '{tool_name}' not found."

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": result,
                })

        # Agregar la respuesta del asistente y los resultados de tools al historial
        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": tool_results})