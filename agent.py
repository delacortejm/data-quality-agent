import json
from openai import OpenAI
import pandas as pd
from tools import (
    get_schema, get_null_report, get_statistics,
    detect_outliers, check_duplicates, check_date_formats,
    get_correlations,
)

TOOL_FUNCTIONS = {
    "get_schema": get_schema,
    "get_null_report": get_null_report,
    "get_statistics": get_statistics,
    "detect_outliers": detect_outliers,
    "check_duplicates": check_duplicates,
    "check_date_formats": check_date_formats,
    "get_correlations": get_correlations,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_schema",
            "description": "Returns column names, data types, and row/column count of the dataset.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_null_report",
            "description": "Returns null count and percentage for each column that has missing values.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_statistics",
            "description": "Returns descriptive statistics (mean, std, min, max, quartiles) for numeric columns.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_outliers",
            "description": "Detects outliers in numeric columns using the IQR method.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_duplicates",
            "description": "Checks for duplicate rows in the dataset.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_date_formats",
            "description": "Checks for columns that appear to contain dates and reports format consistency.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_correlations",
            "description": "Finds pairs of numeric columns with high correlation (>0.9).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

def get_system_prompt(language: str) -> str:
    return f"""You are a Data Quality Agent. You receive a dataset and must analyze its quality.

You have tools available to inspect the data. Decide which tools to call and in what order.
Always start with get_schema to understand the dataset structure, then use other tools as needed.

After gathering enough information, write a comprehensive Data Quality Report in markdown.

IMPORTANT: Write the ENTIRE report in {language}.

Sections to include:
- Overview: dataset size, column count, general impression
- Schema: column types and any type issues
- Missing Values: null analysis
- Outliers: any detected anomalies
- Duplicates: duplicate row analysis
- Date Consistency: date format issues if any
- Correlations: highly correlated columns
- Recommendations: actionable suggestions to improve data quality

Be specific with numbers and column names. Be concise but thorough."""


def run_agent(df: pd.DataFrame, api_key: str, language: str = "Español") -> str:
    """Ejecuta el loop agéntico con OpenRouter."""
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    messages = [
        {"role": "system", "content": get_system_prompt(language)},
        {"role": "user", "content": "Analyze the quality of this dataset. Use your tools to inspect it and then generate a complete Data Quality Report."},
    ]


    while True:
        response = client.chat.completions.create(
            model="nvidia/nemotron-3-super-120b-a12b:free",
            messages=messages,
            tools=TOOLS,
        )

        choice = response.choices[0]

        # Si terminó, devolver el texto
        if choice.finish_reason == "stop":
            return choice.message.content or ""

        # Si quiere llamar tools
        if choice.message.tool_calls:
            messages.append(choice.message)

            for tool_call in choice.message.tool_calls:
                tool_name = tool_call.function.name

                if tool_name in TOOL_FUNCTIONS:
                    result = TOOL_FUNCTIONS[tool_name](df)
                else:
                    result = f"Error: tool '{tool_name}' not found."

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
        else:
            return choice.message.content or "No report generated."