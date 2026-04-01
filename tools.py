import pandas as pd

def get_schema(df: pd.DataFrame) -> str:
    """Devuelve tipos de datos y nombres de columnas."""
    info = df.dtypes.to_string()
    shape = f"Filas: {len(df)}, Columnas: {len(df.columns)}"
    return f"{shape}\n\n{info}"

def get_null_report(df: pd.DataFrame) -> str:
    """Devuelve conteo de nulls por columna."""
    nulls = df.isnull().sum()
    total = len(df)
    report = nulls[nulls > 0]
    if report.empty:
        return "No hay valores nulos en ninguna columna."
    result = ""
    for col, count in report.items():
        pct = round(count / total * 100, 1)
        result += f"- {col}: {count} nulls ({pct}%)\n"
    return result

def get_statistics(df: pd.DataFrame) -> str:
    """Devuelve estadísticas descriptivas de columnas numéricas."""
    desc = df.describe().to_string()
    return desc

def detect_outliers(df: pd.DataFrame) -> str:
    """Detecta outliers usando IQR en columnas numéricas."""
    numeric_cols = df.select_dtypes(include="number").columns
    results = []
    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        if len(outliers) > 0:
            results.append(f"- {col}: {len(outliers)} outliers (rango esperado: {lower:.2f} a {upper:.2f})")
    if not results:
        return "No se detectaron outliers en columnas numéricas."
    return "\n".join(results)

def check_duplicates(df: pd.DataFrame) -> str:
    """Revisa filas duplicadas."""
    dupes = df.duplicated().sum()
    if dupes == 0:
        return "No hay filas duplicadas."
    return f"Se encontraron {dupes} filas duplicadas de {len(df)} totales ({round(dupes/len(df)*100, 1)}%)."

def check_date_formats(df: pd.DataFrame) -> str:
    """Revisa consistencia en columnas que parecen ser fechas."""
    results = []
    for col in df.columns:
        if df[col].dtype == "object":
            sample = df[col].dropna().head(100)
            try:
                parsed = pd.to_datetime(sample, infer_datetime_format=True)
                results.append(f"- {col}: parece ser fecha, {df[col].isnull().sum()} nulls")
            except (ValueError, TypeError):
                continue
    if not results:
        return "No se detectaron columnas con formato de fecha."
    return "\n".join(results)

def get_correlations(df: pd.DataFrame) -> str:
    """Devuelve pares de columnas con correlación alta (>0.9)."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return "No hay suficientes columnas numéricas para calcular correlaciones."
    corr = numeric_df.corr()
    pairs = []
    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            val = corr.iloc[i, j]
            if abs(val) > 0.9:
                pairs.append(f"- {corr.columns[i]} ↔ {corr.columns[j]}: {val:.3f}")
    if not pairs:
        return "No se encontraron correlaciones altas (>0.9) entre columnas."
    return "\n".join(pairs)