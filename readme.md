# 🔍 Data Quality Agent

Un agente de IA que analiza la calidad de cualquier dataset CSV o parquet menor a 200mb y genera un reporte completo con recomendaciones accionables.

Construido con **arquitectura agéntica** — el modelo de IA decide qué herramientas de análisis ejecutar y en qué orden, adaptando su investigación a las características de cada dataset.

## Cómo Funciona

```
Subir CSV o parquet→ El agente recibe el dataset → Decide qué tools llamar → Genera el reporte
```

En vez de correr un script fijo, el agente usa **tool use** para analizar dinámicamente los datos:

1. Subís un archivo CSV o Parquet
2. Elegís el idioma del reporte (Español, English, Português, Français, Deutsch)
3. El agente inspecciona el schema primero para entender la estructura
4. Basándose en lo que encuentra, decide qué análisis correr (nulls, outliers, duplicados, correlaciones, etc.)
5. Después de recopilar suficiente información, escribe un Reporte de Calidad de Datos completo

**Esto es lo que lo hace un agente** — el modelo razona sobre qué inspeccionar y en qué orden, en vez de seguir un pipeline hardcodeado.

## Herramientas Disponibles

El agente tiene 7 herramientas de análisis:

| Herramienta | Qué hace |
|-------------|----------|
| `get_schema` | Nombres de columnas, tipos de datos, cantidad de filas/columnas |
| `get_null_report` | Conteo y porcentaje de nulos por columna |
| `get_statistics` | Estadísticas descriptivas (media, std, min, max, cuartiles) |
| `detect_outliers` | Detección de outliers usando método IQR |
| `check_duplicates` | Análisis de filas duplicadas |
| `check_date_formats` | Consistencia de formatos de fecha |
| `get_correlations` | Pares de columnas con alta correlación (>0.9) |

## Stack Tecnológico

- **Python** — Lógica principal y análisis de datos
- **OpenAI SDK** — Loop agéntico con tool use (vía OpenRouter)
- **pandas** — Funciones de análisis de datos
- **Streamlit** — Interfaz web

## Arquitectura

```
app.py          → Streamlit UI (subida de archivos + visualización del reporte)
agent.py        → Loop agéntico (envía mensajes, maneja llamadas a tools)
tools.py        → Funciones de pandas que el agente puede llamar
```

El loop agéntico en `agent.py`:

```python
while True:
    response = model.generate(messages, tools)
    
    if response.has_tool_calls:
        for tool_call in response.tool_calls:
            result = execute_tool(tool_call, dataframe)
            messages.append(result)
    else:
        return response.text  # Reporte final
```

## Cómo Empezar

### 1. Cloná el repo

```bash
git clone https://github.com/delacortejm/data-quality-agent.git
cd data-quality-agent
```

### 2. Instalá las dependencias

```bash
pip install -r requirements.txt
```

### 3. Configurá tu API key

Este proyecto usa [OpenRouter](https://openrouter.ai) para acceder a modelos de IA. **Es gratis, no necesitás tarjeta de crédito.**

Seguí estos pasos para obtener tu API key:

1. Andá a [openrouter.ai](https://openrouter.ai) y creá una cuenta
2. En el dashboard, buscá **API Keys** y creá una nueva key
3. Copiá la key (tiene la forma `sk-or-v1-...`)
4. Creá tu archivo `.env`:

```bash
cp .env.example .env
```

5. Abrí `.env` y pegá tu key:

```
OPENROUTER_API_KEY=sk-or-v1-tu-key-aca
```

> **Nota:** La API key es personal y no se sube al repositorio. El archivo `.env` está en `.gitignore` por seguridad.

### 4. Corré la app

```bash
streamlit run app.py
```

Se abre en `http://localhost:8501`. Subí un CSV o Parquet, elegí el idioma del reporte, y hacé click en **"Ejecutar Análisis de Calidad"**.

## Ejemplo de Reporte

El agente genera un reporte en markdown que cubre:

- **Resumen** — Tamaño del dataset, cantidad de columnas, impresión general
- **Esquema** — Tipos de columnas y problemas de tipos
- **Valores Faltantes** — Análisis de nulos por columna con porcentajes
- **Outliers** — Anomalías detectadas vía método IQR
- **Duplicados** — Cantidad y porcentaje de filas duplicadas
- **Consistencia de Fechas** — Problemas de formato en columnas de fecha
- **Correlaciones** — Pares de columnas altamente correlacionados
- **Recomendaciones** — Sugerencias accionables para mejorar la calidad

Se incluye un dataset de ejemplo con errores intencionales en `data/messy_dataset.csv` para probar.

## ¿Por Qué un Agente en Vez de un Script?

Un script tradicional corre todos los análisis en orden fijo sin importar los datos. El agente se adapta:

- ¿No hay columnas numéricas? → Saltea detección de outliers y correlaciones
- ¿Las fechas están bien? → Se enfoca en otros problemas
- ¿Encuentra algo sospechoso? → Investiga más a fondo

Lo más importante: el reporte final no es un dump de números — es una interpretación contextual con recomendaciones específicas para *tu* dataset.
