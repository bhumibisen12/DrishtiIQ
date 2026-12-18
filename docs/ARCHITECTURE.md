# Datavora Architecture

Datavora is an AI-powered analytics platform built on a strict separation of responsibilities: **the LLM only plans** (schema interpretation, KPI definitions, transformation steps, SQL text, and report layouts via Pydantic structured outputs), while **deterministic Python code executes** all data ingestion, profiling, ETL, SQL validation/execution, charting, and exports.

## Data-Flow Diagram

```mermaid
flowchart TD
    U[User: Upload CSV/Excel or DB URL + Prompt] --> ING[ingestion: Load CSV / Excel / SQLAlchemy]
    ING --> PROF[profiling: Schema, stats, samples -> DatasetProfile]
    PROF --> LLM[llm/client.py: Provider-Agnostic Structured LLM Wrapper]
    U --> LLM
    LLM --> AI[ai: Business Context, KPIs, TransformPlan, QueryPlan]
    AI --> ETL[etl: Deterministic Cleaning & Transforms via pandas/polars + pandera]
    ETL --> VAL[sql_engine/validator.py: sqlglot Parse, SELECT-only, Allowlist, Row Limit]
    AI --> VAL
    VAL --> DUCK[sql_engine/executor.py: DuckDB Execution with Timeout]
    DUCK --> REP[report: AI ReportSpec -> Validated VisualSpec + Plotly Builders]
    LLM --> REP
    REP --> UI[ui: Streamlit Interactive Dashboard]
    DUCK --> EXP[export: HTML/PDF, Parquet/CSV, Power BI Package + report_spec.json]
    REP --> EXP
```

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `datavora.config` | Environment-driven settings loaded from `.env` (no hardcoded secrets). |
| `datavora.utils` | Shared utilities including structured `loguru` logging setup. |
| `datavora.llm` | Single provider-agnostic LLM client wrapper enforcing Pydantic structured outputs. |
| `datavora.ingestion` | Reads uploaded CSV/Excel files (`pandas`, `openpyxl`) or connects to external databases via `sqlalchemy`. |
| `datavora.profiling` | Computes deterministic column types, null/uniqueness stats, and builds `DatasetProfile`. |
| `datavora.ai` | Orchestrates AI planning prompts to produce `KPI`, `TransformPlan`, and `QueryPlan` models. |
| `datavora.etl` | Executes deterministic cleaning/transformation steps (`pandas`/`polars`) and schema checks (`pandera`). |
| `datavora.sql_engine` | Parses and validates LLM-generated SQL (`sqlglot`: `SELECT`-only, table/column allowlists, row limits) and executes on `duckdb` with timeout enforcement. |
| `datavora.report` | Produces and validates `ReportSpec` / `VisualSpec` definitions and builds deterministic `plotly` figures. |
| `datavora.export` | Exports HTML/PDF reports, Parquet/CSV datasets, and a Power BI-ready package alongside `report_spec.json`. |
| `datavora.ui` | Streamlit-only user interface for upload/connection, prompt input, dashboard rendering, and downloads. |

## Core Guardrails

1. **Deterministic Execution Boundary**: The LLM never executes code or mutates data directly.
2. **SQL Safety Gate**: Every generated query must pass `sqlglot` AST inspection (`SELECT`-only, allowlisted tables/columns, bounded `LIMIT`) before touching DuckDB.
3. **Structured Contracts**: Inter-module data exchange uses Pydantic v2 models (`DatasetProfile`, `KPI`, `TransformPlan`, `QueryPlan`, `ReportSpec`, `VisualSpec`).

