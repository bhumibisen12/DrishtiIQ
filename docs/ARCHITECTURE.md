# DrishtiIQ Architecture

DrishtiIQ is an AI-powered analytics platform built on a strict separation of responsibilities: **the LLM only plans** (schema interpretation, KPI definitions, transformation steps, SQL text, and report layouts via Pydantic structured outputs), while **deterministic Python code executes** all data ingestion, profiling, ETL, SQL validation/execution, charting, verification, and exports.

## Data-Flow Diagram

```mermaid
flowchart TD
    U[User: Upload CSV/Excel or DB URL + Prompt] --> ING[data/loader.py: Load CSV / Excel / Parquet / SQLAlchemy]
    ING --> PROF[data/profiler.py: Schema, stats, masked LLM summary -> DatasetProfile]
    PROF --> LLM[ai/client.py: Provider-Agnostic Structured LLM Wrapper]
    U --> LLM
    LLM --> AI[ai: Understanding, KPIs, TransformPlan, Copilot Ops]
    AI --> ETL[data/transformer.py + pipeline.py: Deterministic Cleaning + Pandera Validation]
    ETL --> VAL[sql_engine/validator.py: sqlglot Parse, SELECT-only, Allowlist, Row Limit]
    AI --> VAL
    VAL --> DUCK[sql_engine/executor.py: DuckDB Execution with Timeout]
    DUCK --> VER[verification.py: Independent Pandas Numeric Verification]
    DUCK --> REP[report: DashboardSpec + Themes/Templates + Plotly Builders]
    LLM --> REP
    REP --> UI[ui: Streamlit Interactive Dashboard]
    DUCK --> EXP[export: HTML/PDF, Parquet/CSV, Power BI Package + report_spec.json]
    REP --> EXP
```

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `drishtiiq.settings` | Environment-driven settings loaded from `.env` (no hardcoded secrets). |
| `drishtiiq.logging_setup` | Shared secret-redacting structured `loguru` logging setup with stdlib fallback. |
| `drishtiiq.models` | Top-level schema re-exports across data, AI, SQL, and report models. |
| `drishtiiq.data` | Consolidated data pipeline: ingestion (`loader.py`), deterministic profiling & PII masking (`profiler.py`), ETL transforms (`transformer.py`, `pipeline.py`, `validator.py`), and shared Pydantic models (`models.py`). |
| `drishtiiq.ai` | Provider-agnostic LLM wrapper & `MockLLM` (`client.py`), dataset understanding & transform planning (`understanding.py`), Dashboard Copilot (`copilot_models.py`, `copilot_planner.py`, `copilot_applier.py`), and external prompt templates (`prompts/*.md`). |
| `drishtiiq.sql_engine` | Parses and validates LLM-generated SQL (`sqlglot`: `SELECT`-only, table/column allowlists, row limits), executes on `duckdb` with timeout enforcement, provides prebuilt KPI templates, and writes SQLite audit logs. |
| `drishtiiq.verification` | Independent plain-Pandas numeric cross-check against DuckDB KPI, visual, and Copilot SQL outputs. |
| `drishtiiq.report` | Produces, validates, stores, and renders `DashboardSpec` / `ReportSpec` definitions (`designer.py`, `recommender.py`, `renderer.py`, `filter_engine.py`, `storage.py`, `validator.py`), plus JSON themes/templates under `assets/`. |
| `drishtiiq.export` | Exports HTML/PDF reports, Parquet/CSV datasets, and a Power BI-ready package alongside `report_spec.json`. |
| `drishtiiq.ui` | Streamlit-only user interface for upload/connection, understanding, ETL, SQL Q&A, interactive dashboarding, and exports. |

## Core Guardrails

1. **Deterministic Execution Boundary**: The LLM never executes code or mutates data directly.
2. **PII-Safe LLM Boundary**: Raw PII values are masked before leaving deterministic profiling for prompt construction.
3. **SQL Safety Gate**: Every generated query must pass `sqlglot` AST inspection (`SELECT`-only, allowlisted tables/columns, bounded `LIMIT`) before touching DuckDB.
4. **Structured Contracts**: Inter-module data exchange uses Pydantic v2 models (`DatasetProfile`, `KPI`, `TransformPlan`, `QueryPlan`, `DashboardSpec`, `VisualSpec`).
