<p align="center">
  <img src="assets/drishtiiq_logo.png" alt="DrishtiIQ Logo" width="320" />
</p>

# DrishtiIQ

[![CI](https://github.com/bhumibisen12/DrishtiIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/bhumibisen12/DrishtiIQ/actions/workflows/ci.yml)

**DrishtiIQ** is a Python-first, AI-powered analytics platform built on a strict separation of duties: **the LLM only plans** (schema understanding, KPI proposals, typed ETL steps, DuckDB SQL text, and declarative report specifications via Pydantic v2), while **deterministic Python executes** all ingestion, profiling, cleaning, SQL validation, charting, and exports.

---

## Features

- **Multi-Source Ingestion**: Upload `.csv`, multi-sheet `.xlsx`, or `.parquet`, or connect SQLAlchemy databases with auto-detected encoding, delimiter, and header rows, persisted immutably as raw Parquet in `data/raw/<dataset_id>/`.
- **Deterministic Profiling**: Computes row/column counts, inferred dtypes, semantic types (`id`, `date`, `category`, `measure`, `text`), null %, duplicates, summary stats, IQR outliers, primary key candidates, and a compact JSON summary for the LLM.
- **AI Dataset Understanding & KPI Review**: Uses externalized markdown prompts (`src/drishtiiq/ai/prompts/*.md`) and a provider-agnostic LLM client (`src/drishtiiq/ai/client.py`) with retries, timeouts, JSON-schema validation, `MockLLM` offline demo mode, and human-in-the-loop KPI approval/editing.
- **Deterministic ETL & Pandera Validation**: Executes 10 allowlisted step types (`drop_duplicates`, `fill_nulls`, `cast_type`, `parse_date`, `rename_column`, `trim_text`, `standardize_category`, `filter_rows`, `derive_column`, `aggregate`) across `raw -> clean -> analytics` Parquet layers, loads DuckDB, and validates with Pandera.
- **Guarded DuckDB SQL Engine**: Parses candidate SQL via `sqlglot` (DuckDB dialect), rejects comments/multi-statements/DDL/DML/file-system functions, enforces table & column allowlists, auto-adds `LIMIT`, enforces query timeouts, retries failed SQL via LLM up to 2 times, includes 8 prebuilt deterministic KPI templates, and logs every query to SQLite.
- **AI Report Designer & Plotly Dashboard**: Outputs a validated `ReportSpec` (with deterministic fallback if invalid), enforces layout ordering (`card -> trend -> breakdown -> table`), and renders interactive Plotly charts in a multipage Streamlit UI.
- **Multi-Format Exports & Power BI Package**: Exports HTML reports, PDF reports, Parquet/CSV, `report_spec.json`, and a modular `powerbi_package/` folder (clean Parquet/CSV tables, data dictionary, `measures.md` DAX suggestions, `report_spec.json`, and `README.md`).

---

## Architecture

```mermaid
flowchart TD
    U[User: Upload CSV/Excel or DB URL + Prompt] --> ING[data/loader.py: CSV / XLSX / Parquet / SQLAlchemy]
    ING --> PROF[data/profiler.py: Deterministic Stats -> DatasetProfile]
    PROF --> LLM[ai/client.py: Provider-Agnostic Wrapper + MockLLM]
    U --> LLM
    LLM --> AI[ai: Understanding + Approved KPIs + TransformPlan + Copilot]
    AI --> ETL[data/transformer.py + pipeline.py: 10 Allowlisted Steps + Pandera -> raw/clean/analytics Parquet + DuckDB]
    ETL --> VAL[sql_engine/validator.py: sqlglot AST Guardrails]
    AI --> VAL
    VAL --> DUCK[sql_engine/executor.py: DuckDB Timeout + SQLite Audit]
    DUCK --> REP[report: DashboardSpec Validator + Fallback + Plotly Renderer]
    LLM --> REP
    REP --> UI[ui: 6-Page Streamlit Dashboard]
    DUCK --> EXP[export: HTML, PDF, Parquet/CSV, powerbi_package/]
    REP --> EXP
```

---

## Setup & Quickstart

### Local Python (3.11+)

Recommended clean virtual environment install:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
cp .env.example .env
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -c "import drishtiiq; print(drishtiiq.__file__)"
python -m streamlit run src/drishtiiq/ui/app.py
```

For reproducible pinned builds, install from `requirements.lock`:

```bash
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
```

To verify all third-party imports under `src/` match `pyproject.toml` and `requirements.txt`:

```bash
python scripts/check_deps.py
```

Or via `make`:

```bash
cp .env.example .env
make install
make run
```

> **Demo Mode (No API Key Required):** If `DRISHTIIQ_LLM_API_KEY` is unset (or toggled on in the sidebar), DrishtiIQ runs offline using `MockLLM` and a built-in sample sales dataset.

### Docker & Docker Compose

```bash
cp .env.example .env
docker compose -f deploy/docker-compose.yml up --build
```

Open `http://localhost:8501` in your browser.

### Development Commands

- `make lint` — run `ruff check .` and `ruff format --check .`
- `make test` — run the full `pytest` suite
- `make coverage` — run `pytest` with terminal line-by-line coverage report

---

## Screenshots & UI Walkthrough

| Page | Description |
| --- | --- |
| **1. Home / Upload** | Drag-and-drop CSV/XLSX/Parquet upload, SQLAlchemy DB form, Demo Mode quick-load, profiling cards, and 0–100% Data Quality Score. |
| **2. Understand** | AI-detected business domain, column meanings, quality warnings, and interactive KPI approval/rename controls. |
| **3. Clean Data** | Editable `TransformPlan` steps & JSON, before/after raw vs. clean preview, and step-level transformation log. |
| **4. Ask & Analyze** | Natural-language SQL chat over DuckDB analytics tables, expandable generated SQL, and one-click "Add to dashboard". |
| **5. Dashboard** | Top `st.metric` KPI cards, global date & category slicers, 2-column Plotly chart grid, and layout regeneration. |
| **6. Export** | One-click downloads for HTML, PDF, `report_spec.json`, Parquet, CSV, and `powerbi_package.zip`. |

*(Add captured PNG screenshots under `docs/screenshots/` once deployed in your target environment.)*

---

## Roadmap

- Polars execution backend option for large-scale ETL transforms (`data/transformer.py`)
- PBIP / PBIR Power BI project exporter & Power BI REST API publishing (`export/powerbi.py`)
- Multi-table join planning across related ingested sheets/database tables
- Persistent user workspaces and saved dashboard history

