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
    REP --> UI[ui/app.py: Single-File 6-Page Streamlit App & Copilot]
    DUCK --> EXP[export: HTML, PDF, Parquet/CSV, powerbi_package/]
    REP --> EXP
```

---

## Setup & Quickstart

### Local Python (3.11+)

Recommended clean virtual environment install (**Windows PowerShell**):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install --no-deps -e ".[dev]"
python -m playwright install chromium
python -c "import drishtiiq; print(drishtiiq.__file__)"
python -B -m streamlit run src/drishtiiq/ui/app.py
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
cp .env.example .env
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install --no-deps -e ".[dev]"
python -m playwright install chromium
python -B -m streamlit run src/drishtiiq/ui/app.py
```

> **Notes:**
> - `python -m playwright install chromium` enables pixel-faithful A4 PDF export (or DrishtiIQ falls back to an installed Chrome/Edge browser).
> - `-B` prevents Python from creating `__pycache__` folders; omit `-B` for standard cached execution.
> - To verify all third-party imports under `src/` match `pyproject.toml` and `requirements.txt`, run `python scripts/check_deps.py`.

Or via `make`:

```bash
cp .env.example .env
make install
make run
```

> **Demo Mode (No API Key Required):** By default (`demo_mode = True`), DrishtiIQ runs offline using `MockLLM` and a built-in sample sales dataset. Set `DRISHTIIQ_LLM_API_KEY` (or `DRISHTIIQ_LLM_PROVIDER=ollama` for local models) in `.env` and toggle Demo Mode OFF in the sidebar for live AI planning.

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
| **5. Dashboard** | Power BI-style 16:9 Bento layout driven by `DashboardSpec`, KPI cards with deltas, global slicers, chart cross-filtering, drill-down, 8 themes/templates, Pandas verification badge, and AI Copilot panel. |
| **6. Export** | Page 1 A4 Bento dashboard copy + Page 2+ visual descriptions guide in offline HTML and Chromium PDF, plus `report_spec.json`, Parquet, CSV, and `powerbi_package.zip`. |

---

## Roadmap

- Polars execution backend option for large-scale ETL transforms (`data/transformer.py`)
- PBIP / PBIR Power BI project exporter & Power BI REST API publishing (`export/powerbi.py`)
- Multi-table join planning across related ingested sheets/database tables
- Persistent user workspaces and saved dashboard history

