# Export Fidelity Diagnosis (Step 1 — Read-Only Audit)

> **Scope:** Diagnostic audit only. Zero application or test source files were modified (`scripts/export_compare.py` added to reproduce and measure mismatches).

---

## 1. How Each Export Format Is Produced & Input Fidelity

| Export Format | Entry Function & Call Site | Inputs Passed | Inputs Ignored / Dropped | Layout & Figure Reuse vs Dashboard (`ui/pages/dashboard.py`) |
| --- | --- | --- | --- | --- |
| **HTML Report** (`{slug}_report.html`) | `export_html_report(spec, rendered)` (`src/drishtiiq/export/exporter.py:43-90`), called from `render_export_page()` (`src/drishtiiq/ui/pages/export_page.py:43-50`) | `spec` (`DashboardSpec`), `rendered` (from `render_dashboard(spec, {"main": df, **dashboard_query_data})`) | `FilterState` (global slicers + cross-filters), `dashboard_drill_levels`, `spec.pages`, `VisualPosition` (`row`/`col`/`width`/`height`), `DashboardTheme` container CSS/font, KPI period-over-period delta | **Partial reuse only:** calls `render_dashboard()` -> `render_visual()` (`src/drishtiiq/report/renderer.py:762-793`), so individual Plotly traces/chart `paper_bgcolor` match `render_visual()`, **except**: (1) `render_dashboard()` re-sorts all visuals globally via `enforce_layout_order()` instead of per-page `(position.row, position.col)`, (2) KPI cards render as `go.Indicator` without period delta instead of `st.metric`, and (3) `export_html_report()` builds its own flat vertical `<section class="card">` HTML shell with hardcoded light CSS and `include_plotlyjs="cdn"`. |
| **PDF Report** (`{slug}_report.pdf`) | `export_pdf_report(spec, df, kpis=approved_kpis)` (`src/drishtiiq/export/exporter.py:93-152`), called from `render_export_page()` (`src/drishtiiq/ui/pages/export_page.py:59`) | `spec.title`, `spec.subtitle`, `spec.summary`, `spec.report_id`, unfiltered `df`, `approved_kpis` metadata (`name`, `formula`, `grain`) | **All charts/visuals**, `rendered_visuals`, `FilterState`, `spec.pages`, `VisualPosition`, `DashboardTheme` / fonts / palette, computed KPI numbers & deltas, full dataset rows beyond top 15 & first 6 columns | **Zero reuse:** does NOT call `report/renderer.py` or `ui/pages/dashboard.py` at all. Builds a 2-table ReportLab document (`Approved KPIs` formula table + `Dataset Preview (Top 15 Rows)` of `df[df.columns[:6]].head(15)`) with hardcoded `#2563EB`/`#1E293B` colors and default Helvetica fonts. |
| **Power BI Package** (`{slug}_powerbi_package.zip`) | `export_powerbi_package(spec, df, kpis=..., profile=..., understanding=...)` -> `export_powerbi_package_zip()` -> `FolderPowerBIExporter.export()` (`src/drishtiiq/export/exporter.py:155-171`, `src/drishtiiq/export/powerbi.py:277-409`, `export_page.py:98-104`) | Unfiltered `df` (`tables={table_name: df}`), `spec`, `approved_kpis`, `profile`, `understanding` | `FilterState` (exports unfiltered working `df`), `dashboard_drill_levels`, `DashboardTheme` tokens (only `spec.theme_id` string appears inside `report_spec.json`), visual PNGs/figures | **N/A (metadata + data package):** writes clean Parquet/CSV tables, `data_dictionary.{json,csv}`, heuristic DAX `measures.md`, verbatim `report_spec.json` (preserving `spec.pages` & `VisualSpec`s), and `README.md` assembly steps per page (without `.pbix`). Does not invoke `report/renderer.py`. |
| **Report Spec JSON** (`report_spec.json`) | `export_report_spec_json(spec)` (`src/drishtiiq/export/exporter.py:38-40`, `export_page.py:68`) | `spec` (`DashboardSpec`) | Runtime-only session state (`FilterState`, `dashboard_drill_levels`, `dashboard_query_data` SQL results) | **N/A:** serializes `DashboardSpec` directly as JSON. |
| **Parquet / CSV** (`{slug}.parquet`, `{slug}.csv`) | `export_parquet(df)` / `export_csv(df)` (`src/drishtiiq/export/exporter.py:26-35`, `export_page.py:80,89`) | Unfiltered `df = get_working_dataframe()` (`analytics` -> `clean` -> `raw`) | `FilterState` (global slicers + cross-filters) | **N/A:** raw DataFrame serialization without applying active dashboard filters. |

---

## 2. Reproduction Comparison Table (`scripts/export_compare.py`)

Reproduced on `build_demo_sales_dataframe()` (37 rows) with a 2-page `DashboardSpec` (`theme_id="dark_mode"`, `font_family="Georgia, serif"`, `Page 2 First: Regional & Channel` ordered before `Page 1 Second: Executive Overview`), global slicer `region in ['North', 'East']`, and cross-filter `pie_channel -> channel in ['Direct']`.

Command run: `python scripts/export_compare.py`

### 2A. Dashboard vs Export Overview

| Aspect | App Dashboard (`ui/pages/dashboard.py`) | HTML Export (`export_html_report`) | PDF Export (`export_pdf_report`) |
| --- | --- | --- | --- |
| **Page Order** | Respects `spec.pages` order: `Page 2 First: Regional & Channel` → `Page 1 Second: Executive Overview` | Ignores `spec.pages`; outputs one flat single-stream document sorted globally by `_LAYOUT_PRIORITY` | Ignores `spec.pages`; outputs one static ReportLab flow |
| **Active Filters** | Slicer `region=['North', 'East']` + cross-filter `pie_channel=('channel', ['Direct'])` (with self-exclusion for `pie_channel`) | **None** — all 5 visuals computed on all 37 unfiltered rows | **None** — preview table shows top 15 unfiltered rows (`df.columns[:6]`) |
| **Theme & Fonts** | `theme=dark_mode` (`bg=#0F172A`, `card=#1E293B`, `text=#F8FAFC`), `font=Georgia, serif` | Container CSS hardcoded light (`body bg=#F8FAFC`, `color=#0F172A`, `.card bg=#FFFFFF`, system sans-serif); inner Plotly charts use `#1E293B` + `Georgia, serif` | Hardcoded ReportLab `Helvetica` / `Helvetica-Bold` and `#2563EB` / `#1E293B` table headers |
| **Grid Layout** | 12-column `st.columns(weights)` grid per `(row, col)` per page | Vertical single-column `.card` stack (`max-width: 1200px`) | Two vertical ReportLab tables |

### 2B. Per-Visual Order, Types & Numbers Comparison

| Visual ID | App Title & Type | App Page, Order & Grid | App Filtered Numbers (Plotly/Metric) | HTML Export Order & Type | HTML Export Unfiltered Numbers (Plotly `newPlot`) | PDF Representation |
| --- | --- | --- | --- | --- | --- | --- |
| `pie_channel` | Revenue by Channel (`pie`) | Page 2 First (#1, `r0c0 w=6`) | `sum=22,650.00`; 2 slices (`Direct: 10,365.0`, `Partner: 12,285.0`) *(self cross-filter excluded, global region slicer applied)* | Reordered to **#4** (`pie`) | `sum=76,450.00`; 3 slices (`Direct: 22,530.0`, `Online: 26,850.0`, `Partner: 27,070.0`) | **Omitted** (no charts in PDF) |
| `tbl_detail` | Revenue Detail Table (`table`) | Page 2 First (#2, `r1c0 w=12`) | `rows=6` | Reordered to **#5** (`table`) | `rows=37` | **Omitted** (replaced by raw top-15 table) |
| `kpi_rev` | Total Revenue (`kpi_card` via `st.metric`) | Page 1 Second (#3, `r0c0 w=6`) | `value=10,365.00`; `delta=-19.4%` vs prior | Reordered to **#1** (`indicator`, no delta) | `indicator value=76450.0` (no delta) | **Omitted value** (only formula string `"Sum of revenue"`, grain `"overall"`) |
| `bar_region` | Revenue by Region (`bar`) | Page 1 Second (#4, `r1c0 w=6`) | `points=2`; `sum=10,365.00` (`East`, `North`) | Reordered to **#3** (`bar`) | `points=8`; `sum=76,450.00` | **Omitted** (no charts in PDF) |
| `line_trend` | Monthly Revenue Trend (`scatter`) | Page 1 Second (#5, `r2c0 w=12`) | `points=6`; `sum=10,365.00` | Reordered to **#2** (`scatter`) | `points=6`; `sum=76,450.00` | **Omitted** (no charts in PDF) |

---

## 3. Root Causes (Exact File & Line Citations)

| # | Root Cause Category | File & Line(s) | Exact Mechanism Causing Export Mismatch |
| --- | --- | --- | --- |
| 1 | **Export page ignores active `FilterState` (slicers & cross-filters)** | `src/drishtiiq/ui/pages/export_page.py:25,43-44,50,59,80,89,98` | Reads `df = get_working_dataframe()` and passes unfiltered `query_data = {"main": df, ...}` to `render_dashboard()`, `export_pdf_report()`, `export_parquet()`, `export_csv()`, and `export_powerbi_package()`. `get_filter_state()` / `apply_filter_state()` / DuckDB filtered query helpers are never called on the Export page. |
| 2 | **`render_dashboard()` has no filter or page awareness and re-sorts visuals** | `src/drishtiiq/report/renderer.py:762-793` (`L767` specifically) | `render_dashboard(spec, query_data)` runs `ordered = enforce_layout_order(spec.visuals)`, which sorts every visual across all pages by `_LAYOUT_PRIORITY` (`kpi -> trend -> breakdown -> table`), discarding `spec.pages`, user visual ordering (`Move Up`/`Move Down`), and `VisualPosition`. It also lacks `FilterState` / `exclude_source_visual_id` / `highlight_values`. |
| 3 | **PDF export drops all dashboard visuals, numbers, pages, and theme** | `src/drishtiiq/export/exporter.py:93-152` | `export_pdf_report(spec, df, kpis=None)` does not take `rendered_visuals`, `FilterState`, or `DashboardTheme`. It only emits `spec.title/subtitle/summary`, a KPI formula/grain metadata table (hardcoded `#2563EB`), and `df[df.columns[:6]].head(15)` (hardcoded `#1E293B`) using default Helvetica styles — zero charts or computed values. |
| 4 | **HTML export hardcodes light CSS, drops 12-column grid, drops pages, drops filters** | `src/drishtiiq/export/exporter.py:43-90` (`L52-58`, `L66-75`, `L54`) | Loops flatly over `rendered_visuals` inside single-column `.card` blocks (ignoring `spec.pages` and `VisualPosition.row/col/width/height`), hardcodes light body/card colors (`#F8FAFC`/`#FFFFFF`/`#0F172A`) and system sans-serif instead of reading `get_dashboard_theme(spec.theme_id)` / `spec.font_family`, renders no active filter summary banner, and relies on `include_plotlyjs="cdn"` (blank charts offline). |
| 5 | **KPI cards render differently in live app vs exported `render_dashboard()`** | `src/drishtiiq/ui/pages/dashboard.py:1119-1126` vs `src/drishtiiq/report/renderer.py:495-530,779` | Live app renders `card`/`kpi_card` via `st.metric(..., delta=...)` using `compute_kpi_period_delta()`, whereas `render_dashboard()` renders `go.Indicator` without period-over-period delta. |
| 6 | **Categorical drill-down state not persisted into `DashboardSpec`** | `src/drishtiiq/ui/pages/dashboard.py:739,771-784,1129-1132` vs `export_page.py:33-44` | Clicking Drill Up/Down on categorical `drill_path` mutates `st.session_state["dashboard_drill_levels"]` instead of `DashboardSpec`, so `export_page.py` renders the base un-drilled `vis.x_column`. *(Note: chart type, width, move up/down, date_grain, theme, and template controls DO update `DashboardSpec` via `set_dashboard_spec()`.)* |

---

## 4. Existing Export Test Coverage & Gaps

| Test File & Test Name | What It Currently Asserts | Verification / Fidelity Gaps |
| --- | --- | --- |
| `tests/test_export.py::test_all_export_formats_produce_valid_artifacts` (`L23-72`) | `csv_bytes` contains header; `parquet_bytes` restores 2 rows; `report_spec.json` title matches; `html_bytes` contains `<!DOCTYPE html>`, `spec.title`, `"plotly"`; `pdf_bytes.startswith(b"%PDF")`; Power BI ZIP contains 7 expected file paths and no `.pbix`. | Does NOT verify visual count, visual titles, chart types, numeric values inside HTML Plotly traces or PDF content, multi-page ordering, 12-col grid CSS, dark/custom theme colors/fonts, or filtered (`FilterState`) vs unfiltered data; only checks 1 minimal single-page unfiltered spec (`2` rows) and `pdf_bytes.startswith(b"%PDF")`. |
| `tests/test_powerbi_export.py::test_export_powerbi_package_dir_creates_full_structure` (`L21-116`) & `test_folder_exporter_requires_non_empty_tables` (`L118-123`) | Verifies Parquet/CSV round-trip row counts, enriched `data_dictionary.json`, DAX snippets in `measures.md`, `ReportSpec` JSON round-trip, page headings in `README.md`, and error on empty tables. | Does NOT test filtered export, active filter documentation, or theme export metadata. |
| `tests/test_e2e_pipeline.py::test_end_to_end_csv_to_export_pipeline` (`L133-147`) | Asserts `b"<!DOCTYPE html>" in html_bytes`, `pdf_bytes.startswith(b"%PDF")`, and `measures.md`/`report_spec.json` file creation. | Same superficial smoke checks on HTML/PDF bytes; zero content, filter, page, or visual fidelity assertions. |
| `tests/test_ui.py::test_streamlit_end_to_end_workflow` (`L218-234`) | Runs `render_export_page()` via `AppTest` with analytics df + dashboard spec + kpis and asserts `not at_exp.exception`. | Does NOT click/inspect download payloads, does NOT set `dashboard_filter_state` or multi-page spec, and does NOT compare exported HTML/PDF outputs against the `Dashboard` page `AppTest` output. |

---

## 5. Full Test Suite Baseline Run

| Command | Outcome | Notes |
| --- | --- | --- |
| `python -m pytest -q` | **220 passed** (`0` failed, `0` skipped) | Run in 40s prior to adding `docs/export_diagnosis.md`; zero application or test code was changed. |

