# Export Fidelity Verification Checklist

Use this checklist for side-by-side manual verification comparing the **Live Dashboard** (`Dashboard` page) with downloaded **HTML**, **PDF**, **CSV/Parquet**, and **Power BI** exports.

## Pre-Flight Setup
- [ ] Launch DrishtiIQ (`python -m streamlit run src/drishtiiq/ui/app.py`) and load **Sample Sales Demo** (or a multi-page dataset).
- [ ] Configure at least **2 pages** in the dashboard (e.g., Executive Summary + Regional Breakdown).
- [ ] Switch **Theme** (e.g., `Dark Mode` or `Sunset`) and **Font** in the sidebar Appearance panel.
- [ ] Apply a **Global Slicer** (e.g., `region = North, East`) **and** click a bar/slice to trigger a **Cross-Filter**.
- [ ] Optional: Drill down on a chart (`Drill Down` button) or resize/reorder a visual via `⚙ Tools`.

## Side-by-Side Comparison: Dashboard vs Export

| Check Area | Live Dashboard Expected | HTML Report Check | PDF Report Check | Pass/Fail |
| --- | --- | --- | --- | --- |
| **Title & Header** | Shows dashboard title, subtitle, dataset name | Shows exact title, subtitle, summary, Dataset, row counts (`filtered of total`), and UTC timestamp | Header shows title, data source, and active filter summary; footer shows timestamp + `Page X of Y` | [ ] |
| **Active Filters** | Active-filter chips match slicers + cross-filters | "Active Filters (Snapshot)" displays identical filter chips (static text, not fake interactive slicers) | Header and in-page filter banner show identical active filter text | [ ] |
| **Page Order & Filtering** | Pages appear in `spec.pages` order; `Current page` exports only selected page | One `<section class="dashboard-page">` per exported page in exact page order; `Current page` exports 1 page | One A4 landscape PDF page (or more if overflowing) per dashboard page with no cross-page visual bleed | [ ] |
| **12-Column Grid** | Side-by-side `width=6` cards share a row; `width=12` spans full row | CSS Grid (`.grid-12`) preserves exact `grid-column: span <width>` row placement | A4 landscape mirrors HTML 12-column CSS Grid with no clipped legends or cut-off charts | [ ] |
| **Theme & Typography** | Background, card background, accent border, palette, and font apply consistently | HTML body, cards, KPI accent borders, tables, and Plotly figures use identical theme colors & font | Background print adjust exact preserves dark/colored themes, card contrast, and font family | [ ] |
| **KPI Cards & Formatting** | KPI cards show `format_kpi_value()` + delta badge (`▲ +X.X%` / `▼ -X.X% vs prior`) | KPI cards match live dashboard numbers and colored delta arrows identically | KPI cards match live dashboard numbers and delta arrows identically | [ ] |
| **Chart Types & Numbers** | Visual titles, chart types, and filtered numbers (hover tooltips) | Offline HTML loads without internet (`Plotly.newPlot` bundled); hover/zoom work and trace numbers match Dashboard | Rendered SVG charts match chart types, legends, axes, and values without overlapping text | [ ] |
| **Data Tables & Row Cap** | Tables show filtered rows cleanly | Table visuals honor `Include data tables` toggle and display `"Showing first N of M rows"` cap | Table visuals render cleanly with `"Showing first N of M rows"` caption | [ ] |
| **Empty Filter Edge Case** | Filtering to zero matching rows shows clear notice without crash | Shows `"No data matches the active filters."` notice with no errors | Shows `"No data matches the active filters."` notice with valid PDF | [ ] |
| **CSV / Parquet / Power BI** | Selecting `Filtered data` vs `All data` changes exported row count | Exported CSV/Parquet match `filtered_df` or full `df` explicitly | Power BI `.zip` contains `report_spec.json` and chosen data scope | [ ] |
| **Missing Renderer UX** | Missing headless browser raises clear `PDFRendererError` in UI | Export page HTML still succeeds even if PDF browser is absent | Shows progress bar while rendering and clear `st.error` message if Chromium/Chrome/Edge is missing | [ ] |

