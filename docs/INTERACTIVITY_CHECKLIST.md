# How Interactivity Works — Test Checklist

Every interactive control on the DrishtiIQ **Dashboard** page is driven by `DashboardSpec` and `FilterState`. Use this checklist to verify behavior manually or in automated tests.

## 1. Cross-Filtering & Cross-Highlight
- [ ] Click or lasso-select a bar, pie/donut slice, scatter point, or map region on any chart (`on_select="rerun"`).
- [ ] Confirm `FilterState.cross_filters` records `(x_column, selected_values)` for that visual ID.
- [ ] Confirm **all other visuals** (KPI cards, charts, tables) filter down to the selected subset while the source visual highlights selected marks and dims unselected marks (`opacity=0.3` / slice pull).

## 2. Global Slicers Panel
- [ ] Adjust the **Date Range** slider -> confirm all KPI cards and visuals update.
- [ ] Pick items in **Category Multiselect** slicers -> confirm all visuals filter consistently.
- [ ] Narrow a **Numeric Range** slider -> confirm records outside `[min, max]` are excluded.
- [ ] Type a keyword in **Search across records** -> confirm case-insensitive matching across text/category columns.

## 3. Active-Filter Chips & Clear All
- [ ] Confirm each active slicer, search query, and cross-filter renders a chip badge at the top (`<label> ✕`).
- [ ] Click `✕` on a single chip -> confirm only that filter is removed and visuals refresh.
- [ ] Click **Clear all filters** -> confirm `FilterState` resets and full dataset returns.

## 4. Drill-Down / Drill-Up
- [ ] On a date-axis visual, click **⬇ Drill Down** (`Year -> Quarter -> Month -> Day`) and **⬆ Drill Up** -> confirm `DashboardSpec.visuals[*].date_grain` updates and Undo reverts it.
- [ ] On a categorical visual with `interactions.drill_path` (e.g., `Category -> Subcategory -> Product`), click **⬇ Drill Down** and **⬆ Drill Up** -> confirm the active `x_column` steps along the hierarchy.

## 5. Per-Visual Toolbar & 12-Column Grid Editing
- [ ] Open **⚙ Tools** on a visual and change **Chart type** -> confirm compatible types only are listed and the chart re-renders.
- [ ] Change **Width** (`S` / `M` / `L` / `Full`) -> confirm `visual.position.width` updates on the 12-column grid.
- [ ] Click **⬅ Move Up** / **➡ Move Down** -> confirm visual ordering updates in `DashboardSpec`.
- [ ] Toggle **Show Data** -> confirm the exact aggregated visual DataFrame appears below the chart.
- [ ] Toggle **View SQL** -> confirm the `sqlglot`-validated DuckDB SQL query displays.
- [ ] Click **Download CSV** (and **Download PNG** when `kaleido` is installed, or Plotly camera icon in-browser).
- [ ] Click **Expand** / **Collapse** -> confirm visual expands to full 12-column width and collapses back.
- [ ] Click **Remove Visual** then **Undo** -> confirm the visual is removed and cleanly restored via `DashboardHistory`.

## 6. KPI Period Delta & Caching Performance
- [ ] Confirm KPI cards (`st.metric`) display period-over-period delta % with colored arrows when a date column exists.
- [ ] Confirm DuckDB filtered queries execute via `@st.cache_data` keyed by `(spec_hash, filters_hash)` with loading spinners.

