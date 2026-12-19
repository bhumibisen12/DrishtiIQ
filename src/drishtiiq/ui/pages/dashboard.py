"""Page 5: Power BI-style interactive Dashboard driven strictly by `DashboardSpec`."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import date
from html import escape as html_escape
from typing import TYPE_CHECKING, Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from drishtiiq.report import (
    DATE_DRILL_HIERARCHY,
    SUPPORTED_TEMPLATE_IDS,
    SUPPORTED_THEME_IDS,
    DashboardSpec,
    DashboardValidationError,
    FilterChip,
    FilterState,
    GlobalFilterSpec,
    ReportPage,
    VisualPosition,
    VisualSpec,
    apply_drill_to_visual,
    apply_filter_state,
    apply_template,
    assign_grid_positions,
    build_filtered_duckdb_sql,
    build_report_snapshot,
    build_visual_sql,
    compatible_chart_types,
    compute_kpi_period_delta,
    design_dashboard,
    extract_selection_values,
    format_kpi_delta,
    format_kpi_value,
    get_dashboard_template,
    get_dashboard_theme,
    list_saved_dashboards,
    load_dashboard_spec,
    partition_bento_visuals,
    prepare_visual_data,
    recommend_charts,
    render_visual,
    save_dashboard_spec,
    validate_dashboard_spec,
)
from drishtiiq.settings import get_settings

if TYPE_CHECKING:
    from drishtiiq.data.models import DatasetProfile
from drishtiiq.logging_setup import get_logger
from drishtiiq.sql_engine import SQLExecutionError, SQLValidationError
from drishtiiq.ui.components import render_copilot_panel
from drishtiiq.ui.state import (
    bump_plot_generations,
    can_redo_dashboard,
    can_undo_dashboard,
    get_active_llm_client,
    get_cached_sql_engine,
    get_dashboard_spec,
    get_filter_state,
    get_working_dataframe,
    redo_dashboard,
    set_dashboard_spec,
    set_filter_state,
    sync_slicer_widgets_to_filter_state,
    undo_dashboard,
)
from drishtiiq.verification import VerificationResult, verify_chart_visual

logger = get_logger(__name__)

_SIZE_TO_WIDTH: dict[str, tuple[int, str, str]] = {
    "S": (4, "sm", "third"),
    "M": (6, "md", "half"),
    "L": (8, "lg", "half"),
    "Full": (12, "full", "full"),
}
_WIDTH_TO_SIZE_LABEL: dict[int, str] = {4: "S", 6: "M", 8: "L", 12: "Full"}


_FONT_OPTIONS: list[str] = [
    "Theme Default",
    "Inter, Segoe UI, sans-serif",
    "Segoe UI, Arial, sans-serif",
    "Roboto, Helvetica, sans-serif",
    "Georgia, serif",
    "JetBrains Mono, Consolas, monospace",
]


def _apply_theme_css(spec: DashboardSpec) -> None:
    """Inject active theme CSS derived strictly from `DashboardSpec`."""
    theme = get_dashboard_theme(spec.theme_id)
    effective_font = spec.font_family or theme.font_family
    pad_card = "8px 12px" if spec.density == "compact" else "12px 16px"
    block_gap = "0.5rem" if spec.density == "compact" else "0.75rem"
    heading_weight = str(theme.title_style.get("font_weight", "700"))
    heading_transform = str(theme.title_style.get("text_transform", "none"))
    heading_spacing = str(theme.title_style.get("letter_spacing", "normal"))
    kpi_size = theme.font_sizes.get("kpi_value", 24)
    title_size = theme.font_sizes.get("title", 22)
    card_title_size = theme.font_sizes.get("card_title", 14)
    is_dark = theme.plotly_template == "plotly_dark"
    tile_border = (
        f"1px solid {theme.accent_color}44" if is_dark else "1px solid rgba(148, 163, 184, 0.28)"
    )

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {theme.background};
            color: {theme.text_color};
            font-family: {effective_font};
        }}
        .stApp .block-container {{
            max-width: 1660px;
            margin: 0 auto;
            padding-top: 0.75rem;
            padding-bottom: 1.5rem;
        }}
        .bento-16x9-anchor + div[data-testid="stHorizontalBlock"] {{
            width: 100%;
            max-width: 1600px;
            min-height: 900px;
            aspect-ratio: 16 / 9;
            margin: 0 auto;
            box-sizing: border-box;
        }}
        .stApp h1, .stApp h2, .stApp h3 {{
            color: {theme.text_color};
            font-family: {effective_font};
            font-weight: {heading_weight};
            text-transform: {heading_transform};
            letter-spacing: {heading_spacing};
        }}
        .stApp h1 {{
            font-size: {title_size}px;
        }}
        .bento-hero {{
            background: linear-gradient(
                135deg, {theme.card_background} 0%, {theme.background} 100%
            );
            border: {tile_border};
            border-left: 5px solid {theme.accent_color};
            border-radius: {theme.border_radius};
            box-shadow: {theme.shadow};
            padding: 12px 14px;
            margin-bottom: 0.45rem;
        }}
        .bento-hero-title {{
            font-size: {title_size}px;
            font-weight: {heading_weight};
            color: {theme.text_color};
            margin: 0 0 2px 0;
            line-height: 1.2;
        }}
        .bento-hero-sub {{
            font-size: 12px;
            color: {theme.text_color};
            opacity: 0.82;
            margin: 0;
        }}
        div[data-testid="stVerticalBlock"] {{
            gap: {block_gap};
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {theme.card_background};
            border: {tile_border};
            border-radius: {theme.border_radius};
            box-shadow: {theme.shadow};
            padding: 8px 10px;
        }}
        div[data-testid="stMetric"] {{
            background-color: {theme.card_background};
            color: {theme.text_color};
            border: {tile_border};
            border-top: 3px solid {theme.accent_color};
            padding: {pad_card};
            border-radius: {theme.border_radius};
            box-shadow: {theme.shadow};
            font-family: {effective_font};
        }}
        div[data-testid="stMetric"] label {{
            font-size: {card_title_size}px;
            color: {theme.text_color};
            opacity: 0.9;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: {kpi_size}px;
            font-weight: 700;
            color: {theme.text_color};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_appearance_sidebar(
    spec: DashboardSpec,
    profile: DatasetProfile,
    query_data_map: dict[str, pd.DataFrame],
) -> DashboardSpec:
    """Render the Sidebar Appearance panel (templates, themes, font, density, custom palette)."""
    last_vals: dict[str, str] = st.session_state.setdefault("_appearance_last_vals", {})
    current_font_choice = spec.font_family or "Theme Default"

    sync_pairs = [
        ("template", "dash_template_select", spec.template_id),
        ("theme", "dash_theme_select", spec.theme_id),
        ("font", "dash_font_select", current_font_choice),
        ("density", "dash_density_radio", spec.density),
    ]
    for field_key, widget_key, spec_val in sync_pairs:
        if (
            field_key in last_vals
            and last_vals[field_key] != spec_val
            and st.session_state.get(widget_key) == last_vals[field_key]
        ):
            st.session_state[widget_key] = spec_val
        last_vals[field_key] = spec_val

    with st.sidebar:
        st.divider()
        st.subheader("Appearance")

        tpl_options = list(SUPPORTED_TEMPLATE_IDS)
        tpl_idx = tpl_options.index(spec.template_id) if spec.template_id in tpl_options else 0
        chosen_template = st.selectbox(
            "Template",
            options=tpl_options,
            index=tpl_idx,
            format_func=lambda tid: get_dashboard_template(tid).name,
            key="dash_template_select",
        )
        tpl_obj = get_dashboard_template(chosen_template)
        preview_rows = "".join(
            f"<div style='font-family:monospace;font-size:11px;line-height:1.35;"
            f"padding:2px 6px;margin:2px 0;background:rgba(128,128,128,0.12);"
            f"border-radius:4px;'>{row}</div>"
            for row in tpl_obj.preview_layout
        )
        st.markdown(
            f"<div style='border:1px solid rgba(128,128,128,0.25);padding:6px;border-radius:6px;"
            f"margin-bottom:8px;'>"
            f"<div style='font-size:11px;font-weight:600;margin-bottom:4px;'>"
            f"Template Preview: {tpl_obj.name}</div>{preview_rows}"
            f"<div style='font-size:11px;opacity:0.8;margin-top:4px;'>{tpl_obj.description}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        theme_options = list(SUPPORTED_THEME_IDS)
        theme_idx = theme_options.index(spec.theme_id) if spec.theme_id in theme_options else 0
        chosen_theme = st.selectbox(
            "Theme",
            options=theme_options,
            index=theme_idx,
            format_func=lambda tid: get_dashboard_theme(tid).name,
            key="dash_theme_select",
        )
        theme_obj = get_dashboard_theme(chosen_theme)
        effective_palette = spec.custom_palette if spec.custom_palette else theme_obj.color_palette
        swatches_html = "".join(
            f"<span title='{c}' style='display:inline-block;width:14px;height:14px;"
            f"border-radius:50%;background:{c};margin-right:4px;"
            f"border:1px solid rgba(0,0,0,0.2);'></span>"
            for c in effective_palette
        )
        st.markdown(
            f"<div style='margin:4px 0 8px 0;'>{swatches_html}</div>", unsafe_allow_html=True
        )

        font_options = list(_FONT_OPTIONS)
        if current_font_choice not in font_options:
            font_options.append(current_font_choice)
        font_idx = font_options.index(current_font_choice)
        chosen_font = st.selectbox(
            "Font Family",
            options=font_options,
            index=font_idx,
            key="dash_font_select",
        )
        next_font = None if chosen_font == "Theme Default" else chosen_font

        density_options = ["comfortable", "compact"]
        density_idx = density_options.index(spec.density) if spec.density in density_options else 0
        chosen_density = st.radio(
            "Layout Density",
            options=density_options,
            index=density_idx,
            horizontal=True,
            key="dash_density_radio",
        )

        use_custom_palette = st.checkbox(
            "Custom Palette",
            value=bool(spec.custom_palette),
            key="dash_custom_palette_toggle",
        )
        next_custom_palette: list[str] = []
        if use_custom_palette:
            seed_colors = (
                spec.custom_palette
                if len(spec.custom_palette) >= 4
                else theme_obj.color_palette[:4]
            )
            p_cols = st.columns(4)
            picked: list[str] = []
            for idx_c, col_w in enumerate(p_cols):
                with col_w:
                    picked.append(
                        st.color_picker(
                            f"C{idx_c + 1}",
                            value=seed_colors[idx_c],
                            key=f"dash_palette_c{idx_c}",
                            label_visibility="collapsed",
                        )
                    )
            next_custom_palette = picked + list(theme_obj.color_palette[4:])

        # Live mini theme preview
        preview_palette = next_custom_palette if next_custom_palette else theme_obj.color_palette
        preview_bars = "".join(
            f"<span style='display:inline-block;width:16%;height:{h}px;"
            f"background:{preview_palette[i % len(preview_palette)]};"
            f"border-radius:3px 3px 0 0;margin-right:3%;'></span>"
            for i, h in enumerate([16, 26, 20, 30, 22])
        )
        preview_font = next_font or theme_obj.font_family
        st.markdown(
            f"<div style='background:{theme_obj.background};padding:8px;"
            f"border-radius:{theme_obj.border_radius};border:1px solid rgba(128,128,128,0.25);"
            f"font-family:{preview_font};color:{theme_obj.text_color};margin-top:6px;'>"
            f"<div style='font-size:11px;font-weight:700;margin-bottom:4px;'>"
            f"Live Preview — {theme_obj.name}</div>"
            f"<div style='background:{theme_obj.card_background};padding:6px 8px;"
            f"border-radius:{theme_obj.border_radius};box-shadow:{theme_obj.shadow};"
            f"border-left:3px solid {theme_obj.accent_color};'>"
            f"<div style='font-size:10px;opacity:0.8;'>Sample KPI</div>"
            f"<div style='font-size:14px;font-weight:700;'>$142,800</div>"
            f"<div style='margin-top:6px;height:32px;display:flex;align-items:flex-end;'>"
            f"{preview_bars}</div></div></div>",
            unsafe_allow_html=True,
        )

        # Apply template switch first if changed, preserving filters & custom edits
        if chosen_template != spec.template_id:
            templated = apply_template(
                chosen_template,
                profile,
                current_spec=spec.model_copy(
                    update={
                        "theme_id": chosen_theme,
                        "font_family": next_font,
                        "density": chosen_density,
                        "custom_palette": next_custom_palette,
                    }
                ),
            )
            validated = validate_dashboard_spec(templated, query_data_map)
            last_vals["template"] = chosen_template
            last_vals["theme"] = chosen_theme
            last_vals["font"] = chosen_font
            last_vals["density"] = chosen_density
            set_dashboard_spec(validated, record_history=True)
            st.rerun()

        if (
            chosen_theme != spec.theme_id
            or next_font != spec.font_family
            or chosen_density != spec.density
            or next_custom_palette != spec.custom_palette
        ):
            updated = spec.model_copy(
                update={
                    "theme_id": chosen_theme,
                    "font_family": next_font,
                    "density": chosen_density,
                    "custom_palette": next_custom_palette,
                }
            )
            last_vals["theme"] = chosen_theme
            last_vals["font"] = chosen_font
            last_vals["density"] = chosen_density
            set_dashboard_spec(updated, record_history=True)
            st.rerun()

    return spec


def _spec_hash(spec: DashboardSpec) -> str:
    return hashlib.sha256(spec.model_dump_json().encode("utf-8")).hexdigest()[:16]


@st.cache_data(show_spinner=False)
def _cached_filtered_dataframe(
    spec_hash: str,
    filters_hash: str,
    exclude_vid: str | None,
    duckdb_path_str: str | None,
    audit_db_path_str: str | None,
    analytics_table: str | None,
    columns: tuple[str, ...],
    filter_state_json: str,
    _fallback_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return filtered DataFrame cached by `(spec_hash, filters_hash)`, via DuckDB when ready."""
    state = FilterState.model_validate_json(filter_state_json)
    if duckdb_path_str and audit_db_path_str and analytics_table and columns:
        try:
            sql = build_filtered_duckdb_sql(
                analytics_table,
                list(columns),
                state,
                exclude_source_visual_id=exclude_vid,
            )
            engine = get_cached_sql_engine(duckdb_path_str, audit_db_path_str)
            res = engine.execute_sql(
                sql,
                allowed_tables={analytics_table: set(columns)},
                source="direct",
            )
            return res.dataframe
        except (SQLValidationError, SQLExecutionError, ValueError) as exc:
            logger.warning(f"DuckDB filter query fallback to pandas ({exc})")

    return apply_filter_state(_fallback_df, state, exclude_source_visual_id=exclude_vid)


def _reflow_grid_preserving_widths(visuals: list[VisualSpec]) -> list[VisualSpec]:
    """Recompute `(row, col)` positions sequentially while preserving each visual's width."""
    positioned: list[VisualSpec] = []
    current_row = 0
    current_col = 0
    for vis in visuals:
        width = max(1, min(12, vis.position.width))
        height = vis.position.height
        if current_col + width > 12:
            current_row += 1
            current_col = 0
        pos = VisualPosition(row=current_row, col=current_col, width=width, height=height)
        positioned.append(vis.model_copy(update={"position": pos}))
        current_col += width
        if current_col >= 12:
            current_row += 1
            current_col = 0
    return positioned


def _update_single_visual_in_spec(
    spec: DashboardSpec,
    updated_vis: VisualSpec,
    *,
    reflow: bool = False,
) -> None:
    """Replace `updated_vis` inside `DashboardSpec` and push to undo history."""
    new_visuals = [updated_vis if v.visual_id == updated_vis.visual_id else v for v in spec.visuals]
    if reflow:
        new_visuals = _reflow_grid_preserving_widths(new_visuals)
    set_dashboard_spec(spec.model_copy(update={"visuals": new_visuals}), record_history=True)


def _move_visual(spec: DashboardSpec, visual_id: str, direction: int) -> None:
    """Reorder a visual earlier (`-1`) or later (`+1`) in `DashboardSpec`."""
    visuals = list(spec.visuals)
    idx = next((i for i, v in enumerate(visuals) if v.visual_id == visual_id), None)
    if idx is None:
        return
    new_idx = idx + direction
    if not 0 <= new_idx < len(visuals):
        return
    visuals[idx], visuals[new_idx] = visuals[new_idx], visuals[idx]
    reflowed = _reflow_grid_preserving_widths(visuals)
    set_dashboard_spec(spec.model_copy(update={"visuals": reflowed}), record_history=True)


def _remove_visual(spec: DashboardSpec, visual_id: str) -> None:
    """Remove a visual from `DashboardSpec` (recoverable via Undo)."""
    remaining = [v for v in spec.visuals if v.visual_id != visual_id]
    reflowed = _reflow_grid_preserving_widths(remaining)
    new_pages = [
        p.model_copy(update={"visual_ids": [vid for vid in p.visual_ids if vid != visual_id]})
        for p in spec.pages
    ]
    set_dashboard_spec(
        spec.model_copy(update={"visuals": reflowed, "pages": new_pages}),
        record_history=True,
    )


def _clear_widget_keys_for_chip(chip: FilterChip) -> None:
    """Clear Streamlit widget state matching a removed filter chip before rerun."""
    if chip.kind == "search":
        st.session_state.pop("dash_global_search", None)
    elif chip.kind == "date_range":
        st.session_state.pop(f"slicer_date_{chip.key}", None)
    elif chip.kind == "category":
        st.session_state.pop(f"slicer_cat_{chip.key}", None)
        st.session_state.pop(f"slicer_sel_{chip.key}", None)
    elif chip.kind == "numeric_range":
        st.session_state.pop(f"slicer_num_{chip.key}", None)
    elif chip.kind == "cross_filter":
        bump_plot_generations([chip.key])


def _clear_all_slicer_widget_keys() -> None:
    """Remove all global slicer widget keys and reset chart selection generations."""
    for key in list(st.session_state.keys()):
        if key == "dash_global_search" or key.startswith(
            ("slicer_date_", "slicer_cat_", "slicer_sel_", "slicer_num_")
        ):
            st.session_state.pop(key, None)
    bump_plot_generations(None)


def _render_active_filter_chips(filter_state: FilterState) -> bool:
    """Render removable active-filter chips and 'Clear all filters' button."""
    chips = filter_state.to_active_chips()
    if not chips:
        return False

    cols = st.columns([*([1.6] * min(len(chips), 5)), 1.4])
    for idx, chip in enumerate(chips[:5]):
        if cols[idx].button(f"{chip.label} ✕", key=f"chip_rm_{chip.chip_id}"):
            _clear_widget_keys_for_chip(chip)
            set_filter_state(filter_state.remove_chip(chip))
            return True
    if cols[-1].button("Clear all filters", type="secondary", key="btn_clear_all_filters"):
        _clear_all_slicer_widget_keys()
        set_filter_state(filter_state.clear_all())
        return True
    return False


def _render_global_slicers(
    df: pd.DataFrame,
    global_filters: list[GlobalFilterSpec],
    filter_state: FilterState,
    *,
    vertical: bool = False,
) -> FilterState:
    """Render global slicers (date/category/numeric slicers and search)."""
    if st.session_state.pop("_pending_slicer_sync", False):
        sync_slicer_widgets_to_filter_state(filter_state)
    updated = filter_state.model_copy(deep=True)
    active_filters = [flt for flt in global_filters if flt.column in df.columns]
    # Also surface any active Copilot category/date filters not yet listed in global_filters
    known_cols = {flt.column for flt in active_filters}
    for cat_col in updated.categories:
        if cat_col in df.columns and cat_col not in known_cols:
            active_filters.append(GlobalFilterSpec(column=cat_col, filter_type="multiselect"))
            known_cols.add(cat_col)
    for dt_col in updated.date_ranges:
        if dt_col in df.columns and dt_col not in known_cols:
            active_filters.append(GlobalFilterSpec(column=dt_col, filter_type="date_range"))
            known_cols.add(dt_col)

    numeric_cols = [
        str(c)
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and df[c].nunique(dropna=True) > 1
    ][:2]

    def _render_slicer_controls(container: Any, target_cols: list[Any] | None) -> None:
        search_target = container if target_cols is None else st.columns([2, 2])[0]
        search_val = search_target.text_input(
            "Search across records",
            value=updated.search_query,
            placeholder="Type keyword...",
            key="dash_global_search",
        )
        updated.search_query = search_val

        w_idx = 0
        for flt in active_filters:
            target = container if target_cols is None else target_cols[w_idx % len(target_cols)]
            w_idx += 1
            label = flt.label or flt.column
            if flt.filter_type == "date_range":
                parsed = pd.to_datetime(df[flt.column], errors="coerce").dropna()
                if not parsed.empty:
                    min_d: date = parsed.min().date()
                    max_d: date = parsed.max().date()
                    curr = updated.date_ranges.get(flt.column)
                    default_rng = (
                        (date.fromisoformat(curr[0]), date.fromisoformat(curr[1]))
                        if curr
                        else (min_d, max_d)
                    )
                    slider_min = min(min_d, default_rng[0])
                    slider_max = max(max_d, default_rng[1])
                    if slider_min < slider_max:
                        picked = target.slider(
                            f"{label} (range)",
                            min_value=slider_min,
                            max_value=slider_max,
                            value=default_rng,
                            key=f"slicer_date_{flt.column}",
                        )
                        if picked != (min_d, max_d) and picked != (slider_min, slider_max):
                            updated.date_ranges[flt.column] = (
                                picked[0].isoformat(),
                                picked[1].isoformat(),
                            )
                        else:
                            updated.date_ranges.pop(flt.column, None)
            elif flt.filter_type == "select":
                options = sorted(df[flt.column].dropna().astype(str).unique().tolist())
                curr_sel = updated.categories.get(flt.column, [])
                select_opts = ["All", *options]
                curr_choice = curr_sel[0] if curr_sel and curr_sel[0] in options else "All"
                chosen_one = target.selectbox(
                    label,
                    options=select_opts,
                    index=select_opts.index(curr_choice),
                    key=f"slicer_sel_{flt.column}",
                )
                if chosen_one != "All":
                    updated.categories[flt.column] = [chosen_one]
                else:
                    updated.categories.pop(flt.column, None)
            else:
                options = sorted(df[flt.column].dropna().astype(str).unique().tolist())
                curr_sel = updated.categories.get(flt.column, [])
                chosen = target.multiselect(
                    label,
                    options=options,
                    default=[v for v in curr_sel if v in options],
                    key=f"slicer_cat_{flt.column}",
                )
                if chosen and len(chosen) < len(options):
                    updated.categories[flt.column] = chosen
                else:
                    updated.categories.pop(flt.column, None)

        for num_col in numeric_cols:
            target = container if target_cols is None else target_cols[w_idx % len(target_cols)]
            w_idx += 1
            nums = pd.to_numeric(df[num_col], errors="coerce").dropna()
            if not nums.empty:
                lo_bound = float(nums.min())
                hi_bound = float(nums.max())
                curr_num = updated.numeric_ranges.get(num_col, (lo_bound, hi_bound))
                slider_lo = min(lo_bound, float(curr_num[0]))
                slider_hi = max(hi_bound, float(curr_num[1]))
                if slider_lo < slider_hi:
                    clamped = (float(curr_num[0]), float(curr_num[1]))
                    picked_num = target.slider(
                        f"{num_col} range",
                        min_value=slider_lo,
                        max_value=slider_hi,
                        value=clamped,
                        key=f"slicer_num_{num_col}",
                    )
                    if picked_num != (lo_bound, hi_bound) and picked_num != (slider_lo, slider_hi):
                        updated.numeric_ranges[num_col] = (
                            float(picked_num[0]),
                            float(picked_num[1]),
                        )
                    else:
                        updated.numeric_ranges.pop(num_col, None)

    if vertical:
        with st.container(border=True):
            st.caption("Filters & Slicers")
            _render_slicer_controls(st, None)
    else:
        with st.expander("Global Slicers & Search", expanded=True):
            widget_count = len(active_filters) + len(numeric_cols)
            cols = st.columns(min(4, widget_count)) if widget_count > 0 else []
            _render_slicer_controls(st, cols or None)

    return updated


def _has_valid_bento_grid(visuals: list[VisualSpec]) -> bool:
    """Return True when visuals already occupy clean non-overlapping 12-column Bento rows."""
    if not visuals:
        return False
    row_spans: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for vis in visuals:
        start = int(vis.position.col)
        end = start + int(vis.position.width)
        if end > 12:
            return False
        for prev_start, prev_end in row_spans[int(vis.position.row)]:
            if not (end <= prev_start or start >= prev_end):
                return False
        row_spans[int(vis.position.row)].append((start, end))
    return len(row_spans) >= 2 or len(visuals) <= 4


def _enforce_a4_executive_layout(
    spec: DashboardSpec,
    df: pd.DataFrame,
    profile: DatasetProfile | None,
    query_data: dict[str, pd.DataFrame] | None = None,
) -> DashboardSpec:
    """Shape auto-built dashboards into a single A4 Bento page without raw detail tables."""
    kept_visuals: list[VisualSpec] = [
        vis
        for vis in spec.visuals
        if not (vis.chart_type == "table" and not vis.visual_id.startswith("custom_"))
    ]
    used_recommender_fill = False
    if profile is not None and len(kept_visuals) < 5:
        recs = [
            r.visual
            for r in recommend_charts(profile, query_id="main")
            if r.visual.chart_type != "table"
        ]
        seen_ids = {v.visual_id for v in kept_visuals}
        for rec_vis in recs:
            if rec_vis.visual_id not in seen_ids and len(kept_visuals) < 9:
                kept_visuals.append(rec_vis)
                seen_ids.add(rec_vis.visual_id)
                used_recommender_fill = True

    if used_recommender_fill or not _has_valid_bento_grid(kept_visuals):
        a4_visuals = assign_grid_positions(kept_visuals)
    else:
        a4_visuals = list(kept_visuals)

    compacted: list[VisualSpec] = []
    for vis in a4_visuals:
        target_h = 2 if vis.chart_type in {"card", "kpi_card"} else 3
        pos = vis.position.model_copy(update={"height": target_h})
        compacted.append(vis.model_copy(update={"position": pos}))

    a4_page = ReportPage(
        page_id="overview",
        title="Executive A4 Overview",
        visual_ids=[v.visual_id for v in compacted],
        description="Single A4 executive analytical overview.",
    )
    candidate = spec.model_copy(
        update={
            "density": "compact",
            "pages": [a4_page],
            "visuals": compacted,
        }
    )
    return validate_dashboard_spec(candidate, query_data or {"main": df})


def _generate_or_refresh_dashboard(df: pd.DataFrame, dataset_name: str) -> None:
    """Design and store a single-page A4 executive `DashboardSpec` without raw detail tables."""
    approved_kpis = st.session_state.get("approved_kpis", [])
    user_goal = st.session_state.get("user_goal", "Executive analytics overview")
    profile = st.session_state.get("profile")
    current = get_dashboard_spec()
    theme_id = current.theme_id if current else "powerbi_classic"
    template_id = current.template_id if current else "executive_summary"

    with st.spinner("Designing A4 Executive Dashboard..."):
        used_fallback = False
        if profile is not None:
            recs = recommend_charts(profile, query_id="main")
            if recs:
                spec = apply_template(
                    template_id,
                    profile,
                    recs,
                    current_spec=None,
                    query_id="main",
                    theme_id=theme_id,
                )
            else:
                spec, used_fallback = design_dashboard(
                    kpis=approved_kpis,
                    query_results={"main": df},
                    user_goal=user_goal,
                    dataset_name=dataset_name,
                    theme_id=theme_id,
                    template_id=template_id,
                    llm_client=get_active_llm_client(),
                )
        else:
            spec, used_fallback = design_dashboard(
                kpis=approved_kpis,
                query_results={"main": df},
                user_goal=user_goal,
                dataset_name=dataset_name,
                theme_id=theme_id,
                template_id=template_id,
                llm_client=get_active_llm_client(),
            )
        base_query_data = {
            "main": df,
            **st.session_state.get("dashboard_query_data", {}),
        }
        a4_spec = _enforce_a4_executive_layout(spec, df, profile, query_data=base_query_data)
        set_dashboard_spec(a4_spec, record_history=True)
        st.session_state["report_used_fallback"] = used_fallback


def _render_toolbar(spec: DashboardSpec, df: pd.DataFrame, dataset_name: str) -> DashboardSpec:
    """Render spec controls (Undo/Redo, Save/Load JSON, Regenerate, Copilot toggle)."""
    c_undo, c_redo, c_regen, c_cop = st.columns([1, 1, 1.8, 1.2])
    with c_undo:
        if st.button(
            "Undo",
            disabled=not can_undo_dashboard(),
            width="stretch",
            key="btn_dash_undo",
        ):
            undo_dashboard()
            st.rerun()
    with c_redo:
        if st.button(
            "Redo",
            disabled=not can_redo_dashboard(),
            width="stretch",
            key="btn_dash_redo",
        ):
            redo_dashboard()
            st.rerun()
    with c_regen:
        if st.button("Regenerate Layout", width="stretch", key="btn_regen_dashboard"):
            _generate_or_refresh_dashboard(df, dataset_name)
            st.rerun()
    with c_cop:
        is_open = bool(st.session_state.get("copilot_open", True))
        label = "Hide Copilot" if is_open else "🤖 Copilot"
        if st.button(label, width="stretch", key="btn_toggle_copilot"):
            st.session_state["copilot_open"] = not is_open
            st.rerun()

    with st.expander("Save / Load DashboardSpec JSON (`data/dashboards/`)"):
        s_col, l_col = st.columns(2)
        with s_col:
            save_name = st.text_input(
                "Dashboard filename",
                value=spec.report_id,
                key="dash_save_name",
            )
            if st.button("Save JSON", key="btn_save_dashboard_json"):
                try:
                    saved_path = save_dashboard_spec(spec, name=save_name)
                    st.success(f"Saved to `{saved_path}`")
                except DashboardValidationError as exc:
                    logger.warning(f"Dashboard save error: {exc}")
                    st.error(f"Save failed: {exc}")

        with l_col:
            saved_names = list_saved_dashboards()
            if saved_names:
                chosen_name = st.selectbox(
                    "Saved dashboards",
                    options=saved_names,
                    key="dash_load_select",
                )
                if st.button("Load JSON", key="btn_load_dashboard_json"):
                    try:
                        loaded = load_dashboard_spec(chosen_name)
                        query_data = {
                            "main": df,
                            **st.session_state.get("dashboard_query_data", {}),
                        }
                        validated = validate_dashboard_spec(loaded, query_data)
                        set_dashboard_spec(validated, record_history=True)
                        st.rerun()
                    except (DashboardValidationError, FileNotFoundError) as exc:
                        logger.warning(f"Dashboard load validation failed: {exc}")
                        st.error(f"Could not load dashboard: {exc}")
            else:
                st.caption("No saved dashboards in `data/dashboards/` yet.")

    return get_dashboard_spec() or spec


def _try_render_png_bytes(fig: go.Figure) -> bytes | None:
    """Render server-side PNG if `kaleido` is installed; otherwise return None."""
    try:
        return fig.to_image(format="png")
    except Exception:
        return None


def _render_visual_controls(
    spec: DashboardSpec,
    vis: VisualSpec,
    effective_vis: VisualSpec,
    scoped_df: pd.DataFrame,
    fig: go.Figure,
    analytics_table: str | None,
    is_expanded: bool,
) -> None:
    """Render per-visual drill buttons and toolbar (type, data, SQL, PNG/CSV, resize, remove)."""
    show_data_set: set[str] = st.session_state.get("dashboard_show_data", set())
    show_sql_set: set[str] = st.session_state.get("dashboard_show_sql", set())
    verifications: dict[str, tuple[str, VerificationResult]] = st.session_state.setdefault(
        "dashboard_verifications", {}
    )
    drill_levels: dict[str, int] = st.session_state.get("dashboard_drill_levels", {})

    # Drill-up / Drill-down buttons (Date grain or categorical drill_path)
    is_date_axis = bool(
        vis.date_grain
        or (
            vis.x_column
            and vis.x_column in scoped_df.columns
            and (
                pd.api.types.is_datetime64_any_dtype(scoped_df[vis.x_column])
                or "date" in vis.x_column.lower()
            )
        )
    )
    valid_cat_drill = [c for c in vis.interactions.drill_path if c in scoped_df.columns]

    ctrl_cols = st.columns([1.1, 1.1, 1.1, 1.2])
    if is_date_axis:
        curr_grain = vis.date_grain or "month"
        g_idx = DATE_DRILL_HIERARCHY.index(curr_grain) if curr_grain in DATE_DRILL_HIERARCHY else 2
        if ctrl_cols[0].button("⬆ Drill Up", disabled=g_idx <= 0, key=f"du_{vis.visual_id}"):
            next_vis = vis.model_copy(update={"date_grain": DATE_DRILL_HIERARCHY[g_idx - 1]})
            _update_single_visual_in_spec(spec, next_vis)
            st.rerun()
        if ctrl_cols[1].button(
            "⬇ Drill Down",
            disabled=g_idx >= len(DATE_DRILL_HIERARCHY) - 1,
            key=f"dd_{vis.visual_id}",
        ):
            next_vis = vis.model_copy(update={"date_grain": DATE_DRILL_HIERARCHY[g_idx + 1]})
            _update_single_visual_in_spec(spec, next_vis)
            st.rerun()
    elif len(valid_cat_drill) >= 2:
        curr_lvl = min(drill_levels.get(vis.visual_id, 0), len(valid_cat_drill) - 1)
        if ctrl_cols[0].button("⬆ Drill Up", disabled=curr_lvl <= 0, key=f"du_{vis.visual_id}"):
            drill_levels[vis.visual_id] = curr_lvl - 1
            st.session_state["dashboard_drill_levels"] = drill_levels
            st.rerun()
        if ctrl_cols[1].button(
            "⬇ Drill Down",
            disabled=curr_lvl >= len(valid_cat_drill) - 1,
            key=f"dd_{vis.visual_id}",
        ):
            drill_levels[vis.visual_id] = curr_lvl + 1
            st.session_state["dashboard_drill_levels"] = drill_levels
            st.rerun()

    if is_expanded:
        if ctrl_cols[2].button("Collapse", key=f"col_{vis.visual_id}"):
            st.session_state["dashboard_expanded_visual_id"] = None
            st.rerun()
    elif ctrl_cols[2].button("Expand", key=f"exp_{vis.visual_id}"):
        st.session_state["dashboard_expanded_visual_id"] = vis.visual_id
        st.rerun()

    with ctrl_cols[3].popover("⚙ Tools"):
        ctrl_last: dict[str, str] = st.session_state.setdefault("_vis_ctrl_last_vals", {})
        c_key = f"ctype_{vis.visual_id}"
        if (
            c_key in ctrl_last
            and ctrl_last[c_key] != vis.chart_type
            and st.session_state.get(c_key) == ctrl_last[c_key]
        ):
            st.session_state[c_key] = vis.chart_type
        ctrl_last[c_key] = vis.chart_type

        curr_size = _WIDTH_TO_SIZE_LABEL.get(vis.position.width, "M")
        s_key = f"sz_{vis.visual_id}"
        if (
            s_key in ctrl_last
            and ctrl_last[s_key] != curr_size
            and st.session_state.get(s_key) == ctrl_last[s_key]
        ):
            st.session_state[s_key] = curr_size
        ctrl_last[s_key] = curr_size

        compat = compatible_chart_types(effective_vis, scoped_df)
        if vis.chart_type not in compat:
            compat = [vis.chart_type, *compat]
        curr_type_idx = compat.index(vis.chart_type)
        new_type = st.selectbox(
            "Chart type",
            options=compat,
            index=curr_type_idx,
            key=c_key,
        )
        if new_type != vis.chart_type:
            _update_single_visual_in_spec(spec, vis.model_copy(update={"chart_type": new_type}))
            st.rerun()

        new_size = st.radio(
            "Width",
            options=["S", "M", "L", "Full"],
            index=["S", "M", "L", "Full"].index(curr_size),
            horizontal=True,
            key=s_key,
        )
        if new_size != curr_size:
            new_w, new_sz, new_lw = _SIZE_TO_WIDTH[new_size]
            updated_pos = vis.position.model_copy(update={"width": new_w})
            _update_single_visual_in_spec(
                spec,
                vis.model_copy(
                    update={"position": updated_pos, "size": new_sz, "layout_width": new_lw}
                ),
                reflow=True,
            )
            st.rerun()

        r1, r2 = st.columns(2)
        if r1.button("⬅ Move Up", key=f"mv_up_{vis.visual_id}"):
            _move_visual(spec, vis.visual_id, -1)
            st.rerun()
        if r2.button("➡ Move Down", key=f"mv_dn_{vis.visual_id}"):
            _move_visual(spec, vis.visual_id, 1)
            st.rerun()

        t1, t2 = st.columns(2)
        if t1.button("Show Data", key=f"sdata_{vis.visual_id}"):
            if vis.visual_id in show_data_set:
                show_data_set.remove(vis.visual_id)
            else:
                show_data_set.add(vis.visual_id)
            st.session_state["dashboard_show_data"] = show_data_set
            st.rerun()
        if t2.button("View SQL", key=f"ssql_{vis.visual_id}"):
            if vis.visual_id in show_sql_set:
                show_sql_set.remove(vis.visual_id)
            else:
                show_sql_set.add(vis.visual_id)
            st.session_state["dashboard_show_sql"] = show_sql_set
            st.rerun()

        vis_df = prepare_visual_data(effective_vis, scoped_df)
        st.download_button(
            "Download CSV",
            data=vis_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{vis.visual_id}.csv",
            mime="text/csv",
            key=f"dl_csv_{vis.visual_id}",
        )
        png_bytes = _try_render_png_bytes(fig)
        if png_bytes is not None:
            st.download_button(
                "Download PNG",
                data=png_bytes,
                file_name=f"{vis.visual_id}.png",
                mime="image/png",
                key=f"dl_png_{vis.visual_id}",
            )
        else:
            st.caption(
                "PNG export: use the camera icon on the chart toolbar (or install `kaleido`)."
            )

        if st.button("Remove Visual", type="secondary", key=f"rm_{vis.visual_id}"):
            _remove_visual(spec, vis.visual_id)
            st.rerun()

    if vis.visual_id in show_data_set:
        full_vis_df = prepare_visual_data(effective_vis, scoped_df)
        preview_limit = get_settings().ui_preview_rows
        total_rows = len(full_vis_df)
        shown_rows = min(preview_limit, total_rows)
        st.caption(f"Showing first {shown_rows} of {total_rows} rows")
        st.dataframe(full_vis_df.head(preview_limit), width="stretch")
        st.download_button(
            "Download full CSV",
            data=full_vis_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{vis.visual_id}_full.csv",
            mime="text/csv",
            key=f"dl_sdata_csv_{vis.visual_id}",
        )

    if (
        vis.visual_id in show_data_set
        or vis.visual_id in show_sql_set
        or vis.visual_id in verifications
    ):
        with st.expander(
            "Under the hood (SQL & Pandas Verification)",
            expanded=vis.visual_id in show_sql_set or vis.visual_id in verifications,
        ):
            table_ref = analytics_table or "analytics_dataset"
            current_state = get_filter_state()
            sql_text = build_visual_sql(
                effective_vis,
                table_ref,
                [str(c) for c in scoped_df.columns],
                current_state,
            )
            st.code(sql_text, language="sql")

            if st.button("✓ Verify vs Pandas", key=f"verify_{vis.visual_id}"):
                base_source_df = get_working_dataframe()
                verify_df = (
                    base_source_df
                    if isinstance(base_source_df, pd.DataFrame)
                    and vis.query_id in {"main", "default"}
                    else scoped_df
                )
                v_res = verify_chart_visual(
                    effective_vis,
                    verify_df,
                    current_state,
                    table_name=table_ref,
                )
                verifications[vis.visual_id] = (current_state.canonical_hash(), v_res)
                st.session_state["dashboard_verifications"] = verifications
                st.rerun()

            cached_v = verifications.get(vis.visual_id)
            if cached_v is not None and cached_v[0] == current_state.canonical_hash():
                v_res = cached_v[1]
                if v_res.matches:
                    st.success(f"Verified against Pandas — {v_res.reason}")
                else:
                    st.error(f"Verification mismatch — {v_res.reason}")
                if v_res.sql_used:
                    st.caption("Verification SQL:")
                    st.code(v_res.sql_used, language="sql")


def render_dashboard_page() -> None:
    """Render the interactive Power BI-style Dashboard strictly from `DashboardSpec`."""
    df = get_working_dataframe()
    profile = st.session_state.get("profile")

    if df is None or profile is None:
        st.title("Interactive Analytics Dashboard")
        st.warning("No dataset loaded yet. Go to **Home / Upload** first.")
        return

    if get_dashboard_spec() is None:
        _generate_or_refresh_dashboard(df, profile.dataset_name)

    spec = get_dashboard_spec()
    if spec is None:
        st.error("Unable to initialize DashboardSpec.")
        return

    base_query_data = {
        "main": df,
        **st.session_state.get("dashboard_query_data", {}),
    }
    spec = _render_appearance_sidebar(spec, profile, base_query_data)
    _apply_theme_css(spec)
    spec = _render_toolbar(spec, df, profile.dataset_name)
    if st.session_state.get("report_used_fallback"):
        st.info("Using deterministic fallback DashboardSpec to guarantee field and chart validity.")

    if st.session_state.get("copilot_open", True):
        dash_col, copilot_col = st.columns([3.4, 1.15], gap="small")
        with dash_col:
            _render_dashboard_canvas(spec, df)
        with copilot_col:
            render_copilot_panel(spec, df, profile, base_query_data)
    else:
        _render_dashboard_canvas(spec, df)


def _render_single_visual_tile(
    spec: DashboardSpec,
    vis: VisualSpec,
    *,
    df: pd.DataFrame,
    query_data_map: dict[str, pd.DataFrame],
    current_filter_state: FilterState,
    drill_levels: dict[str, int],
    primary_date_col: str | None,
    spec_digest: str,
    filters_digest: str,
    duckdb_path_str: str | None,
    audit_db_path_str: str | None,
    analytics_table: str | None,
    cols_tuple: tuple[str, ...],
    state_json: str,
    expanded_id: str | None,
    height_override: int | None = None,
) -> None:
    """Render one KPI metric or bordered Plotly visual card from `DashboardSpec`."""
    base_df = query_data_map.get(vis.query_id)
    if base_df is None or vis.query_id in {"main", "default"}:
        scoped_df = _cached_filtered_dataframe(
            spec_digest,
            filters_digest,
            vis.visual_id,
            duckdb_path_str,
            audit_db_path_str,
            analytics_table,
            cols_tuple,
            state_json,
            df,
        )
    else:
        scoped_df = apply_filter_state(
            base_df,
            current_filter_state,
            exclude_source_visual_id=vis.visual_id,
        )

    if vis.chart_type in {"card", "kpi_card"}:
        val, _, delta_pct = compute_kpi_period_delta(scoped_df, vis, date_col=primary_date_col)
        formatted = format_kpi_value(val)
        delta_str = format_kpi_delta(delta_pct)
        st.metric(vis.title, formatted, delta=delta_str)
        return

    with st.container(border=True):
        effective_vis = apply_drill_to_visual(vis, scoped_df.columns, drill_levels)
        active_highlight = (
            current_filter_state.cross_filters[vis.visual_id][1]
            if vis.visual_id in current_filter_state.cross_filters
            else None
        )
        fig = render_visual(
            effective_vis,
            scoped_df,
            theme_id=spec.theme_id,
            font_family=spec.font_family,
            custom_palette=spec.custom_palette,
            density=spec.density,
            highlight_values=active_highlight,
            height_override=height_override,
        )
        plotly_cfg = {
            "displayModeBar": True,
            "scrollZoom": True,
            "toImageButtonOptions": {"format": "png", "filename": vis.visual_id},
        }

        if vis.chart_type in {"table", "matrix", "multi_row_card", "gauge"}:
            st.plotly_chart(fig, width="stretch", config=plotly_cfg)
        else:
            last_plot_sel: dict[str, list[str]] = st.session_state.setdefault(
                "dashboard_last_plot_sel", {}
            )
            plot_gens: dict[str, int] = st.session_state.get("dashboard_plot_gen", {})
            gen = plot_gens.get(vis.visual_id, 0)
            sel_event = st.plotly_chart(
                fig,
                width="stretch",
                key=f"plot_{vis.visual_id}_{gen}",
                on_select="rerun",
                selection_mode=("points", "box", "lasso"),
                config=plotly_cfg,
            )
            selected_vals = extract_selection_values(sel_event, effective_vis)
            target_col = effective_vis.x_column or effective_vis.color_column
            if target_col and selected_vals:
                prev_entry = current_filter_state.cross_filters.get(vis.visual_id)
                new_entry = (target_col, selected_vals)
                last_plot_sel[vis.visual_id] = selected_vals
                if prev_entry != new_entry:
                    next_state = current_filter_state.model_copy(deep=True)
                    next_state.cross_filters[vis.visual_id] = new_entry
                    set_filter_state(next_state, sync_widgets=False)
                    st.rerun()
            elif last_plot_sel.get(vis.visual_id) and not selected_vals:
                last_plot_sel.pop(vis.visual_id, None)
                if vis.visual_id in current_filter_state.cross_filters:
                    next_state = current_filter_state.model_copy(deep=True)
                    next_state.cross_filters.pop(vis.visual_id, None)
                    set_filter_state(next_state, sync_widgets=False)
                    st.rerun()

        _render_visual_controls(
            spec,
            vis,
            effective_vis,
            scoped_df,
            fig,
            analytics_table,
            is_expanded=(expanded_id == vis.visual_id),
        )


def _render_dashboard_canvas(spec: DashboardSpec, df: pd.DataFrame) -> None:
    """Render a 16:9 (1600x900) Bento dashboard strictly from `DashboardSpec`."""
    visible_visuals = list(spec.visuals)
    if len(spec.pages) > 1:
        page_titles = [p.title for p in spec.pages]
        selected_page_title = st.radio(
            "Dashboard Pages",
            options=page_titles,
            horizontal=True,
            key="dash_active_page",
        )
        active_page = next(p for p in spec.pages if p.title == selected_page_title)
        allowed_vids = set(active_page.visual_ids)
        visible_visuals = [v for v in spec.visuals if v.visual_id in allowed_vids]
    elif len(spec.pages) == 1 and spec.pages[0].visual_ids:
        allowed_vids = set(spec.pages[0].visual_ids)
        visible_visuals = [v for v in spec.visuals if v.visual_id in allowed_vids]

    expanded_id = st.session_state.get("dashboard_expanded_visual_id")
    current_filter_state = get_filter_state()

    if expanded_id:
        expanded_vis = next((v for v in visible_visuals if v.visual_id == expanded_id), None)
        if expanded_vis is not None:
            visible_visuals = [
                expanded_vis.model_copy(
                    update={"position": VisualPosition(row=0, col=0, width=12, height=7)}
                )
            ]
        updated_filter_state = _render_global_slicers(
            df, spec.global_filters, current_filter_state, vertical=False
        )
        if updated_filter_state != current_filter_state:
            set_filter_state(updated_filter_state, sync_widgets=False)
            current_filter_state = updated_filter_state
        left_col = None
        main_col = st.container()
    else:
        st.markdown('<div class="bento-16x9-anchor"></div>', unsafe_allow_html=True)
        left_col, main_col = st.columns([2.6, 9.4], gap="small")
        with left_col:
            sub_text = html_escape(spec.subtitle) if spec.subtitle else ""
            st.markdown(
                f'<div class="bento-hero">'
                f'<div class="bento-hero-title">{html_escape(spec.title)}</div>'
                f'<div class="bento-hero-sub">{sub_text}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            updated_filter_state = _render_global_slicers(
                df, spec.global_filters, current_filter_state, vertical=True
            )
            if updated_filter_state != current_filter_state:
                set_filter_state(updated_filter_state, sync_widgets=False)
                current_filter_state = updated_filter_state

    with main_col:
        if _render_active_filter_chips(current_filter_state):
            st.rerun()

    etl_result = st.session_state.get("etl_result")
    duckdb_path_str = str(etl_result.duckdb_path) if etl_result is not None else None
    audit_db_path_str = (
        str(etl_result.duckdb_path.parent / "audit.db") if etl_result is not None else None
    )
    analytics_table = etl_result.duckdb_tables.get("analytics") if etl_result is not None else None

    spec_digest = _spec_hash(spec)
    filters_digest = current_filter_state.canonical_hash()
    state_json = current_filter_state.model_dump_json()
    cols_tuple = tuple(str(c) for c in df.columns)

    with st.spinner("Updating filtered visuals..."):
        filtered_main_df = _cached_filtered_dataframe(
            spec_digest,
            filters_digest,
            None,
            duckdb_path_str,
            audit_db_path_str,
            analytics_table,
            cols_tuple,
            state_json,
            df,
        )

    query_data_map: dict[str, pd.DataFrame] = {
        "main": filtered_main_df,
        **st.session_state.get("dashboard_query_data", {}),
    }

    primary_date_col = next(
        (
            str(c)
            for c in df.columns
            if pd.api.types.is_datetime64_any_dtype(df[c]) or "date" in str(c).lower()
        ),
        None,
    )

    drill_levels: dict[str, int] = st.session_state.get("dashboard_drill_levels", {})
    profile_obj = st.session_state.get("profile")
    st.session_state["latest_report_snapshot"] = build_report_snapshot(
        spec,
        filter_state=current_filter_state,
        drill_levels=drill_levels,
        dataset_name=profile_obj.dataset_name if profile_obj is not None else spec.dataset_name,
        source_row_count=len(df),
        filtered_row_count=len(filtered_main_df),
    )

    tile_kwargs: dict[str, Any] = {
        "df": df,
        "query_data_map": query_data_map,
        "current_filter_state": current_filter_state,
        "drill_levels": drill_levels,
        "primary_date_col": primary_date_col,
        "spec_digest": spec_digest,
        "filters_digest": filters_digest,
        "duckdb_path_str": duckdb_path_str,
        "audit_db_path_str": audit_db_path_str,
        "analytics_table": analytics_table,
        "cols_tuple": cols_tuple,
        "state_json": state_json,
        "expanded_id": expanded_id,
    }

    if expanded_id:
        left_visuals: list[VisualSpec] = []
        main_visuals = visible_visuals
    else:
        left_visuals, main_visuals = partition_bento_visuals(visible_visuals)

    if left_col is not None and left_visuals:
        with left_col:
            for l_vis in left_visuals:
                _render_single_visual_tile(spec, l_vis, height_override=200, **tile_kwargs)

    rows_map: dict[int, list[VisualSpec]] = defaultdict(list)
    for vis in main_visuals:
        rows_map[vis.position.row].append(vis)

    sorted_rows = sorted(rows_map.keys())
    with main_col:
        for r_order, row_idx in enumerate(sorted_rows):
            row_visuals = sorted(rows_map[row_idx], key=lambda v: v.position.col)
            weights = [max(1, v.position.width) for v in row_visuals]
            row_cols = st.columns(weights, gap="small")
            is_kpi_row = all(v.chart_type in {"card", "kpi_card"} for v in row_visuals)
            row_h = None if (expanded_id or is_kpi_row) else (315 if r_order <= 1 else 285)

            for col_widget, vis in zip(row_cols, row_visuals, strict=True):
                with col_widget:
                    _render_single_visual_tile(spec, vis, height_override=row_h, **tile_kwargs)
