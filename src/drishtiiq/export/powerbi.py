"""Modular Power BI package exporter (Parquet/CSV, data dictionary, DAX measures, spec).

Produces a `powerbi_package/` folder ready for Power BI Desktop import and manual
report assembly. Does NOT generate binary `.pbix` files. Designed with modular
builders and a shared protocol so future PBIP/PBIR or Power BI REST API exporters
can be added without changing upstream callers.
"""

from __future__ import annotations

import json
import re
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from drishtiiq.ai.models import KPI, DatasetUnderstanding, SuggestedKPI
from drishtiiq.data.models import DatasetProfile
from drishtiiq.logging_setup import get_logger
from drishtiiq.report.models import ReportSpec

logger = get_logger(__name__)


class PowerBIPackageResult(BaseModel):
    """Paths to all artifacts written inside a `powerbi_package/` directory."""

    model_config = ConfigDict(extra="forbid")

    package_dir: Path
    table_files: dict[str, dict[str, Path]] = Field(default_factory=dict)
    data_dictionary_json_path: Path
    data_dictionary_csv_path: Path
    measures_path: Path
    report_spec_path: Path
    readme_path: Path


class PowerBIExporterProtocol(Protocol):
    """Extension interface for future PBIP/PBIR or Power BI REST API exporters."""

    def export(
        self,
        output_dir: Path,
        tables: Mapping[str, pd.DataFrame],
        spec: ReportSpec,
        *,
        kpis: Sequence[KPI | SuggestedKPI] | None = None,
        profile: DatasetProfile | None = None,
        understanding: DatasetUnderstanding | None = None,
    ) -> PowerBIPackageResult:
        """Export Power BI artifacts into `output_dir`."""


def _sanitize_name(name: str, fallback: str = "table") -> str:
    """Normalize a table or filename identifier safely."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_-")
    return cleaned or fallback


def _dax_safe_measure_name(name: str) -> str:
    """Format a KPI name into a clean Power BI measure display name."""
    cleaned = re.sub(r"[\[\]\n\r]+", " ", name.strip())
    return cleaned or "KPI Measure"


def _suggest_dax_expression(
    kpi: KPI | SuggestedKPI,
    table_name: str,
    available_columns: Sequence[str],
) -> str:
    """Heuristically generate a starter DAX formula from a KPI definition."""
    req_cols = list(getattr(kpi, "required_columns", []) or [])
    target_col = getattr(kpi, "target_column", None)
    if target_col and target_col not in req_cols:
        req_cols.insert(0, target_col)

    col = req_cols[0] if req_cols else (available_columns[0] if available_columns else "value")
    formula_lower = kpi.formula.lower()
    agg_hint = str(getattr(kpi, "aggregation", "") or "").lower()

    if agg_hint == "ratio" or (
        len(req_cols) >= 2 and any(kw in formula_lower for kw in ("ratio", "per", "/", "rate", "%"))
    ):
        num_col, den_col = req_cols[0], req_cols[1]
        return f"DIVIDE(SUM('{table_name}'[{num_col}]), SUM('{table_name}'[{den_col}]), 0)"
    if agg_hint == "count_distinct" or "distinct" in formula_lower or "unique" in formula_lower:
        return f"DISTINCTCOUNT('{table_name}'[{col}])"
    if agg_hint == "count" or ("count" in formula_lower and "sum" not in formula_lower):
        return f"COUNT('{table_name}'[{col}])"
    if agg_hint == "avg" or any(kw in formula_lower for kw in ("avg", "average", "mean")):
        return f"AVERAGE('{table_name}'[{col}])"
    if agg_hint == "min" or "minimum" in formula_lower:
        return f"MIN('{table_name}'[{col}])"
    if agg_hint == "max" or "maximum" in formula_lower:
        return f"MAX('{table_name}'[{col}])"
    return f"SUM('{table_name}'[{col}])"


def build_data_dictionary(
    tables: Mapping[str, pd.DataFrame],
    *,
    profile: DatasetProfile | None = None,
    understanding: DatasetUnderstanding | None = None,
) -> list[dict[str, Any]]:
    """Build column-level data dictionary rows enriched with profile & AI descriptions."""
    prof_cols = {c.name: c for c in profile.columns} if profile is not None else {}
    desc_map = (
        {d.column_name: d.description for d in understanding.column_descriptions}
        if understanding is not None
        else {}
    )

    rows: list[dict[str, Any]] = []
    for table_name, df in tables.items():
        for col in df.columns:
            col_str = str(col)
            p_col = prof_cols.get(col_str)
            description = desc_map.get(col_str) or (p_col.description if p_col else None) or ""
            rows.append(
                {
                    "table": table_name,
                    "column": col_str,
                    "dtype": str(df[col].dtype),
                    "semantic_type": p_col.semantic_type if p_col else "",
                    "nullable": bool(df[col].isna().any()),
                    "null_pct": p_col.null_pct
                    if p_col
                    else round(float(df[col].isna().mean()) * 100.0, 2)
                    if len(df) > 0
                    else 0.0,
                    "unique_count": p_col.unique_count
                    if p_col
                    else int(df[col].nunique(dropna=True)),
                    "description": description,
                }
            )
    return rows


def build_dax_measures_markdown(
    kpis: Sequence[KPI | SuggestedKPI],
    *,
    primary_table: str,
    available_columns: Sequence[str],
) -> str:
    """Generate `measures.md` containing starter DAX measures for each approved KPI."""
    lines = [
        "# Power BI DAX Measures",
        "",
        f"Target table: `{primary_table}`",
        "",
        "> Review column names and filter contexts in Power BI Desktop before publishing.",
        "",
    ]

    if not kpis:
        lines.extend(
            [
                "_No approved KPIs were provided. Starter record count measure:_",
                "",
                "```dax",
                f"Total Records = COUNTROWS('{primary_table}')",
                "```",
                "",
            ]
        )
        return "\n".join(lines)

    for kpi in kpis:
        measure_name = _dax_safe_measure_name(kpi.name)
        dax_expr = _suggest_dax_expression(kpi, primary_table, available_columns)
        grain = getattr(kpi, "grain", "overall")
        req_cols = getattr(kpi, "required_columns", [])
        lines.extend(
            [
                f"## {measure_name}",
                f"- **Business Formula**: {kpi.formula}",
                f"- **Grain**: {grain}",
                f"- **Required Columns**: {', '.join(req_cols) if req_cols else 'N/A'}",
                "",
                "```dax",
                f"{measure_name} = {dax_expr}",
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def build_powerbi_readme(
    spec: ReportSpec,
    table_names: Sequence[str],
    *,
    folder_name: str = "powerbi_package",
) -> str:
    """Generate step-by-step instructions to import the package into Power BI Desktop."""
    lines = [
        f"# Power BI Import Guide — {spec.title}",
        "",
        "This package provides clean analytical datasets, metadata, DAX starter measures, and a",
        "declarative report specification (`report_spec.json`). **Note:** DrishtiIQ does not",
        "generate binary `.pbix` files; assemble the report in Power BI Desktop using the steps "
        "below.",
        "",
        "## Package Contents",
        "- `tables/*.parquet` and `tables/*.csv`: Clean tables ready for import",
        "- `data_dictionary.json` & `data_dictionary.csv`: Column types, null rates, and "
        "descriptions",
        "- `measures.md`: Starter DAX measures for each approved KPI",
        "- `report_spec.json`: Validated DrishtiIQ layout, filters, and visual definitions",
        "",
        "## Step 1: Import Clean Tables into Power BI Desktop",
        "1. Open **Power BI Desktop**.",
        "2. Click **Get Data** -> **More...** -> **Parquet** (or **Text/CSV** if preferred).",
        f"3. Load each file from `{folder_name}/tables/`:",
    ]
    for tbl in table_names:
        lines.append(f"   - `tables/{tbl}.parquet` (or `tables/{tbl}.csv`)")

    lines.extend(
        [
            "4. Open **Model view** and verify relationships and column data types against "
            "`data_dictionary.csv`.",
            "",
            "## Step 2: Create DAX Measures",
            "1. Select your primary table in the **Data** pane and click **New measure**.",
            "2. Copy each DAX formula from `measures.md` and adjust aggregation or "
            "time-intelligence filters as needed.",
            "",
            "## Step 3: Recreate Report Pages & Visuals",
        ]
    )

    visual_by_id = {v.visual_id: v for v in spec.visuals}
    pages = spec.pages or []
    if pages:
        for idx, page in enumerate(pages, start=1):
            lines.append(f"### Page {idx}: {page.title}")
            for vid in page.visual_ids:
                vis = visual_by_id.get(vid)
                if vis is None:
                    continue
                lines.append(
                    f"- **{vis.title}** (`{vis.chart_type}`): "
                    f"x=`{vis.x_column}`, y=`{vis.y_columns}`, group_by=`{vis.color_column}`"
                )
            lines.append("")
    else:
        lines.append("### Page 1: Overview")
        for vis in spec.visuals:
            lines.append(
                f"- **{vis.title}** (`{vis.chart_type}`): "
                f"x=`{vis.x_column}`, y=`{vis.y_columns}`, group_by=`{vis.color_column}`"
            )
        lines.append("")

    if spec.filters:
        lines.extend(
            [
                "## Step 4: Add Slicers (Global Filters)",
                "Add **Slicer** visuals on the report canvas for:",
            ]
        )
        for flt in spec.filters:
            lines.append(f"- `{flt}`")
        lines.append("")

    return "\n".join(lines)


class FolderPowerBIExporter:
    """Writes a structured `powerbi_package/` directory ready for Power BI Desktop."""

    def __init__(self, folder_name: str = "powerbi_package") -> None:
        self.folder_name = _sanitize_name(folder_name, fallback="powerbi_package")

    def export(
        self,
        output_dir: Path,
        tables: Mapping[str, pd.DataFrame],
        spec: ReportSpec,
        *,
        kpis: Sequence[KPI | SuggestedKPI] | None = None,
        profile: DatasetProfile | None = None,
        understanding: DatasetUnderstanding | None = None,
    ) -> PowerBIPackageResult:
        """Write clean tables, data dictionary, DAX measures, spec, and README."""
        if not tables:
            raise ValueError("At least one table DataFrame is required for Power BI export.")

        resolved_out = Path(output_dir).resolve()
        pkg_dir = (resolved_out / self.folder_name).resolve()
        if not pkg_dir.is_relative_to(resolved_out) or pkg_dir == resolved_out:
            raise ValueError(f"Invalid Power BI package directory outside output root: {pkg_dir}")
        tables_dir = pkg_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)

        sanitized_tables: dict[str, pd.DataFrame] = {}
        table_files: dict[str, dict[str, Path]] = {}
        for raw_name, df in tables.items():
            safe_name = _sanitize_name(raw_name)
            sanitized_tables[safe_name] = df
            parquet_path = tables_dir / f"{safe_name}.parquet"
            csv_path = tables_dir / f"{safe_name}.csv"
            df.to_parquet(parquet_path, index=False, engine="pyarrow")
            df.to_csv(csv_path, index=False, encoding="utf-8")
            table_files[safe_name] = {"parquet": parquet_path, "csv": csv_path}

        dict_rows = build_data_dictionary(
            sanitized_tables,
            profile=profile,
            understanding=understanding,
        )
        dict_json_path = pkg_dir / "data_dictionary.json"
        dict_csv_path = pkg_dir / "data_dictionary.csv"
        dict_json_path.write_text(json.dumps(dict_rows, indent=2), encoding="utf-8")
        pd.DataFrame(dict_rows).to_csv(dict_csv_path, index=False, encoding="utf-8")

        primary_table = next(iter(sanitized_tables.keys()))
        primary_cols = [str(c) for c in sanitized_tables[primary_table].columns]
        measures_md = build_dax_measures_markdown(
            kpis or (),
            primary_table=primary_table,
            available_columns=primary_cols,
        )
        measures_path = pkg_dir / "measures.md"
        measures_path.write_text(measures_md, encoding="utf-8")

        spec_path = pkg_dir / "report_spec.json"
        spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

        readme_text = build_powerbi_readme(
            spec,
            list(sanitized_tables.keys()),
            folder_name=self.folder_name,
        )
        readme_path = pkg_dir / "README.md"
        readme_path.write_text(readme_text, encoding="utf-8")

        logger.info(f"Generated Power BI package at '{pkg_dir}' ({len(sanitized_tables)} table(s))")
        return PowerBIPackageResult(
            package_dir=pkg_dir,
            table_files=table_files,
            data_dictionary_json_path=dict_json_path,
            data_dictionary_csv_path=dict_csv_path,
            measures_path=measures_path,
            report_spec_path=spec_path,
            readme_path=readme_path,
        )


def export_powerbi_package_dir(
    output_dir: str | Path,
    tables: Mapping[str, pd.DataFrame],
    spec: ReportSpec,
    *,
    kpis: Sequence[KPI | SuggestedKPI] | None = None,
    profile: DatasetProfile | None = None,
    understanding: DatasetUnderstanding | None = None,
    folder_name: str = "powerbi_package",
) -> PowerBIPackageResult:
    """Create a `powerbi_package/` folder inside `output_dir`."""
    exporter = FolderPowerBIExporter(folder_name=folder_name)
    return exporter.export(
        Path(output_dir),
        tables,
        spec,
        kpis=kpis,
        profile=profile,
        understanding=understanding,
    )


def export_powerbi_package_zip(
    tables: Mapping[str, pd.DataFrame],
    spec: ReportSpec,
    *,
    kpis: Sequence[KPI | SuggestedKPI] | None = None,
    profile: DatasetProfile | None = None,
    understanding: DatasetUnderstanding | None = None,
    folder_name: str = "powerbi_package",
) -> bytes:
    """Generate a `powerbi_package/` folder and return it archived as ZIP bytes."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        result = export_powerbi_package_dir(
            tmp_dir,
            tables,
            spec,
            kpis=kpis,
            profile=profile,
            understanding=understanding,
            folder_name=folder_name,
        )
        tmp_root = Path(tmp_dir).resolve()
        import io

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(result.package_dir.rglob("*")):
                if file_path.is_file():
                    arcname = file_path.relative_to(tmp_root).as_posix()
                    zf.write(file_path, arcname=arcname)
        return buf.getvalue()
