"""Safe, declarative processing for user-owned chemical datasets."""

import io
import json
import math
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ouroboros_agent.core.attachment_storage import AttachmentRecord, attachment_storage
from ouroboros_agent.core.result_storage import result_storage
from ouroboros_agent.core.tooling import ExecutionContext, ToolResult


MAX_ROWS = 200_000
MAX_COLUMNS = 100
MAX_SYNC_MOLECULES = 5_000
MAX_PLOT_POINTS = 5_000


def _require_context(context: ExecutionContext) -> str:
    if not context.user_id:
        raise PermissionError("This tool requires an authenticated user")
    return context.user_id


def _json_value(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _load_sdf(path: Path) -> pd.DataFrame:
    from rdkit import Chem

    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    rows: List[Dict[str, Any]] = []
    property_names = set()
    for index, molecule in enumerate(supplier):
        if index >= MAX_ROWS:
            raise ValueError(f"Dataset exceeds the {MAX_ROWS:,} row limit")
        if molecule is None:
            rows.append({"SMILES": None, "_sdf_error": "invalid molecule"})
            continue
        row = {
            "SMILES": Chem.MolToSmiles(molecule, isomericSmiles=True),
            "_Name": molecule.GetProp("_Name") if molecule.HasProp("_Name") else "",
        }
        for name in molecule.GetPropNames():
            property_names.add(name)
            row[name] = molecule.GetProp(name)
        rows.append(row)
    if not rows:
        raise ValueError("SDF contains no records")
    return pd.DataFrame(rows)


def load_attachment_dataframe(
    attachment_id: str,
    context: ExecutionContext,
) -> Tuple[pd.DataFrame, AttachmentRecord]:
    user_id = _require_context(context)
    record = attachment_storage.get_owned(attachment_id, user_id, context.is_admin)
    path = attachment_storage.get_path(attachment_id, user_id, context.is_admin)
    suffix = path.suffix.lower()

    if suffix == ".sdf":
        dataframe = _load_sdf(path)
    elif suffix == ".json":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON attachment: {exc}") from exc
        if isinstance(raw, list):
            dataframe = pd.DataFrame(raw)
        elif isinstance(raw, dict):
            candidate = raw.get("records") or raw.get("data")
            dataframe = pd.DataFrame(candidate if isinstance(candidate, list) else [raw])
        else:
            raise ValueError("JSON attachment must contain an object or array")
    elif suffix == ".jsonl":
        dataframe = pd.read_json(path, lines=True)
    elif suffix == ".smi":
        rows = []
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for index, line in enumerate(handle):
                if index >= MAX_ROWS:
                    raise ValueError(f"Dataset exceeds the {MAX_ROWS:,} row limit")
                clean = line.strip()
                if not clean or clean.startswith("#"):
                    continue
                parts = clean.split()
                rows.append(
                    {
                        "SMILES": parts[0],
                        "Name": " ".join(parts[1:]) if len(parts) > 1 else "",
                    }
                )
        dataframe = pd.DataFrame(rows)
    else:
        separator = "\t" if suffix == ".tsv" else None if suffix == ".txt" else ","
        dataframe = pd.read_csv(
            path,
            sep=separator,
            engine="python" if separator is None else "c",
            nrows=MAX_ROWS + 1,
        )

    if len(dataframe) > MAX_ROWS:
        raise ValueError(f"Dataset exceeds the {MAX_ROWS:,} row limit")
    if len(dataframe.columns) > MAX_COLUMNS:
        raise ValueError(f"Dataset exceeds the {MAX_COLUMNS} column limit")
    dataframe.columns = [str(column).strip() for column in dataframe.columns]
    if dataframe.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names")
    return dataframe, record


def _smiles_candidates(dataframe: pd.DataFrame) -> List[str]:
    preferred = ["SMILES", "smiles", "Smiles", "canonical_smiles", "Canonical_SMILES"]
    matches = [column for column in preferred if column in dataframe.columns]
    if matches:
        return matches
    candidates = []
    for column in dataframe.columns:
        sample = dataframe[column].dropna().astype(str).head(20)
        if sample.empty:
            continue
        if sample.str.contains(r"[=#@\[\]\(\)]|[A-Za-z][0-9]", regex=True).mean() >= 0.5:
            candidates.append(column)
    return candidates[:5]


def inspect_dataset(attachment_id: str, context: ExecutionContext) -> ToolResult:
    dataframe, record = load_attachment_dataframe(attachment_id, context)
    columns = []
    for name in dataframe.columns:
        series = dataframe[name]
        columns.append(
            {
                "name": name,
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
            }
        )
    sample = [
        {column: _json_value(value) for column, value in row.items()}
        for row in dataframe.head(5).to_dict(orient="records")
    ]
    return ToolResult(
        data={
            "attachment": record.to_dict(),
            "rows": int(len(dataframe)),
            "columns": columns,
            "smiles_column_candidates": _smiles_candidates(dataframe),
            "sample": sample,
        }
    )


def summarize_dataset(
    attachment_id: str,
    context: ExecutionContext,
    selected_columns: Optional[List[str]] = None,
) -> ToolResult:
    dataframe, record = load_attachment_dataframe(attachment_id, context)
    requested = selected_columns or list(dataframe.columns)
    unknown = [column for column in requested if column not in dataframe.columns]
    if unknown:
        raise ValueError(f"Unknown columns: {', '.join(unknown)}")
    requested = requested[:20]
    summaries: Dict[str, Any] = {}
    for column in requested:
        series = dataframe[column]
        summary: Dict[str, Any] = {
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() >= max(3, int(series.notna().sum() * 0.7)):
            description = numeric.describe(percentiles=[0.25, 0.5, 0.75]).to_dict()
            summary["numeric"] = {key: _json_value(value) for key, value in description.items()}
        else:
            counts = series.dropna().astype(str).value_counts().head(10)
            summary["top_values"] = [
                {"value": value, "count": int(count)}
                for value, count in counts.items()
            ]
        summaries[column] = summary
    return ToolResult(
        data={
            "attachment": record.to_dict(),
            "rows": int(len(dataframe)),
            "summary": summaries,
        }
    )


def _artifact_for_bytes(
    content: bytes,
    filename: str,
    content_type: str,
    context: ExecutionContext,
    kind: str,
) -> Dict[str, Any]:
    user_id = _require_context(context)
    stored = result_storage.store_bytes(
        job_id=context.job_id or f"data-{uuid.uuid4()}",
        content=content,
        filename=filename,
        content_type=content_type,
        user_id=user_id,
    )
    return {
        "id": stored.id,
        "kind": kind,
        "name": stored.filename,
        "content_type": stored.content_type,
        "size": stored.size,
        "download_url": result_storage.get_download_url(stored.id),
        "expires_at": stored.expires_at,
    }


def clean_molecule_dataset(
    attachment_id: str,
    context: ExecutionContext,
    smiles_column: Optional[str] = None,
    canonicalize: bool = True,
    drop_invalid: bool = True,
    deduplicate: bool = True,
    largest_fragment: bool = False,
) -> ToolResult:
    from rdkit import Chem

    dataframe, record = load_attachment_dataframe(attachment_id, context)
    candidates = _smiles_candidates(dataframe)
    column = smiles_column or (candidates[0] if candidates else None)
    if not column or column not in dataframe.columns:
        raise ValueError("A valid SMILES column must be selected")
    if len(dataframe) > MAX_SYNC_MOLECULES:
        raise ValueError(
            f"Chemical cleaning is limited to {MAX_SYNC_MOLECULES:,} molecules per Agent call; "
            "use the queued Data Curation task for larger datasets"
        )

    canonical_values: List[Optional[str]] = []
    valid_values: List[bool] = []
    errors: List[Optional[str]] = []
    for raw in dataframe[column].tolist():
        value = str(raw).strip() if pd.notna(raw) else ""
        molecule = Chem.MolFromSmiles(value) if value else None
        if molecule is None:
            canonical_values.append(None)
            valid_values.append(False)
            errors.append("invalid or empty SMILES")
            continue
        if largest_fragment:
            fragments = Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True)
            if fragments:
                molecule = max(fragments, key=lambda item: item.GetNumHeavyAtoms())
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        canonical_values.append(canonical if canonicalize else value)
        valid_values.append(True)
        errors.append(None)

    output = dataframe.copy()
    output["SMILES_Valid"] = valid_values
    output["Canonical_SMILES"] = canonical_values
    output["SMILES_Error"] = errors
    invalid_count = int((~output["SMILES_Valid"]).sum())
    if drop_invalid:
        output = output[output["SMILES_Valid"]].copy()
    duplicate_count = 0
    if deduplicate:
        before = len(output)
        valid = output["Canonical_SMILES"].notna()
        output = pd.concat(
            [
                output[valid].drop_duplicates(subset=["Canonical_SMILES"], keep="first"),
                output[~valid],
            ]
        ).sort_index()
        duplicate_count = before - len(output)

    csv_bytes = output.to_csv(index=False).encode("utf-8")
    stem = Path(record.filename).stem
    artifact = _artifact_for_bytes(
        csv_bytes,
        f"{stem}_cleaned.csv",
        "text/csv",
        context,
        "dataset",
    )
    warnings = []
    if largest_fragment:
        warnings.append("Largest-fragment selection changes multi-component structures and was explicitly enabled")
    return ToolResult(
        data={
            "input_rows": int(len(dataframe)),
            "output_rows": int(len(output)),
            "invalid_rows": invalid_count,
            "duplicates_removed": int(duplicate_count),
            "smiles_column": column,
        },
        artifacts=[artifact],
        warnings=warnings,
    )


FILTER_OPERATORS = {"eq", "ne", "lt", "lte", "gt", "gte", "in", "contains", "is_null"}


def filter_dataset(
    attachment_id: str,
    context: ExecutionContext,
    filters: Optional[List[Dict[str, Any]]] = None,
    columns: Optional[List[str]] = None,
    sort_by: Optional[str] = None,
    descending: bool = False,
    limit: Optional[int] = None,
) -> ToolResult:
    dataframe, record = load_attachment_dataframe(attachment_id, context)
    result = dataframe.copy()
    for rule in filters or []:
        column = str(rule.get("column") or "")
        operator = str(rule.get("operator") or "")
        value = rule.get("value")
        if column not in result.columns:
            raise ValueError(f"Unknown filter column: {column}")
        if operator not in FILTER_OPERATORS:
            raise ValueError(f"Unsupported filter operator: {operator}")
        series = result[column]
        if operator == "is_null":
            mask = series.isna() if bool(value) else series.notna()
        elif operator == "contains":
            mask = series.astype(str).str.contains(str(value), case=False, regex=False, na=False)
        elif operator == "in":
            values = value if isinstance(value, list) else [value]
            mask = series.isin(values)
        elif operator in {"lt", "lte", "gt", "gte"}:
            numeric = pd.to_numeric(series, errors="coerce")
            target = float(value)
            mask = {
                "lt": numeric < target,
                "lte": numeric <= target,
                "gt": numeric > target,
                "gte": numeric >= target,
            }[operator]
        elif operator == "eq":
            mask = series == value
        else:
            mask = series != value
        result = result[mask.fillna(False)]

    if columns:
        unknown = [column for column in columns if column not in result.columns]
        if unknown:
            raise ValueError(f"Unknown selected columns: {', '.join(unknown)}")
        result = result[columns]
    if sort_by:
        if sort_by not in result.columns:
            raise ValueError(f"Unknown sort column: {sort_by}")
        result = result.sort_values(sort_by, ascending=not descending, na_position="last")
    if limit is not None:
        result = result.head(max(1, min(int(limit), MAX_ROWS)))

    artifact = _artifact_for_bytes(
        result.to_csv(index=False).encode("utf-8"),
        f"{Path(record.filename).stem}_filtered.csv",
        "text/csv",
        context,
        "dataset",
    )
    return ToolResult(
        data={"input_rows": int(len(dataframe)), "output_rows": int(len(result))},
        artifacts=[artifact],
    )


def plot_dataset(
    attachment_id: str,
    context: ExecutionContext,
    chart_type: str,
    x: str,
    y: Optional[str] = None,
) -> ToolResult:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataframe, record = load_attachment_dataframe(attachment_id, context)
    chart_type = str(chart_type or "").lower()
    if chart_type not in {"histogram", "scatter", "box", "bar"}:
        raise ValueError("chart_type must be histogram, scatter, box, or bar")
    if x not in dataframe.columns or (y and y not in dataframe.columns):
        raise ValueError("Plot columns were not found")
    sample = dataframe.head(MAX_PLOT_POINTS)
    figure, axis = plt.subplots(figsize=(8, 5))
    if chart_type == "histogram":
        pd.to_numeric(sample[x], errors="coerce").dropna().plot.hist(ax=axis, bins=30)
    elif chart_type == "scatter":
        if not y:
            raise ValueError("Scatter plots require y")
        axis.scatter(
            pd.to_numeric(sample[x], errors="coerce"),
            pd.to_numeric(sample[y], errors="coerce"),
            s=16,
            alpha=0.65,
        )
        axis.set_ylabel(y)
    elif chart_type == "box":
        pd.to_numeric(sample[x], errors="coerce").dropna().plot.box(ax=axis)
    else:
        counts = sample[x].astype(str).value_counts().head(20)
        counts.plot.bar(ax=axis)
    axis.set_xlabel(x)
    axis.set_title(f"{chart_type.title()}: {x}" + (f" vs {y}" if y else ""))
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150)
    plt.close(figure)
    artifact = _artifact_for_bytes(
        buffer.getvalue(),
        f"{Path(record.filename).stem}_{chart_type}.png",
        "image/png",
        context,
        "plot",
    )
    return ToolResult(
        data={"chart_type": chart_type, "x": x, "y": y, "points": int(len(sample))},
        artifacts=[artifact],
    )

