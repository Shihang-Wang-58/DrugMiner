"""Prepare source-identified activity data and queue native QSAR training."""

import csv
import hashlib
import io
import math
from collections import defaultdict
from statistics import median

from ouroboros_agent.core.research_providers import BindingDBProvider, chembl_provider
from ouroboros_agent.core.result_storage import result_storage
from ouroboros_agent.core.tooling import ExecutionContext, ToolResult, ToolSpec


bindingdb_provider = BindingDBProvider()


def _measurements(records, source):
    from rdkit import Chem

    for record in records:
        if source == "chembl":
            if (
                record.get("standard_type") != "IC50"
                or record.get("standard_relation") != "="
                or record.get("assay_type") != "B"
                or record.get("target_organism") != "Homo sapiens"
                or record.get("data_validity_comment") not in (None, "", "Manually validated")
            ):
                continue
            value = record.get("standard_value_nm")
            smiles = record.get("canonical_smiles")
            record_id = record.get("activity_id")
            ligand_id = record.get("molecule_chembl_id")
            assay_id = record.get("assay_chembl_id")
            document = record.get("document_chembl_id")
        else:
            if record.get("affinity_type") != "IC50":
                continue
            value = str(record.get("affinity")).strip().removeprefix("=")
            smiles = record.get("smile")
            record_id = None
            ligand_id = record.get("monomerid")
            assay_id = None
            document = record.get("doi") or record.get("pmid")
        try:
            ic50_nm = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(ic50_nm) or ic50_nm <= 0 or not smiles:
            continue
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        yield {
            "SMILES": Chem.MolToSmiles(molecule, isomericSmiles=True),
            "IC50_nM": ic50_nm,
            "pIC50": 9.0 - math.log10(ic50_nm),
            "activity_id": record_id,
            "ligand_id": ligand_id,
            "assay_id": assay_id,
            "document": document,
        }


def train_activity_qsar(args, context: ExecutionContext) -> ToolResult:
    if not context.user_id:
        raise PermissionError("An authenticated user is required to train an activity QSAR model")

    from ouroboros_agent.api.routes.modeling import QSARTrainRequest, queue_user_qsar

    source = args.get("source", "chembl")
    target = args["target_id"].strip().upper()
    limit = args.get("limit", 1000)
    if source == "chembl":
        if not target.startswith("CHEMBL") or not target[6:].isdigit():
            raise ValueError("ChEMBL requires a target ChEMBL ID")
        result = chembl_provider.activities(target, limit, "IC50")
    else:
        result = bindingdb_provider.activities(target)
    records = result["records"]
    measurements = list(_measurements(records[:limit], source))
    by_molecule = defaultdict(list)
    for row in measurements:
        by_molecule[row["SMILES"]].append(row["pIC50"])
    counts = {
        "source": source,
        "target_id": target,
        "endpoint": "pIC50",
        "returned_activity_records": len(records),
        "activity_records_considered": min(len(records), limit),
        "accepted_measurements": len(measurements),
        "unique_structures": len(by_molecule),
    }
    warnings = list(result.get("warnings", []))
    if source == "bindingdb":
        warnings.append("BindingDB 查询按 UniProt accession，返回的记录缺少结构构建体和实验条件详情。")
    data = {**counts, "provenance": result["provenance"], "pagination": result.get("pagination")}
    if result.get("retry_notice"):
        data["retry_notice"] = result["retry_notice"]
    if len(by_molecule) < 30:
        data.update(status="error", message="可用于回归的唯一结构不足 30 个。")
        return ToolResult(data, warnings=warnings, ok=False)

    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(measurements[0]))
    writer.writeheader()
    writer.writerows(measurements)
    evidence = csv_buffer.getvalue()
    stored = result_storage.store_result(
        job_id=context.job_id or f"activity-{target}",
        content=evidence,
        filename=f"{source}-{target}-IC50.csv",
        content_type="text/csv",
        user_id=context.user_id,
    )
    dataset = {
        **data,
        "result_id": stored.id,
        "sha256": hashlib.sha256(evidence.encode("utf-8")).hexdigest(),
        "aggregation": "median pIC50 per canonical isomeric SMILES",
    }
    request = QSARTrainRequest(
        model_name=f"{target}_{source}_pIC50",
        task_type="regression",
        rows=[{"smiles": smiles, "label": median(values)} for smiles, values in sorted(by_molecule.items())],
        epochs=args.get("epochs", 20),
    )
    job = queue_user_qsar(request, {"id": context.user_id}, activity_dataset=dataset)
    artifact = {
        "id": stored.id,
        "kind": "dataset",
        "name": stored.filename,
        "download_url": result_storage.get_download_url(stored.id),
    }
    return ToolResult(
        data={**data, "status": job.status, "job_id": job.job_id, "dataset": artifact},
        artifacts=[artifact],
        warnings=warnings,
    )


ACTIVITY_QSAR_TOOL = ToolSpec(
    name="train_activity_qsar",
    description=(
        "Collect measured IC50 SAR from ChEMBL target ID or BindingDB UniProt accession, preserve a source "
        "CSV, and queue an Ouroboros M1c pIC50 QSAR regression model. Returns measured counts and a job ID."
    ),
    parameters={
        "type": "object",
        "properties": {
            "source": {"type": "string", "enum": ["chembl", "bindingdb"], "default": "chembl"},
            "target_id": {"type": "string", "minLength": 6, "maxLength": 25},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 1000},
            "epochs": {"type": "integer", "minimum": 10, "maximum": 2000, "default": 20},
        },
        "required": ["target_id"],
    },
    handler=train_activity_qsar,
    tags={"sar", "bioactivity", "QSAR", "train", "chembl", "bindingdb"},
    execution_class="external",
    cost_class="high",
    risk_level="medium",
    side_effects="artifacts",
    provenance_required=True,
)
