"""PoseBusters case freezing and redocking score helpers."""

import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from evaluation import SCHEMA_VERSION
from evaluation.contracts import load_csv, make_manifest, sha256_file, utc_now


REQUIRED_CASE_FIELDS = ("case_id", "pdb_id", "protein_chain", "ligand_resname", "reference_ligand_path")


def select_cases(source: Path, output: Path, count: int = 50, seed: int = 2026) -> Dict[str, Any]:
    rows = load_csv(source)
    eligible = [row for row in rows if row.get("pdb_id") and row.get("reference_ligand_path")]
    if len(eligible) < count:
        raise ValueError("Only %d eligible complexes found; %d requested" % (len(eligible), count))
    rng = random.Random(seed)
    rng.shuffle(eligible)
    selected = sorted(eligible[:count], key=lambda row: row["pdb_id"])
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(REQUIRED_CASE_FIELDS + ("source_url", "predicted_ligand_path", "review_status")))
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(selected, start=1):
            writer.writerow({**row, "case_id": "PB%03d" % index, "review_status": "selected_unreviewed"})
    return {"selected": len(selected), "seed": seed, "output": str(output), "source_sha256": sha256_file(source)}


def _load_ligand(path: Path):
    from rdkit import Chem

    suffix = path.suffix.lower()
    if suffix in {".sdf", ".mol"}:
        molecule = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=True)
    elif suffix == ".mol2":
        molecule = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)
    else:
        raise ValueError("Ligand must be SDF, MOL, or MOL2: %s" % path)
    if molecule is None or molecule.GetNumConformers() == 0:
        raise ValueError("Could not read a 3D ligand from %s" % path)
    return molecule


def score_case(row: Dict[str, str], rmsd_threshold: float = 2.0) -> Dict[str, Any]:
    from rdkit.Chem import rdMolAlign

    reference_path = Path(row["reference_ligand_path"])
    predicted_path = Path(row["predicted_ligand_path"])
    reference = _load_ligand(reference_path)
    predicted = _load_ligand(predicted_path)
    rmsd = float(rdMolAlign.GetBestRMS(predicted, reference))
    bust_results = None
    try:
        from posebusters import PoseBusters

        bust_results = PoseBusters(config="dock").bust(mol_pred=predicted, mol_true=reference, full_report=False).to_dict(orient="records")
    except ImportError:
        pass
    return {
        "case_id": row["case_id"],
        "pdb_id": row["pdb_id"],
        "rmsd_angstrom": rmsd,
        "redocking_success": rmsd <= rmsd_threshold,
        "posebusters": bust_results,
        "reference_sha256": sha256_file(reference_path),
        "predicted_sha256": sha256_file(predicted_path),
    }


def score_manifest(manifest_path: Path, output_path: Path, rmsd_threshold: float = 2.0, dry_run: bool = False) -> Dict[str, Any]:
    rows = load_csv(manifest_path)
    missing = [row.get("case_id") or "unknown" for row in rows if not row.get("predicted_ligand_path")]
    if dry_run:
        return {"dry_run": True, "cases": len(rows), "missing_predictions": missing, "threshold": rmsd_threshold}
    results = []
    for row in rows:
        try:
            results.append(score_case(row, rmsd_threshold))
        except Exception as exc:
            results.append({"case_id": row.get("case_id"), "pdb_id": row.get("pdb_id"), "redocking_success": False, "error": "%s: %s" % (type(exc).__name__, exc)})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "rmsd_threshold_angstrom": rmsd_threshold,
        "n": len(results),
        "success_rate": sum(bool(row.get("redocking_success")) for row in results) / len(results) if results else None,
        "failures": sum(bool(row.get("error")) for row in results),
        "results": results,
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = make_manifest("posebusters-redocking", "docking", [manifest_path], models={"rmsd_threshold_angstrom": rmsd_threshold})
    manifest["outputs"] = [{"path": str(output_path), "sha256": sha256_file(output_path), "rows": len(results)}]
    output_path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
