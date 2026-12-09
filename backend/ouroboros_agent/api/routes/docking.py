"""
Docking API Routes

Provides a unified API for molecular docking with multiple backends.
Supports Boltz2, AutoDock Vina, Uni-Dock, DiffDock, and more.
"""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

from ouroboros_agent.core.auth import get_current_user

router = APIRouter(prefix="/docking", tags=["docking"])


class DockRequest(BaseModel):
    """Single docking request."""
    protein: str  # Sequence, PDB ID, or file content
    ligand: str   # SMILES
    method: str = "boltz2"
    options: Optional[Dict[str, Any]] = None


class BatchDockRequest(BaseModel):
    """Batch docking request."""
    protein: str
    ligands: List[str]
    method: str = "boltz2"
    options: Optional[Dict[str, Any]] = None


@router.get("/methods")
async def get_docking_methods():
    """
    Get list of available docking methods and their status.
    
    Returns:
        List of docking methods with availability status
    """
    try:
        from ouroboros_agent.core.docking import get_available_engines
        
        engines = get_available_engines()
        return {
            "status": "success",
            "methods": engines
        }
    except ImportError:
        # Fallback if docking module not available
        return {
            "status": "success",
            "methods": [
                {
                    "name": "boltz2",
                    "description": "Boltz2 structure-based affinity prediction",
                    "available": True,
                    "supports_batch": True,
                    "gpu_accelerated": True,
                    "requires_prepared_receptor": False
                },
                {
                    "name": "vina",
                    "description": "AutoDock Vina molecular docking",
                    "available": False,
                    "supports_batch": False,
                    "gpu_accelerated": False,
                    "requires_prepared_receptor": True
                },
                {
                    "name": "unidock",
                    "description": "Uni-Dock GPU-accelerated molecular docking",
                    "available": False,
                    "supports_batch": True,
                    "gpu_accelerated": True,
                    "requires_prepared_receptor": True
                },
                {
                    "name": "diffdock",
                    "description": "DiffDock diffusion-based molecular docking",
                    "available": False,
                    "supports_batch": True,
                    "gpu_accelerated": True,
                    "requires_prepared_receptor": False
                }
            ]
        }


@router.post("/dock")
async def dock_molecule(request: DockRequest):
    """
    Dock a single molecule to a protein.
    
    Args:
        request: DockRequest with protein, ligand, method, and options
        
    Returns:
        Docking result with poses and scores
    """
    try:
        from ouroboros_agent.core.docking import dock_molecule as _dock_molecule
        
        options = request.options or {}
        result = _dock_molecule(
            protein=request.protein,
            ligand=request.ligand,
            engine=request.method,
            **options
        )
        
        return result.to_dict()
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception(f"Docking error: {e}")
        raise HTTPException(status_code=500, detail=f"Docking failed: {str(e)}")


@router.post("/batch")
async def batch_dock(request: BatchDockRequest):
    """
    Batch dock multiple molecules to a protein.
    
    Args:
        request: BatchDockRequest with protein, ligands, method, and options
        
    Returns:
        List of docking results
    """
    try:
        from ouroboros_agent.core.docking import dock_batch
        
        options = request.options or {}
        results = dock_batch(
            protein=request.protein,
            ligands=request.ligands,
            engine=request.method,
            **options
        )
        
        return {
            "status": "success",
            "total": len(request.ligands),
            "results": [r.to_dict() for r in results]
        }
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception(f"Batch docking error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch docking failed: {str(e)}")


@router.get("/status/{job_id}")
async def get_docking_status(job_id: str):
    """
    Get status of a docking job (for async docking).
    
    Args:
        job_id: Job ID returned from dock or batch_dock
        
    Returns:
        Job status and progress
    """
    # TODO: Implement async job tracking
    return {
        "job_id": job_id,
        "status": "not_implemented",
        "message": "Async docking not yet implemented"
    }


class XDockTarget(BaseModel):
    """Single XDock target row."""
    target_name: str = Field(..., min_length=1, max_length=120)
    uniprot_id: Optional[str] = None
    sequence: Optional[str] = None
    pdb_id: Optional[str] = None
    pdb_file_name: Optional[str] = None
    pdb_content: Optional[str] = None
    chain: Optional[str] = "A"
    structure_type: str = Field(default="holo", description="apo, holo, or cocrystal")
    cocrystal_ligand_resname: Optional[str] = None
    mutation: Optional[str] = None
    domain_start: Optional[str] = None
    domain_end: Optional[str] = None


class XDockLigand(BaseModel):
    """Single XDock ligand row."""
    ligand_id: str = Field(..., min_length=1, max_length=120)
    smiles: str = Field(..., min_length=1)


class XDockRunRequest(BaseModel):
    """Run XDock from user-provided targets and ligands."""
    run_name: str = Field(default="XDock_Run", max_length=120)
    targets: List[XDockTarget] = Field(..., min_items=1, max_items=50)
    ligands: List[XDockLigand] = Field(..., min_items=1, max_items=500)
    output_mode: str = Field(default="multi_target", description="multi_target or single_target_multi_pocket")
    engines: List[str] = Field(default_factory=lambda: ["vina"])
    pocket_method: str = Field(default="auto")
    max_pockets: int = Field(default=8, ge=1, le=50)
    exhaustiveness: int = Field(default=8, ge=1, le=64)
    n_poses: int = Field(default=5, ge=1, le=20)
    workers: int = Field(default=2, ge=1, le=16)
    docking_timeout: int = Field(default=600, ge=60, le=7200)
    pipeline_timeout: int = Field(default=7200, ge=300, le=86400)
    hit_threshold: float = Field(default=-7.0)
    export_complexes: str = Field(default="best", description="best, all, or none")
    export_top_n: int = Field(default=10, ge=1, le=100)
    visualize: bool = True
    interactions: bool = True


class XDockRunResponse(BaseModel):
    status: str
    job_id: str
    run_name: str
    total_targets: int
    total_ligands: int
    output_mode: str
    engines: List[str]
    top_results: List[Dict[str, Any]] = []
    score_matrix_url: Optional[str] = None
    summary_url: Optional[str] = None
    report_url: Optional[str] = None
    archive_url: Optional[str] = None
    expires_at: Optional[str] = None
    viewer_manifest: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@router.post(
    "/xdock",
    response_model=XDockRunResponse,
    summary="Run XDock Molecular Docking",
    description="Run the integrated XDock multi-target molecular docking pipeline from uploaded targets and ligands."
)
async def run_xdock(request: XDockRunRequest, user: dict = Depends(get_current_user)):
    """Run XDock as an authenticated heavy DrugMiner job."""
    import asyncio
    import csv
    import os
    import re
    import shutil
    import subprocess
    import zipfile
    from pathlib import Path

    from ouroboros_agent.config import get_config
    from ouroboros_agent.core.job_manager import job_manager, JobType, JobStatus
    from ouroboros_agent.core.result_storage import result_storage

    allowed_engines = {"vina", "gnina", "smina"}
    engines = []
    for engine in request.engines or ["vina"]:
        clean_engine = str(engine).lower().strip()
        if clean_engine not in allowed_engines:
            raise HTTPException(status_code=400, detail=f"Unsupported docking engine: {engine}")
        if clean_engine not in engines:
            engines.append(clean_engine)
    if not engines:
        engines = ["vina"]

    output_mode = request.output_mode.strip()
    if output_mode not in {"multi_target", "single_target_multi_pocket"}:
        raise HTTPException(status_code=400, detail="output_mode must be multi_target or single_target_multi_pocket")
    if request.export_complexes not in {"best", "all", "none"}:
        raise HTTPException(status_code=400, detail="export_complexes must be best, all, or none")

    def safe_name(value: str, fallback: str = "xdock") -> str:
        value = re.sub(r"[^A-Za-z0-9_.-]+", "_", (value or fallback).strip()).strip("._")
        return value[:80] or fallback

    def clean_cell(value: Optional[str]) -> str:
        return (value or "").replace("\r", " ").replace("\n", " ").strip()

    for target in request.targets:
        if not any([clean_cell(target.uniprot_id), clean_cell(target.sequence), clean_cell(target.pdb_id), clean_cell(target.pdb_content)]):
            raise HTTPException(status_code=400, detail=f"Target {target.target_name} needs UniProt ID, sequence, PDB ID, or uploaded PDB content")
    for ligand in request.ligands:
        if not clean_cell(ligand.smiles):
            raise HTTPException(status_code=400, detail=f"Ligand {ligand.ligand_id} has empty SMILES")

    run_name = safe_name(request.run_name, "XDock_Run")
    job = job_manager.create_job(
        job_type=JobType.MOLECULAR_DOCKING.value,
        user_id=user.get("id"),
        details={
            "name": f"Molecular Docking: {run_name}",
            "description": f"XDock run with {len(request.targets)} targets and {len(request.ligands)} ligands",
            "run_name": run_name,
            "targets": len(request.targets),
            "ligands": len(request.ligands),
            "engines": engines,
            "output_mode": output_mode,
        },
    )
    job_manager.update_job(job.id, status=JobStatus.RUNNING.value, progress=5.0)

    def response_payload(response: XDockRunResponse) -> dict:
        if hasattr(response, "model_dump"):
            return response.model_dump()
        return response.dict()

    def yaml_list(values):
        return "[" + ", ".join(f'"{v}"' for v in values) + "]"

    def write_config(job_dir: Path) -> Path:
        enabled = "true" if request.visualize else "false"
        interactions = "true" if request.interactions else "false"
        score_metric = f"{engines[0]}_score"
        config_text = f"""paths:
  structures_dir: structures
  prepared_dir: prepared
  pockets_dir: pockets
  results_dir: results
  ligands_csv: ligands.csv
  targets_file: targets.csv

input:
  prefer_structure_input: true
  allow_structure_without_sequence: true
  strict_target_validation: false

protein:
  max_pdb_structures: 3
  min_sequence_identity: 0.90
  min_resolution: 3.0
  prefer_holo: true
  prefer_wildtype: true
  alphafold_min_plddt: 70.0
  add_hydrogens_ph: 7.4
  remove_water: true
  remove_heterogens: true

pocket:
  method: \"{request.pocket_method}\"
  fpocket:
    min_alpha_spheres: 30
    min_druggability_score: 0.2
  sasa:
    probe_radius: 1.4
    min_residues: 8
  ligand_site:
    distance_cutoff: 5.0
    min_ligand_heavy_atoms: 6
    max_pocket_dist: 15.0
  clustering:
    similarity_threshold: 1.2
    max_pockets_per_target: {int(request.max_pockets)}

ligand:
  smiles_column: \"SMILES\"
  id_column: \"ID\"
  standardize: true
  add_hydrogens: true

conformer:
  enabled: false

docking:
  engines: {yaml_list(engines)}
  n_poses: {int(request.n_poses)}
  padding: 5.0
  min_box_size: 15.0
  vina:
    exhaustiveness: {int(request.exhaustiveness)}
    num_modes: {int(request.n_poses)}
    energy_range: 3.0
    scoring_function: \"vina\"
  smina:
    exhaustiveness: {int(request.exhaustiveness)}
    num_modes: {int(request.n_poses)}
    energy_range: 3.0
    scoring_function: \"vinardo\"
  gnina:
    exhaustiveness: {int(request.exhaustiveness)}
    num_modes: {int(request.n_poses)}
    cnn_scoring: \"rescore\"
    gpu: false

analysis:
  score_metric: \"{score_metric}\"
  hit_threshold: {float(request.hit_threshold)}
  multi_target_min_hits: 2
  export_complexes: \"{request.export_complexes}\"
  export_top_n: {int(request.export_top_n)}
  refinement:
    enabled: false
  interaction:
    enabled: {interactions}
    hbond_dist: 3.5
    hydrophobic_dist: 4.5

output_control:
  mode: {output_mode}
  top_n_per_target: 5
  top_n_per_pocket: 1
  deduplicate_by_engine: true

visualization:
  enabled: {enabled}
  score_heatmap: {enabled}
  interaction_heatmap: {enabled}
  score_distribution: {enabled}
  engine_pair_scatter: {"true" if request.visualize and len(engines) > 1 else "false"}

quality_assessment:
  enabled: true
  min_rama_favored: 0.80
  max_clash_score: 30.0
  min_plddt: 70.0

parallel:
  max_workers: {int(request.workers)}
  docking_timeout: {int(request.docking_timeout)}
"""
        config_path = job_dir / "config.yaml"
        config_path.write_text(config_text, encoding="utf-8")
        return config_path

    def build_command(xdock_root: Path, config_path: Path):
        import sys
        configured_python = os.getenv("XDOCK_PYTHON", "").strip()
        python_bin = configured_python or sys.executable
        run_pipeline = xdock_root / "run_pipeline.py"
        return [python_bin, str(run_pipeline), "--config", str(config_path)]

    def read_csv_rows(path: Path, limit: int = 100):
        if not path.exists():
            return []
        rows = []
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                cleaned = {str(k): v for k, v in row.items() if k is not None}
                if "score" in cleaned:
                    try:
                        cleaned["score"] = float(cleaned["score"])
                    except Exception:
                        pass
                if "rank" in cleaned:
                    try:
                        cleaned["rank"] = int(float(cleaned["rank"]))
                    except Exception:
                        pass
                rows.append(cleaned)
                if len(rows) >= limit:
                    break
        return rows

    def run_sync():
        try:
            config = get_config()
            xdock_root = Path(os.getenv("XDOCK_HOME", str(Path(__file__).resolve().parents[4] / "external" / "xdock"))).resolve()
            if not (xdock_root / "run_pipeline.py").exists():
                raise FileNotFoundError(f"XDock run_pipeline.py not found under {xdock_root}")

            job_dir = config.datasets_dir / "xdock_jobs" / str(user.get("id", "anonymous")) / job.id
            structures_dir = job_dir / "structures"
            job_dir.mkdir(parents=True, exist_ok=True)
            structures_dir.mkdir(parents=True, exist_ok=True)

            target_rows = []
            for target in request.targets:
                pdb_file = ""
                if clean_cell(target.pdb_content):
                    file_name = safe_name(target.pdb_file_name or f"{target.target_name}.pdb", f"{target.target_name}.pdb")
                    if not file_name.lower().endswith(".pdb"):
                        file_name += ".pdb"
                    pdb_path = structures_dir / file_name
                    pdb_path.write_text(target.pdb_content or "", encoding="utf-8")
                    pdb_file = str(Path("structures") / file_name)
                target_rows.append({
                    "target_name": clean_cell(target.target_name),
                    "uniprot_id": clean_cell(target.uniprot_id),
                    "sequence": clean_cell(target.sequence),
                    "chain": clean_cell(target.chain) or "A",
                    "mutation": clean_cell(target.mutation),
                    "domain_start": clean_cell(target.domain_start),
                    "domain_end": clean_cell(target.domain_end),
                    "pdb_id": clean_cell(target.pdb_id),
                    "pdb_file": pdb_file,
                    "structure_type": clean_cell(target.structure_type) or "holo",
                    "cocrystal_ligand_resname": clean_cell(target.cocrystal_ligand_resname),
                })

            with (job_dir / "targets.csv").open("w", encoding="utf-8", newline="") as handle:
                fieldnames = ["target_name", "uniprot_id", "sequence", "chain", "mutation", "domain_start", "domain_end", "pdb_id", "pdb_file", "structure_type", "cocrystal_ligand_resname"]
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(target_rows)

            with (job_dir / "ligands.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["ID", "SMILES"])
                writer.writeheader()
                for ligand in request.ligands:
                    writer.writerow({"ID": clean_cell(ligand.ligand_id), "SMILES": clean_cell(ligand.smiles)})

            config_path = write_config(job_dir)
            job_manager.update_job(job.id, progress=15.0)

            command = build_command(xdock_root, config_path)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(xdock_root) + os.pathsep + env.get("PYTHONPATH", "")
            system_libstdcxx = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
            if Path(system_libstdcxx).exists():
                existing_preload = env.get("LD_PRELOAD", "").strip()
                env["LD_PRELOAD"] = f"{system_libstdcxx} {existing_preload}".strip()
            from ouroboros_agent.core.process_registry import run_cancellable
            completed = run_cancellable(
                job.id,
                command,
                cwd=str(job_dir),
                env=env,
                text=True,
                timeout=int(request.pipeline_timeout),
            )
            (job_dir / "xdock_stdout.log").write_text(completed.stdout or "", encoding="utf-8")
            (job_dir / "xdock_stderr.log").write_text(completed.stderr or "", encoding="utf-8")
            if completed.returncode != 0:
                error_tail = "\n".join(((completed.stderr or completed.stdout or "XDock failed").splitlines())[-60:])
                raise RuntimeError(error_tail or f"XDock exited with code {completed.returncode}")

            job_manager.update_job(job.id, progress=85.0)
            results_dir = job_dir / "results"
            scores_dir = results_dir / "scores"
            score_matrix_path = scores_dir / "score_matrix.csv"
            ranking_path = scores_dir / "multi_target_ranking.csv"
            summary_path = scores_dir / "docking_summary.csv"
            report_path = results_dir / "report.html"

            top_source = ranking_path if ranking_path.exists() else score_matrix_path
            top_results = read_csv_rows(top_source, 100)
            if top_results and any("score" in row for row in top_results):
                top_results = sorted(top_results, key=lambda item: item.get("score") if isinstance(item.get("score"), (int, float)) else 999999)[:100]

            score_result = None
            if score_matrix_path.exists():
                score_result = result_storage.store_result(
                    job_id=job.id,
                    content=score_matrix_path.read_text(encoding="utf-8", errors="replace"),
                    filename=f"xdock_score_matrix_{job.id}.csv",
                    content_type="text/csv",
                    user_id=user.get("id"),
                )
            summary_result = None
            if summary_path.exists():
                summary_result = result_storage.store_result(
                    job_id=job.id,
                    content=summary_path.read_text(encoding="utf-8", errors="replace"),
                    filename=f"xdock_docking_summary_{job.id}.csv",
                    content_type="text/csv",
                    user_id=user.get("id"),
                )
            report_result = None
            if report_path.exists():
                report_result = result_storage.store_result(
                    job_id=job.id,
                    content=report_path.read_text(encoding="utf-8", errors="replace"),
                    filename=f"xdock_report_{job.id}.html",
                    content_type="text/html",
                    user_id=user.get("id"),
                )

            viewer_items = []
            viewer_candidates = []
            viewer_content_types = {
                ".pdb": "chemical/x-pdb",
                ".pdbqt": "chemical/x-pdbqt",
                ".sdf": "chemical/x-mdl-sdfile",
                ".mol": "chemical/x-mdl-molfile",
                ".mol2": "chemical/x-mol2",
            }
            if results_dir.exists():
                for item in results_dir.rglob("*"):
                    if not item.is_file() or item.suffix.lower() not in viewer_content_types:
                        continue
                    if item.stat().st_size > 50 * 1024 * 1024:
                        continue
                    relative_parts = [part.lower() for part in item.relative_to(results_dir).parts]
                    if any("complex" in part for part in relative_parts):
                        kind = "complex"
                    elif any("pose" in part for part in relative_parts):
                        kind = "pose"
                    else:
                        continue
                    viewer_candidates.append((0 if kind == "complex" else 1, kind, item))
            viewer_candidates.sort(key=lambda value: (value[0], str(value[2])))
            for _, kind, item in viewer_candidates[:20]:
                stored_structure = result_storage.store_bytes(
                    job_id=job.id,
                    content=item.read_bytes(),
                    filename=f"xdock_{kind}_{safe_name(item.name, kind)}",
                    content_type=viewer_content_types[item.suffix.lower()],
                    user_id=user.get("id"),
                )
                viewer_items.append({
                    "id": stored_structure.id,
                    "name": item.name,
                    "kind": kind,
                    "format": item.suffix.lower().lstrip("."),
                    "size": stored_structure.size,
                    "download_url": result_storage.get_download_url(stored_structure.id),
                })
            viewer_manifest = {
                "structures": viewer_items,
                "default_id": viewer_items[0]["id"] if viewer_items else None,
            }

            archive_path = job_dir / f"xdock_output_{job.id}.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for item in job_dir.rglob("*"):
                    if item == archive_path or not item.is_file():
                        continue
                    archive.write(item, item.relative_to(job_dir))
            archive_result = result_storage.store_bytes(
                job_id=job.id,
                content=archive_path.read_bytes(),
                filename=f"xdock_output_{job.id}.zip",
                content_type="application/zip",
                user_id=user.get("id"),
            )

            response = XDockRunResponse(
                status="success",
                job_id=job.id,
                run_name=run_name,
                total_targets=len(request.targets),
                total_ligands=len(request.ligands),
                output_mode=output_mode,
                engines=engines,
                top_results=top_results,
                score_matrix_url=result_storage.get_download_url(score_result.id) if score_result else None,
                summary_url=result_storage.get_download_url(summary_result.id) if summary_result else None,
                report_url=result_storage.get_download_url(report_result.id) if report_result else None,
                archive_url=result_storage.get_download_url(archive_result.id) if archive_result else None,
                expires_at=archive_result.expires_at,
                viewer_manifest=viewer_manifest,
            )
            job_manager.complete_job(job.id, result={**response_payload(response), "summary": f"XDock completed with {len(top_results)} preview rows"})
            return response
        except subprocess.TimeoutExpired:
            logger.exception("XDock timed out")
            message = f"XDock timed out after {request.pipeline_timeout} seconds"
            job_manager.fail_job(job.id, message)
            return XDockRunResponse(
                status="error",
                job_id=job.id,
                run_name=run_name,
                total_targets=len(request.targets),
                total_ligands=len(request.ligands),
                output_mode=output_mode,
                engines=engines,
                error=message,
            )
        except Exception as exc:
            logger.exception("XDock run failed")
            job_manager.fail_job(job.id, str(exc))
            return XDockRunResponse(
                status="error",
                job_id=job.id,
                run_name=run_name,
                total_targets=len(request.targets),
                total_ligands=len(request.ligands),
                output_mode=output_mode,
                engines=engines,
                error=str(exc),
            )

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, run_sync)
