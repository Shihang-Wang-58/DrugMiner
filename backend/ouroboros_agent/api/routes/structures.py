"""Structure preparation helpers for the browser molecular viewer."""

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ouroboros_agent.core.auth import get_current_user


router = APIRouter(prefix="/structures", tags=["Structures"])


class ConformerRequest(BaseModel):
    smiles: str = Field(..., min_length=1, max_length=5000)
    optimize: bool = True
    random_seed: int = Field(42, ge=0, le=2_147_483_647)


class ConformerResponse(BaseModel):
    canonical_smiles: str
    sdf: str
    method: str
    optimized: bool


def _generate_conformer(request: ConformerRequest) -> ConformerResponse:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.MolFromSmiles(request.smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES")
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    molecule = Chem.AddHs(molecule)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(request.random_seed)
    params.useRandomCoords = False
    status = AllChem.EmbedMolecule(molecule, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(molecule, params)
    if status != 0:
        raise ValueError("RDKit could not generate a 3D conformer")

    method = "ETKDGv3"
    optimized = False
    if request.optimize:
        try:
            if AllChem.MMFFHasAllMoleculeParams(molecule):
                result = AllChem.MMFFOptimizeMolecule(molecule, maxIters=500)
                method += "+MMFF94"
            else:
                result = AllChem.UFFOptimizeMolecule(molecule, maxIters=500)
                method += "+UFF"
            optimized = result in (0, 1)
        except Exception:
            method += "+unoptimized"
    molecule.SetProp("_Name", canonical)
    sdf = Chem.MolToMolBlock(molecule) + "\n$$$$\n"
    return ConformerResponse(
        canonical_smiles=canonical,
        sdf=sdf,
        method=method,
        optimized=optimized,
    )


@router.post("/conformer", response_model=ConformerResponse, summary="Generate a 3D ligand conformer")
async def generate_conformer(
    request: ConformerRequest,
    user: dict = Depends(get_current_user),
):
    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(None, lambda: _generate_conformer(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Conformer generation failed: {exc}") from exc

