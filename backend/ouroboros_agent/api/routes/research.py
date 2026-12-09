"""Authenticated literature research API."""

import asyncio
import csv
import io
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ouroboros_agent.core.auth import get_current_user
from ouroboros_agent.core.literature import LiteratureError, literature_service
from ouroboros_agent.core.research_providers import (
    CHEMBL_ACTIVITY_MAX_RECORDS,
    ProviderError,
    chembl_provider,
    clinical_trials_provider,
    open_targets_provider,
    pubchem_provider,
    rcsb_provider,
    uniprot_provider,
)
from ouroboros_agent.core.result_storage import result_storage


router = APIRouter(prefix="/research", tags=["Research"])


class LiteratureSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    from_year: Optional[int] = Field(None, ge=1800, le=2200)
    to_year: Optional[int] = Field(None, ge=1800, le=2200)
    sort: str = Field("relevance")
    open_access: bool = False
    article_type: Optional[str] = Field(None, max_length=80)
    limit: int = Field(10, ge=1, le=20)


class ArticleRequest(BaseModel):
    identifier: str = Field(..., min_length=1, max_length=300)


class RelatedArticlesRequest(ArticleRequest):
    relation: str = Field(..., description="citations or references")
    limit: int = Field(10, ge=1, le=20)


class LiteratureExportRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(..., min_items=1, max_items=100)
    format: str = Field("csv", description="csv, ris, or bibtex")


async def _run_literature(function, *args, **kwargs):
    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(None, lambda: function(*args, **kwargs))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LiteratureError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/literature/search", summary="Search biomedical literature")
async def search_literature_api(
    request: LiteratureSearchRequest,
    user: dict = Depends(get_current_user),
):
    return await _run_literature(
        literature_service.search,
        query=request.query,
        from_year=request.from_year,
        to_year=request.to_year,
        sort=request.sort,
        open_access=request.open_access,
        article_type=request.article_type,
        limit=request.limit,
    )


@router.post("/literature/article", summary="Get one literature record")
async def get_literature_article_api(
    request: ArticleRequest,
    user: dict = Depends(get_current_user),
):
    return {"record": await _run_literature(literature_service.get_article, request.identifier)}


@router.post("/literature/related", summary="Get citations or references")
async def get_related_literature_api(
    request: RelatedArticlesRequest,
    user: dict = Depends(get_current_user),
):
    return await _run_literature(
        literature_service.related,
        request.identifier,
        request.relation,
        request.limit,
    )


def _as_csv(records: List[Dict[str, Any]]) -> bytes:
    fields = [
        "citation_id",
        "title",
        "authors",
        "journal",
        "year",
        "pmid",
        "pmcid",
        "doi",
        "url",
        "open_access",
        "cited_by_count",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue().encode("utf-8-sig")


def _as_ris(records: List[Dict[str, Any]]) -> bytes:
    lines = []
    for record in records:
        lines.append("TY  - JOUR")
        if record.get("title"):
            lines.append(f"TI  - {record['title']}")
        if record.get("authors"):
            for author in str(record["authors"]).split(","):
                lines.append(f"AU  - {author.strip()}")
        if record.get("journal"):
            lines.append(f"JO  - {record['journal']}")
        if record.get("year"):
            lines.append(f"PY  - {record['year']}")
        if record.get("doi"):
            lines.append(f"DO  - {record['doi']}")
        if record.get("pmid"):
            lines.append(f"AN  - PMID:{record['pmid']}")
        if record.get("url"):
            lines.append(f"UR  - {record['url']}")
        lines.extend(["ER  - ", ""])
    return "\n".join(lines).encode("utf-8")


def _as_bibtex(records: List[Dict[str, Any]]) -> bytes:
    entries = []
    for index, record in enumerate(records, start=1):
        key = record.get("pmid") or f"drugminer{index}"
        fields = {
            "title": record.get("title"),
            "author": record.get("authors"),
            "journal": record.get("journal"),
            "year": record.get("year"),
            "doi": record.get("doi"),
            "url": record.get("url"),
        }
        body = ",\n".join(
            f"  {name} = {{{str(value).replace('{', '').replace('}', '')}}}"
            for name, value in fields.items()
            if value
        )
        entries.append(f"@article{{{key},\n{body}\n}}")
    return "\n\n".join(entries).encode("utf-8")


@router.post("/literature/export", summary="Export literature records")
async def export_literature_api(
    request: LiteratureExportRequest,
    user: dict = Depends(get_current_user),
):
    export_format = request.format.lower()
    if export_format == "csv":
        content, extension, content_type = _as_csv(request.records), "csv", "text/csv"
    elif export_format == "ris":
        content, extension, content_type = _as_ris(request.records), "ris", "application/x-research-info-systems"
    elif export_format == "bibtex":
        content, extension, content_type = _as_bibtex(request.records), "bib", "application/x-bibtex"
    else:
        raise HTTPException(status_code=400, detail="format must be csv, ris, or bibtex")
    stored = result_storage.store_bytes(
        job_id=f"literature-{uuid.uuid4()}",
        content=content,
        filename=f"drugminer_literature.{extension}",
        content_type=content_type,
        user_id=user["id"],
    )
    return {
        "artifact": {
            "id": stored.id,
            "kind": "literature_export",
            "name": stored.filename,
            "content_type": stored.content_type,
            "size": stored.size,
            "download_url": result_storage.get_download_url(stored.id),
            "expires_at": stored.expires_at,
        }
    }


class ProviderSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    limit: int = Field(10, ge=1, le=100)


class ProviderIdentifierRequest(BaseModel):
    identifier: str = Field(..., min_length=1, max_length=100)


class UniProtStructureRequest(ProviderIdentifierRequest):
    limit: int = Field(10, ge=1, le=50)


class ChEMBLActivityRequest(BaseModel):
    target_chembl_id: str = Field(..., min_length=7, max_length=40)
    standard_type: Optional[str] = Field(None, max_length=30)
    limit: int = Field(20, ge=1, le=CHEMBL_ACTIVITY_MAX_RECORDS, description="Total activity records across pages")


async def _run_provider(function, *args, **kwargs):
    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(None, lambda: function(*args, **kwargs))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=503 if exc.retryable else 502, detail=str(exc)) from exc


@router.post("/targets/uniprot/search", summary="Search normalized UniProt targets")
async def search_uniprot_api(request: ProviderSearchRequest, user: dict = Depends(get_current_user)):
    return await _run_provider(uniprot_provider.search, request.query, request.limit)


@router.post("/targets/uniprot/record", summary="Get a normalized UniProt record")
async def get_uniprot_api(request: ProviderIdentifierRequest, user: dict = Depends(get_current_user)):
    return await _run_provider(uniprot_provider.get, request.identifier)


@router.post("/structures/rcsb/entry", summary="Get normalized RCSB PDB entry metadata")
async def get_rcsb_entry_api(request: ProviderIdentifierRequest, user: dict = Depends(get_current_user)):
    return await _run_provider(rcsb_provider.entry, request.identifier)


@router.post("/structures/rcsb/by-uniprot", summary="Find RCSB PDB structures by UniProt accession")
async def get_rcsb_by_uniprot_api(request: UniProtStructureRequest, user: dict = Depends(get_current_user)):
    return await _run_provider(rcsb_provider.by_uniprot, request.identifier, request.limit)


@router.post("/bioactivity/chembl/targets", summary="Search normalized ChEMBL targets")
async def search_chembl_targets_api(request: ProviderSearchRequest, user: dict = Depends(get_current_user)):
    return await _run_provider(chembl_provider.search_targets, request.query, request.limit)


@router.post("/bioactivity/chembl/activities", summary="Get normalized ChEMBL target activities")
async def get_chembl_activities_api(request: ChEMBLActivityRequest, user: dict = Depends(get_current_user)):
    return await _run_provider(
        chembl_provider.activities,
        request.target_chembl_id,
        request.limit,
        request.standard_type,
    )


@router.post("/compounds/pubchem", summary="Resolve a normalized PubChem compound")
async def get_pubchem_compound_api(request: ProviderIdentifierRequest, user: dict = Depends(get_current_user)):
    return await _run_provider(pubchem_provider.compound, request.identifier)


@router.post("/targets/open-targets/search", summary="Search Open Targets entities")
async def search_open_targets_api(request: ProviderSearchRequest, user: dict = Depends(get_current_user)):
    return await _run_provider(open_targets_provider.search, request.query, min(request.limit, 20))


@router.post("/clinical-trials/search", summary="Search ClinicalTrials.gov studies")
async def search_clinical_trials_api(request: ProviderSearchRequest, user: dict = Depends(get_current_user)):
    return await _run_provider(clinical_trials_provider.search, request.query, min(request.limit, 25))
