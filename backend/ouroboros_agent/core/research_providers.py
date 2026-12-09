"""Cached, normalized provider clients for target and compound evidence."""

import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ouroboros_agent.core.auth_storage import BEIJING_TZ, get_connection, json_dumps, json_loads


CHEMBL_ACTIVITY_MAX_RECORDS = 10_000
CHEMBL_ACTIVITY_PAGE_SIZE = 500
RETRYABLE_HTTP_STATUSES = (429, 500, 502, 503, 504)


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, retry_notice: Optional[str] = None):
        super().__init__(message)
        self.retry_notice = retry_notice

    @property
    def retryable(self) -> bool:
        return self.retry_notice is not None


class CachedProvider:
    provider = "unknown"
    base_url = ""

    def __init__(self, *, timeout: Optional[float] = None, max_retries: int = 2):
        self.timeout = timeout if timeout is not None else float(os.getenv("RESEARCH_PROVIDER_TIMEOUT_SECONDS", "20"))
        self.min_interval = float(os.getenv("RESEARCH_PROVIDER_MIN_INTERVAL_SECONDS", "0.15"))
        self._rate_lock = threading.Lock()
        self._last_request_at = 0.0
        self.session = requests.Session()
        retry = Retry(
            total=max_retries,
            connect=max_retries,
            read=max_retries,
            backoff_factor=0.5,
            status_forcelist=RETRYABLE_HTTP_STATUSES,
            allowed_methods=frozenset({"GET", "POST"}),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8))
        self.session.headers.update({"Accept": "application/json", "User-Agent": "DrugMiner/0.1 evidence-workflow"})

    def _key(self, operation: str, payload: Dict[str, Any]) -> str:
        raw = json.dumps([self.provider, operation, payload], sort_keys=True, ensure_ascii=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, operation: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        key = self._key(operation, payload)
        now = datetime.now(BEIJING_TZ).isoformat()
        with get_connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM external_cache WHERE cache_key = ? AND expires_at > ?",
                (key, now),
            ).fetchone()
        if not row:
            return None
        value = json_loads(row["payload_json"], None)
        if isinstance(value, dict):
            value = dict(value)
            value.setdefault("provenance", {})["cache_hit"] = True
        return value

    def _cache_set(self, operation: str, payload: Dict[str, Any], value: Dict[str, Any], ttl_minutes: int) -> None:
        key = self._key(operation, payload)
        now = datetime.now(BEIJING_TZ)
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO external_cache (cache_key, provider, payload_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    provider=excluded.provider, payload_json=excluded.payload_json,
                    created_at=excluded.created_at, expires_at=excluded.expires_at
                """,
                (key, self.provider, json_dumps(value), now.isoformat(), (now + timedelta(minutes=ttl_minutes)).isoformat()),
            )

    def _request(
        self,
        operation: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
        ttl_minutes: int = 60,
        method: str = "GET",
    ) -> Dict[str, Any]:
        cache_payload = {"path": path, "params": params or {}, "body": body or {}, "method": method}
        cached = self._cache_get(operation, cache_payload)
        if cached is not None:
            return cached
        with self._rate_lock:
            wait = self.min_interval - (time.monotonic() - self._last_request_at)
            if wait > 0:
                time.sleep(wait)
            self._last_request_at = time.monotonic()
        url = path if path.startswith("https://") else "%s/%s" % (self.base_url.rstrip("/"), path.lstrip("/"))
        try:
            response = self.session.request(method, url, params=params, json=body, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
        except requests.HTTPError as exc:
            status = exc.response.status_code
            message = f"{self.provider} 外部接口返回 HTTP {status}。"
            if status in RETRYABLE_HTTP_STATUSES:
                notice = message + "服务暂时异常或限流，稍后可以重试。"
                raise ProviderError(notice, retry_notice=notice) from exc
            raise ProviderError(message) from exc
        except requests.exceptions.SSLError as exc:
            raise ProviderError(f"{self.provider} TLS 证书校验失败。") from exc
        except (requests.Timeout, requests.ConnectionError) as exc:
            notice = f"访问 {self.provider} 时出现网络超时或连接异常，稍后可以重试。"
            raise ProviderError(notice, retry_notice=notice) from exc
        except (requests.RequestException, ValueError) as exc:
            raise ProviderError(f"{self.provider} 请求失败或返回了无法解析的数据。") from exc
        result = {
            "data": data,
            "provenance": {
                "provider": self.provider,
                "retrieved_at": datetime.now(BEIJING_TZ).isoformat(),
                "source_url": response.url,
                "cache_hit": False,
            },
        }
        self._cache_set(operation, cache_payload, result, ttl_minutes)
        return result

    @staticmethod
    def _limit(value: int, maximum: int = 20) -> int:
        return max(1, min(int(value), maximum))


class UniProtProvider(CachedProvider):
    provider = "UniProt"
    base_url = "https://rest.uniprot.org"
    fields = "accession,id,reviewed,protein_name,gene_names,organism_name,length,cc_function,xref_pdb,sequence"

    @staticmethod
    def _normalize(item: Dict[str, Any]) -> Dict[str, Any]:
        description = item.get("proteinDescription") or {}
        recommended = (description.get("recommendedName") or {}).get("fullName") or {}
        genes = []
        for gene in item.get("genes") or []:
            value = (gene.get("geneName") or {}).get("value")
            if value:
                genes.append(value)
        pdb_ids = []
        for crossref in item.get("uniProtKBCrossReferences") or []:
            if crossref.get("database") == "PDB" and crossref.get("id"):
                pdb_ids.append(crossref["id"])
        sequence = item.get("sequence") or {}
        return {
            "accession": item.get("primaryAccession"),
            "entry_name": item.get("uniProtkbId"),
            "reviewed": "reviewed" in str(item.get("entryType") or "").lower() and "unreviewed" not in str(item.get("entryType") or "").lower(),

            "protein_name": recommended.get("value"),
            "genes": genes,
            "organism": (item.get("organism") or {}).get("scientificName"),
            "length": sequence.get("length"),
            "sequence": sequence.get("value"),
            "pdb_ids": sorted(set(pdb_ids)),
            "url": "https://www.uniprot.org/uniprotkb/%s" % item.get("primaryAccession"),
        }

    def search(self, query: str, limit: int = 10) -> Dict[str, Any]:
        query = " ".join(str(query or "").split())
        if not query or len(query) > 300:
            raise ValueError("UniProt query must be 1-300 characters")
        limit = self._limit(limit)
        fetch_size = max(20, limit)
        raw = self._request("search", "uniprotkb/search", params={"query": query, "format": "json", "size": fetch_size, "fields": self.fields}, ttl_minutes=60)
        records = [self._normalize(item) for item in (raw["data"].get("results") or [])]
        simple_query = query.upper() if re.fullmatch(r"[A-Za-z0-9_-]+", query) else ""
        records.sort(key=lambda record: (
            0 if simple_query and simple_query in {str(gene).upper() for gene in record.get("genes") or []} else 1,
            0 if record.get("reviewed") else 1,
            0 if record.get("organism") == "Homo sapiens" else 1,
            record.get("accession") or "",
        ))
        records = records[:limit]
        return {"provider": self.provider, "query": query, "returned": len(records), "records": records, "provenance": raw["provenance"]}

    def get(self, accession: str) -> Dict[str, Any]:
        accession = re.sub(r"[^A-Za-z0-9_-]", "", str(accession or "").upper())
        if not accession:
            raise ValueError("UniProt accession is required")
        raw = self._request("record", "uniprotkb/%s.json" % accession, ttl_minutes=1440)
        return {"provider": self.provider, "record": self._normalize(raw["data"]), "provenance": raw["provenance"]}


class RCSBProvider(CachedProvider):
    provider = "RCSB PDB"
    base_url = "https://data.rcsb.org/rest/v1/core"

    def entry(self, pdb_id: str) -> Dict[str, Any]:
        pdb_id = re.sub(r"[^A-Za-z0-9]", "", str(pdb_id or "").upper())
        if len(pdb_id) != 4:
            raise ValueError("PDB ID must contain four alphanumeric characters")
        raw = self._request("entry", "entry/%s" % pdb_id, ttl_minutes=1440)
        item = raw["data"]
        info = item.get("rcsb_entry_info") or {}
        record = {
            "pdb_id": pdb_id,
            "title": (item.get("struct") or {}).get("title"),
            "experimental_methods": [entry.get("method") for entry in item.get("exptl") or [] if entry.get("method")],
            "resolution_angstrom": (info.get("resolution_combined") or [None])[0],
            "polymer_entity_count": info.get("polymer_entity_count"),
            "nonpolymer_entity_count": info.get("nonpolymer_entity_count"),
            "deposit_date": (item.get("rcsb_accession_info") or {}).get("deposit_date"),
            "release_date": (item.get("rcsb_accession_info") or {}).get("initial_release_date"),
            "url": "https://www.rcsb.org/structure/%s" % pdb_id,
            "download_url": "https://files.rcsb.org/download/%s.pdb" % pdb_id,
        }
        return {"provider": self.provider, "record": record, "provenance": raw["provenance"]}

    def by_uniprot(self, accession: str, limit: int = 10) -> Dict[str, Any]:
        accession = re.sub(r"[^A-Za-z0-9_-]", "", str(accession or "").upper())
        if not accession:
            raise ValueError("UniProt accession is required")
        limit = self._limit(limit, 50)
        body = {
            "query": {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                    "operator": "exact_match",
                    "value": accession,
                },
            },
            "return_type": "polymer_entity",
            "request_options": {"paginate": {"start": 0, "rows": limit}},
        }
        raw = self._request(
            "by_uniprot",
            "https://search.rcsb.org/rcsbsearch/v2/query",
            body=body,
            method="POST",
            ttl_minutes=1440,
        )
        identifiers = [item.get("identifier") for item in (raw["data"].get("result_set") or []) if item.get("identifier")]
        pdb_ids = sorted(set(identifier.split("_", 1)[0] for identifier in identifiers))
        records = [{"pdb_id": pdb_id, "url": "https://www.rcsb.org/structure/%s" % pdb_id} for pdb_id in pdb_ids]
        return {"provider": self.provider, "uniprot_accession": accession, "returned": len(records), "records": records, "provenance": raw["provenance"]}


class ChEMBLProvider(CachedProvider):
    provider = "ChEMBL"
    base_url = "https://www.ebi.ac.uk/chembl/api/data"

    def __init__(self):
        super().__init__(
            timeout=float(os.getenv("CHEMBL_TIMEOUT_SECONDS", "45")),
            max_retries=int(os.getenv("CHEMBL_MAX_RETRIES", "3")),
        )

    def search_targets(self, query: str, limit: int = 10) -> Dict[str, Any]:
        query = " ".join(str(query or "").split())
        if not query or len(query) > 200:
            raise ValueError("ChEMBL target query must be 1-200 characters")
        limit = self._limit(limit)
        raw = self._request("target_search", "target/search.json", params={"q": query, "limit": max(20, limit)}, ttl_minutes=60)
        records = []
        for item in raw["data"].get("targets") or []:
            components = item.get("target_components") or []
            accessions = [component.get("accession") for component in components if component.get("accession")]
            synonyms = []
            for component in components:
                for synonym in component.get("target_component_synonyms") or []:
                    value = synonym.get("component_synonym")
                    if value:
                        synonyms.append(value)

            records.append({
                "target_chembl_id": item.get("target_chembl_id"),
                "name": item.get("pref_name"),
                "target_type": item.get("target_type"),
                "organism": item.get("organism"),
                "accessions": accessions,
                "synonyms": sorted(set(synonyms)),

                "url": "https://www.ebi.ac.uk/chembl/explore/target/%s" % item.get("target_chembl_id"),
            })
        records.sort(key=lambda record: (
            0 if query.lower() in {str(value).lower() for value in record.get("synonyms") or []} else 1,
            0 if record.get("target_type") == "SINGLE PROTEIN" else 1,
            0 if record.get("organism") == "Homo sapiens" else 1,
            0 if str(record.get("name") or "").lower() == query.lower() else 1,
            record.get("target_chembl_id") or "",
        ))
        records = records[:limit]
        return {"provider": self.provider, "query": query, "returned": len(records), "records": records, "provenance": raw["provenance"]}

    def activities(self, target_chembl_id: str, limit: int = 20, standard_type: Optional[str] = None) -> Dict[str, Any]:
        identifier = re.sub(r"[^A-Za-z0-9_]", "", str(target_chembl_id or "").upper())
        if not identifier.startswith("CHEMBL"):
            raise ValueError("A target CHEMBL identifier is required")
        limit = self._limit(limit, CHEMBL_ACTIVITY_MAX_RECORDS)
        query = {"target_chembl_id": identifier}
        if standard_type:
            query["standard_type__iexact"] = str(standard_type)[:30]
        activities = []
        page_provenance = []
        retry_notice = None
        while len(activities) < limit:
            remaining = limit - len(activities)
            params = {
                **query,
                "order_by": "activity_id",
                "limit": min(remaining, CHEMBL_ACTIVITY_PAGE_SIZE),
                "offset": len(activities),
            }
            try:
                raw = self._request("activities", "activity.json", params=params, ttl_minutes=60)
            except ProviderError as exc:
                if not exc.retryable or not activities:
                    raise
                retry_notice = (
                    f"{exc.retry_notice} 已保留前 {len(page_provenance)} 页、"
                    f"共 {len(activities)} 条记录，本次检索结果不完整。"
                )
                break
            page_provenance.append(raw["provenance"])
            page_meta = raw["data"].get("page_meta") or {}
            page = raw["data"].get("activities") or []
            has_more = bool(page_meta.get("next")) or len(page) > remaining
            if has_more and not page:
                raise ProviderError("ChEMBL returned an empty activity page before the end of the results")
            activities.extend(page[:remaining])
            if not has_more:
                break
        records = []
        warnings = set()
        if retry_notice:
            warnings.add(retry_notice)
        factors = {"NM": 1.0, "UM": 1000.0, "MM": 1000000.0, "M": 1000000000.0}
        for item in activities:
            units = str(item.get("standard_units") or "").replace("µ", "U").upper()
            value = item.get("standard_value")
            value_nm = None
            try:
                if units in factors:
                    value_nm = float(value) * factors[units]
                elif value is not None:
                    warnings.add("Some activity units could not be normalized to nM")
            except (TypeError, ValueError):
                warnings.add("Some activity values were not numeric")
            records.append({
                "activity_id": item.get("activity_id"),
                "molecule_chembl_id": item.get("molecule_chembl_id"),
                "canonical_smiles": item.get("canonical_smiles"),
                "target_chembl_id": item.get("target_chembl_id"),
                "target_organism": item.get("target_organism"),
                "assay_chembl_id": item.get("assay_chembl_id"),
                "assay_type": item.get("assay_type"),
                "document_chembl_id": item.get("document_chembl_id"),
                "standard_type": item.get("standard_type"),
                "standard_relation": item.get("standard_relation"),
                "standard_value": value,
                "standard_units": item.get("standard_units"),
                "standard_value_nm": value_nm,
                "pchembl_value": item.get("pchembl_value"),
                "data_validity_comment": item.get("data_validity_comment"),
            })
        return {
            **({"status": "partial", "retryable": True, "retry_notice": retry_notice} if retry_notice else {}),
            "provider": self.provider,
            "target_chembl_id": identifier,
            "returned": len(records),
            "records": records,
            "warnings": sorted(warnings),
            "pagination": {
                "requested_limit": limit,
                "pages_retrieved": len(page_provenance),
                "total_available": page_meta.get("total_count"),
                "has_more": has_more,
            },
            "provenance": page_provenance[0],
        }


class BindingDBProvider(CachedProvider):
    provider = "BindingDB"
    base_url = "https://www.bindingdb.org/rest"
    affinity_cutoff_nm = 1_000_000

    def activities(self, accession: str) -> Dict[str, Any]:
        accession = accession.strip().upper()
        if not re.fullmatch(r"[A-Z][A-Z0-9]{5,9}", accession):
            raise ValueError("A UniProt accession is required")
        raw = self._request(
            "activities", "getLigandsByUniprots",
            params={
                "uniprot": accession,
                "cutoff": self.affinity_cutoff_nm,
                "response": "application/json",
            },
            ttl_minutes=60,
        )
        try:
            records = raw["data"]["getLindsByUniprotsResponse"]["affinities"]
        except (KeyError, TypeError) as exc:
            raise ProviderError("BindingDB returned an unexpected activity response") from exc
        if not isinstance(records, list):
            raise ProviderError("BindingDB returned an unexpected activity list")
        return {
            "records": records,
            "provenance": {**raw["provenance"], "affinity_cutoff_nm": self.affinity_cutoff_nm},
        }


class PubChemProvider(CachedProvider):
    provider = "PubChem"
    base_url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    properties = "CanonicalSMILES,ConnectivitySMILES,IsomericSMILES,MolecularFormula,MolecularWeight,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount,RotatableBondCount,InChIKey"

    def compound(self, query: str) -> Dict[str, Any]:
        query = " ".join(str(query or "").split())
        if not query or len(query) > 300:
            raise ValueError("PubChem query must be 1-300 characters")
        namespace = "cid" if query.isdigit() else "name"
        raw = self._request("compound", "compound/%s/%s/property/%s/JSON" % (namespace, quote(query, safe=""), self.properties), ttl_minutes=1440)
        records = []
        for item in ((raw["data"].get("PropertyTable") or {}).get("Properties") or []):
            cid = item.get("CID")
            records.append({
                "cid": cid,
                "canonical_smiles": item.get("ConnectivitySMILES") or item.get("CanonicalSMILES"),
                "isomeric_smiles": item.get("IsomericSMILES"),
                "molecular_formula": item.get("MolecularFormula"),
                "molecular_weight": item.get("MolecularWeight"),
                "xlogp": item.get("XLogP"),
                "tpsa": item.get("TPSA"),
                "hbond_donors": item.get("HBondDonorCount"),
                "hbond_acceptors": item.get("HBondAcceptorCount"),
                "rotatable_bonds": item.get("RotatableBondCount"),
                "inchikey": item.get("InChIKey"),
                "url": "https://pubchem.ncbi.nlm.nih.gov/compound/%s" % cid,
            })
        return {"provider": self.provider, "query": query, "returned": len(records), "records": records, "provenance": raw["provenance"]}


class OpenTargetsProvider(CachedProvider):
    provider = "Open Targets"
    base_url = "https://api.platform.opentargets.org/api/v4"

    def search(self, query: str, limit: int = 10) -> Dict[str, Any]:
        query = " ".join(str(query or "").split())
        if not query or len(query) > 200:
            raise ValueError("Open Targets query must be 1-200 characters")
        limit = self._limit(limit)
        graphql = """
        query DrugMinerSearch($queryString: String!) {
          search(queryString: $queryString) {
            total
            hits { id entity name description }
          }
        }
        """
        raw = self._request(
            "search",
            "graphql",
            method="POST",
            body={"query": graphql, "variables": {"queryString": query}},
            ttl_minutes=60,
        )
        payload = raw["data"]
        if payload.get("errors"):
            raise ProviderError("Open Targets GraphQL error: %s" % payload["errors"][0].get("message", "unknown error"))
        search = (payload.get("data") or {}).get("search") or {}
        records = []
        for item in (search.get("hits") or [])[:limit]:
            identifier = item.get("id")
            entity = item.get("entity")
            records.append(
                {
                    "id": identifier,
                    "entity": entity,
                    "name": item.get("name"),
                    "description": item.get("description"),
                    "url": "https://platform.opentargets.org/%s/%s" % (entity, identifier),
                }
            )
        return {
            "provider": self.provider,
            "query": query,
            "total": search.get("total"),
            "returned": len(records),
            "records": records,
            "provenance": raw["provenance"],
        }


class ClinicalTrialsProvider(CachedProvider):
    provider = "ClinicalTrials.gov"
    base_url = "https://clinicaltrials.gov/api/v2"

    def search(self, query: str, limit: int = 10) -> Dict[str, Any]:
        query = " ".join(str(query or "").split())
        if not query or len(query) > 300:
            raise ValueError("ClinicalTrials.gov query must be 1-300 characters")
        limit = self._limit(limit, 25)
        raw = self._request(
            "search",
            "studies",
            params={"query.term": query, "pageSize": limit, "format": "json"},
            ttl_minutes=60,
        )
        records = []
        for item in raw["data"].get("studies") or []:
            protocol = item.get("protocolSection") or {}
            identification = protocol.get("identificationModule") or {}
            status = protocol.get("statusModule") or {}
            design = protocol.get("designModule") or {}
            conditions = protocol.get("conditionsModule") or {}
            interventions = protocol.get("armsInterventionsModule") or {}
            nct_id = identification.get("nctId")
            records.append(
                {
                    "nct_id": nct_id,
                    "title": identification.get("briefTitle") or identification.get("officialTitle"),
                    "overall_status": status.get("overallStatus"),
                    "study_type": design.get("studyType"),
                    "phases": design.get("phases") or [],
                    "conditions": conditions.get("conditions") or [],
                    "interventions": [
                        entry.get("name")
                        for entry in interventions.get("interventions") or []
                        if entry.get("name")
                    ],
                    "last_update": (status.get("lastUpdatePostDateStruct") or {}).get("date"),
                    "url": "https://clinicaltrials.gov/study/%s" % nct_id,
                }
            )
        return {
            "provider": self.provider,
            "query": query,
            "returned": len(records),
            "records": records,
            "provenance": raw["provenance"],
        }


uniprot_provider = UniProtProvider()
rcsb_provider = RCSBProvider()
chembl_provider = ChEMBLProvider()
pubchem_provider = PubChemProvider()
open_targets_provider = OpenTargetsProvider()
clinical_trials_provider = ClinicalTrialsProvider()
