"""Evidence-oriented literature retrieval backed by Europe PMC."""

import hashlib
import html
import json
import logging
import re
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ouroboros_agent.core.auth_storage import BEIJING_TZ, get_connection, json_dumps, json_loads


logger = logging.getLogger(__name__)


class LiteratureError(RuntimeError):
    pass


class LiteratureService:
    BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"

    def __init__(self):
        self.timeout = float(__import__("os").getenv("LITERATURE_TIMEOUT_SECONDS", "20"))
        self.session = requests.Session()
        retry = Retry(
            total=2,
            connect=2,
            read=2,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8))
        self.session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "DrugMiner/0.1 literature-research",
            }
        )
        self._rate_lock = threading.Lock()
        self._last_request_at = 0.0
        self.min_interval = float(__import__("os").getenv("LITERATURE_MIN_INTERVAL_SECONDS", "0.1"))

    @staticmethod
    def _cache_key(operation: str, payload: Dict[str, Any]) -> str:
        raw = json.dumps([operation, payload], sort_keys=True, ensure_ascii=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, operation: str, payload: Dict[str, Any]) -> Optional[Any]:
        key = self._cache_key(operation, payload)
        now = datetime.now(BEIJING_TZ).isoformat()
        with get_connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM external_cache WHERE cache_key = ? AND expires_at > ?",
                (key, now),
            ).fetchone()
        return json_loads(row["payload_json"], None) if row else None

    def _cache_set(self, operation: str, payload: Dict[str, Any], value: Any, ttl_minutes: int) -> None:
        key = self._cache_key(operation, payload)
        now = datetime.now(BEIJING_TZ)
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO external_cache (
                    cache_key, provider, payload_json, created_at, expires_at
                ) VALUES (?, 'europe_pmc', ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (
                    key,
                    json_dumps(value),
                    now.isoformat(),
                    (now + timedelta(minutes=ttl_minutes)).isoformat(),
                ),
            )

    def _get_json(self, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._rate_lock:
            wait = self.min_interval - (time.monotonic() - self._last_request_at)
            if wait > 0:
                time.sleep(wait)
            self._last_request_at = time.monotonic()
        try:
            response = self.session.get(
                f"{self.BASE_URL}/{path.lstrip('/')}",
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise LiteratureError("Europe PMC returned an unexpected response")
            return data
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Europe PMC request failed: %s", exc)
            raise LiteratureError(f"Europe PMC request failed: {exc}") from exc

    @staticmethod
    def _clean_text(value: Any, limit: int = 5000) -> str:
        text = html.unescape(str(value or ""))
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:limit]

    @staticmethod
    def _as_bool(value: Any) -> bool:
        return str(value or "").strip().lower() in {"y", "yes", "true", "1"}

    def _normalize(self, item: Dict[str, Any]) -> Dict[str, Any]:
        pmid = str(item.get("pmid") or "").strip() or None
        pmcid = str(item.get("pmcid") or "").strip() or None
        doi = str(item.get("doi") or "").strip() or None
        source = str(item.get("source") or ("MED" if pmid else "PMC" if pmcid else "")).strip()
        source_id = str(item.get("id") or pmid or pmcid or doi or "").strip()
        if pmid:
            citation_id = f"PMID:{pmid}"
        elif doi:
            citation_id = f"DOI:{doi}"
        elif pmcid:
            citation_id = f"PMCID:{pmcid}"
        else:
            citation_id = f"EPMC:{source}:{source_id}"
        if pmcid:
            url = f"https://europepmc.org/article/PMC/{pmcid}"
        elif pmid:
            url = f"https://europepmc.org/article/MED/{pmid}"
        elif doi:
            url = f"https://doi.org/{doi}"
        else:
            url = f"https://europepmc.org/article/{source}/{source_id}"

        full_text_urls = []
        for entry in ((item.get("fullTextUrlList") or {}).get("fullTextUrl") or []):
            if isinstance(entry, dict) and entry.get("url"):
                full_text_urls.append(
                    {
                        "url": entry["url"],
                        "availability": entry.get("availability"),
                        "document_style": entry.get("documentStyle"),
                    }
                )
        publication_types = (item.get("pubTypeList") or {}).get("pubType") or item.get("publicationType") or []
        if isinstance(publication_types, str):
            publication_types = [publication_types]

        return {
            "citation_id": citation_id,
            "source": "Europe PMC",
            "source_collection": source,
            "source_id": source_id,
            "title": self._clean_text(item.get("title"), 1000),
            "authors": self._clean_text(item.get("authorString"), 1000),
            "journal": self._clean_text(item.get("journalTitle"), 500),
            "year": str(item.get("pubYear") or "") or None,
            "publication_date": item.get("firstPublicationDate") or (item.get("journalInfo") or {}).get("printPublicationDate"),
            "abstract": self._clean_text(item.get("abstractText"), 5000),
            "pmid": pmid,
            "pmcid": pmcid,
            "doi": doi,
            "url": url,
            "open_access": self._as_bool(item.get("isOpenAccess")),
            "cited_by_count": int(item.get("citedByCount") or 0),
            "publication_types": publication_types,
            "full_text_urls": full_text_urls,
        }

    @staticmethod
    def _validate_limit(limit: int) -> int:
        return max(1, min(int(limit), 20))

    def search(
        self,
        query: str,
        from_year: Optional[int] = None,
        to_year: Optional[int] = None,
        sort: str = "relevance",
        open_access: bool = False,
        article_type: Optional[str] = None,
        limit: int = 10,
    ) -> Dict[str, Any]:
        clean_query = " ".join(str(query or "").split())
        if not clean_query:
            raise ValueError("Literature query is required")
        if len(clean_query) > 500:
            raise ValueError("Literature query must be 500 characters or fewer")
        limit = self._validate_limit(limit)
        clauses = [f"({clean_query})"]
        if from_year or to_year:
            start = int(from_year or 1800)
            end = int(to_year or datetime.now(BEIJING_TZ).year)
            if start > end:
                raise ValueError("from_year cannot be greater than to_year")
            clauses.append(f"FIRST_PDATE:[{start}-01-01 TO {end}-12-31]")
        if open_access:
            clauses.append("OPEN_ACCESS:Y")
        if article_type:
            safe_type = re.sub(r"[^A-Za-z0-9 _-]+", "", article_type)[:80]
            if safe_type:
                clauses.append(f'PUB_TYPE:"{safe_type}"')
        sort_key = str(sort or "relevance").lower()
        if sort_key == "date":
            clauses.append("sort_date:y")
        elif sort_key == "citations":
            clauses.append("sort_cited:y")
        elif sort_key != "relevance":
            raise ValueError("sort must be relevance, date, or citations")

        payload = {
            "query": clean_query,
            "from_year": from_year,
            "to_year": to_year,
            "sort": sort_key,
            "open_access": bool(open_access),
            "article_type": article_type,
            "limit": limit,
        }
        cached = self._cache_get("search", payload)
        if cached is not None:
            return cached
        data = self._get_json(
            "search",
            {
                "query": " AND ".join(clauses),
                "format": "json",
                "resultType": "core",
                "pageSize": limit,
            },
        )
        result_list = data.get("resultList") or {}
        records = [self._normalize(item) for item in result_list.get("result") or []]
        result = {
            "provider": "Europe PMC",
            "query": clean_query,
            "hit_count": int(data.get("hitCount") or len(records)),
            "returned": len(records),
            "records": records,
        }
        self._cache_set("search", payload, result, ttl_minutes=15)
        return result

    @staticmethod
    def _identifier_query(identifier: str) -> str:
        clean = " ".join(str(identifier or "").split())
        if not clean or len(clean) > 300:
            raise ValueError("A valid PMID, PMCID, or DOI is required")
        upper = clean.upper()
        if upper.startswith("PMID:"):
            clean = clean.split(":", 1)[1].strip()
            return f"EXT_ID:{clean} AND SRC:MED"
        if upper.startswith("PMCID:"):
            clean = clean.split(":", 1)[1].strip()
            return f"EXT_ID:{clean} AND SRC:PMC"
        if upper.startswith("DOI:"):
            clean = clean.split(":", 1)[1].strip()
            return f'DOI:"{clean}"'
        if upper.startswith("PMC"):
            return f"EXT_ID:{clean} AND SRC:PMC"
        if clean.isdigit():
            return f"EXT_ID:{clean} AND SRC:MED"
        return f'DOI:"{clean}"'

    def get_article(self, identifier: str) -> Dict[str, Any]:
        payload = {"identifier": identifier}
        cached = self._cache_get("article", payload)
        if cached is not None:
            return cached
        data = self._get_json(
            "search",
            {
                "query": self._identifier_query(identifier),
                "format": "json",
                "resultType": "core",
                "pageSize": 1,
            },
        )
        records = (data.get("resultList") or {}).get("result") or []
        if not records:
            raise LiteratureError(f"Article not found: {identifier}")
        result = self._normalize(records[0])
        self._cache_set("article", payload, result, ttl_minutes=1440)
        return result

    def related(self, identifier: str, relation: str, limit: int = 10) -> Dict[str, Any]:
        relation = str(relation or "").lower()
        if relation not in {"citations", "references"}:
            raise ValueError("relation must be citations or references")
        limit = self._validate_limit(limit)
        payload = {"identifier": identifier, "relation": relation, "limit": limit}
        cached = self._cache_get("related", payload)
        if cached is not None:
            return cached
        article = self.get_article(identifier)
        source = article["source_collection"]
        source_id = article["source_id"]
        data = self._get_json(
            f"{source}/{source_id}/{relation}",
            {"format": "json", "pageSize": limit},
        )
        list_key = "citationList" if relation == "citations" else "referenceList"
        item_key = "citation" if relation == "citations" else "reference"
        items = (data.get(list_key) or {}).get(item_key) or []
        records = [self._normalize(item) for item in items[:limit]]
        result = {
            "provider": "Europe PMC",
            "relation": relation,
            "article": article,
            "returned": len(records),
            "records": records,
        }
        self._cache_set("related", payload, result, ttl_minutes=60)
        return result


literature_service = LiteratureService()

