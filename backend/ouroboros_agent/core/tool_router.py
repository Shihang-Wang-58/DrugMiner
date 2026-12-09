"""Deterministic, bilingual shortlist selection for Agent tools."""

from typing import Iterable, List, Optional, Sequence, Set

from ouroboros_agent.core.tooling import ToolSpec, list_tool_specs
from ouroboros_agent.tools.registry import register_all_tools


def _document(spec: ToolSpec) -> str:
    return " ".join(
        [spec.name.replace("_", " "), spec.description, " ".join(sorted(spec.tags))]
    )


def route_tool_specs(
    query: str,
    *,
    allowed_tools: Optional[Iterable[str]] = None,
    required_tags: Optional[Iterable[str]] = None,
    top_k: int = 8,
) -> List[ToolSpec]:
    """Return a reproducible top-k shortlist without requiring a vector database."""
    register_all_tools()
    allowed: Optional[Set[str]] = set(allowed_tools) if allowed_tools is not None else None
    tags = set(required_tags or [])
    candidates = [
        spec
        for spec in list_tool_specs()
        if (allowed is None or spec.name in allowed) and (not tags or spec.tags & tags)
    ]
    if len(candidates) <= top_k:
        return candidates

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [_document(spec) for spec in candidates] + [str(query or "")]
        matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True).fit_transform(corpus)
        scores = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
    except Exception:
        query_tokens = set(str(query or "").lower().replace("_", " ").split())
        scores = [
            float(len(query_tokens & set(_document(spec).lower().split())))
            for spec in candidates
        ]

    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: (-float(item[1]), item[0].name),
    )
    return [spec for spec, _ in ranked[: max(1, min(int(top_k), 20))]]


def routed_openai_tools(
    query: str,
    *,
    allowed_tools: Optional[Sequence[str]] = None,
    top_k: int = 8,
):
    return [
        spec.as_openai_tool()
        for spec in route_tool_specs(query, allowed_tools=allowed_tools, top_k=top_k)
    ]

