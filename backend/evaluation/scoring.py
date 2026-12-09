"""Outcome-based Agent scoring with sealed-gold-safe assertion traces."""

from collections import Counter
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


IDENTIFIER_PATTERN = re.compile(
    r"\b(?:PMID:\d+|PMCID:PMC\d+|DOI:10\.\d{4,9}/[^\s\]\[),;]+|PDB:[0-9A-Za-z]{4}|UNIPROT:[A-Z0-9]+|CHEMBL:[A-Z0-9_]+|PUBCHEM:\d+|NCT:[A-Z0-9_-]+|OPENTARGETS:[A-Z0-9_-]+|EPMC:[A-Z]+:\d+)\b",
    re.IGNORECASE,
)
CITATION_MARKER_PATTERN = re.compile(
    r"\[\[([A-Za-z][A-Za-z0-9_-]*:[^\]\s]+)\]\]"
)
TOOL_VARIANTS = {
    "tools_without_skill",
    "react_skills",
    "react_tools_all",
    "react_tools_routed",
    "react_routed_skill",
}


def split_values(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").replace("|", ";").split(";") if item.strip()]


def identifiers(text: str) -> Set[str]:
    return {match.group(0).upper() for match in IDENTIFIER_PATTERN.finditer(str(text or ""))}


def marked_identifiers(text: str) -> Set[str]:
    """Return canonical source identifiers enclosed in DrugMiner citation markers."""
    marked = set()
    for match in CITATION_MARKER_PATTERN.finditer(str(text or "")):
        marked.update(identifiers(match.group(1)))
    return marked


def _returned_identifiers(metadata: Dict[str, Any]) -> Set[str]:
    values = set()
    for citation in metadata.get("citations") or []:
        citation_id = citation.get("citation_id") if isinstance(citation, dict) else None
        if citation_id:
            values.add(str(citation_id).upper())
    return values


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Resolve an RFC 6901 JSON Pointer."""
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError("JSON Pointer must start with /")
    current = document
    for raw_token in pointer[1:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            if not token.isdigit():
                raise KeyError(pointer)
            current = current[int(token)]
        elif isinstance(current, dict):
            current = current[token]
        else:
            raise KeyError(pointer)
    return current


def _contains(observed: Any, expected: Any) -> bool:
    if isinstance(observed, str):
        return str(expected).lower() in observed.lower()
    if isinstance(observed, dict):
        return expected in observed
    if isinstance(observed, (list, tuple, set)):
        return expected in observed
    return False


def _evaluate_operator(observed: Any, operator: str, expected: Any) -> bool:
    if operator == "exists":
        return bool(expected) if expected is not None else True
    if operator == "truthy":
        return bool(observed)
    if operator == "equals":
        return observed == expected
    if operator == "contains":
        return _contains(observed, expected)
    if operator == "contains_any":
        return any(_contains(observed, item) for item in split_values(expected))
    if operator == "regex":
        return bool(re.search(str(expected), str(observed), flags=re.IGNORECASE))
    if operator in {"min_length", "min_count"}:
        return len(observed) >= int(expected)
    if operator == "gte":
        return float(observed) >= float(expected)
    if operator == "lte":
        return float(observed) <= float(expected)
    raise ValueError("Unknown assertion operator: %s" % operator)


def evaluate_assertions(
    assertions: Iterable[Dict[str, Any]],
    response: str,
    metadata: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Optional[float], bool]:
    document = {"response": response, "metadata": metadata}
    results = []
    total_weight = 0.0
    passed_weight = 0.0
    required_passed = True
    for index, assertion in enumerate(assertions):
        operator = str(assertion["operator"])
        expected = assertion.get("value")
        required = bool(assertion.get("required", True))
        weight = float(assertion.get("weight") or 1)
        missing = False
        try:
            observed = resolve_pointer(document, str(assertion["path"]))
        except (KeyError, IndexError, TypeError, ValueError):
            observed = None
            missing = True
        if operator == "exists":
            passed = (not missing) == (bool(expected) if expected is not None else True)
        elif missing:
            passed = False
        else:
            try:
                passed = _evaluate_operator(observed, operator, expected)
            except (TypeError, ValueError, re.error):
                passed = False
        total_weight += weight
        if passed:
            passed_weight += weight
        if required and not passed:
            required_passed = False
        results.append({
            "assertion_index": index,
            "path": str(assertion["path"]),
            "operator": operator,
            "required": required,
            "weight": weight,
            "passed": bool(passed),
            "missing": missing,
        })
    score = passed_weight / total_weight if total_weight else None
    return results, score, required_passed


def score_agent_run(
    case: Dict[str, Any],
    response: str,
    metadata: Dict[str, Any],
    completed: bool,
    variant: str = "",
) -> Dict[str, Any]:
    expected = case.get("expected") or {}
    expected_tools = set(split_values(expected.get("tools") or case.get("expected_tools")))
    expected_ids = {
        item.upper()
        for item in split_values(
            expected.get("required_identifiers") or case.get("required_identifiers")
        )
    }
    assertions = list(expected.get("assertions") or case.get("assertions") or [])

    candidates = [str(item) for item in metadata.get("candidate_tools") or []][:8]
    traces = [item for item in metadata.get("tool_trace") or [] if isinstance(item, dict)]
    called_successfully = {
        str(item.get("tool"))
        for item in traces
        if item.get("success") and not item.get("budget_rejected")
    }
    response_ids = identifiers(response)
    returned_ids = _returned_identifiers(metadata)
    marked_ids = marked_identifiers(response)
    fabricated = sorted(response_ids - returned_ids - expected_ids)

    tool_routing_evaluated = variant in TOOL_VARIANTS
    top8_recall = (
        len(expected_tools.intersection(candidates)) / len(expected_tools)
        if expected_tools and tool_routing_evaluated
        else None
    )
    execution_recall = (
        len(expected_tools.intersection(called_successfully)) / len(expected_tools)
        if expected_tools and tool_routing_evaluated
        else None
    )
    arguments_valid = (
        all(bool(item.get("arguments_valid")) for item in traces)
        if traces and tool_routing_evaluated
        else None
    )

    resolved = len(expected_ids.intersection(response_ids | returned_ids))
    source_resolution_rate = resolved / len(expected_ids) if expected_ids else None
    linked_claim_ids = response_ids.intersection(marked_ids, returned_ids)
    factual_claim_linkage_rate = (
        len(linked_claim_ids) / len(response_ids)
        if response_ids and tool_routing_evaluated
        else None
    )
    assertion_results, assertion_score, required_assertions_passed = evaluate_assertions(
        assertions,
        response,
        metadata,
    )
    outcome_evaluated = bool(assertions)
    identifier_gate = source_resolution_rate in {None, 1.0}
    tool_gate = execution_recall in {None, 1.0}
    task_success = None
    if outcome_evaluated:
        task_success = bool(
            completed
            and required_assertions_passed
            and identifier_gate
            and tool_gate
            and not fabricated
        )

    return {
        "completed": bool(completed),
        "outcome_evaluated": outcome_evaluated,
        "task_success": task_success,
        "assertion_score": assertion_score,
        "required_assertions_passed": required_assertions_passed,
        "assertion_results": assertion_results,
        "tool_routing_evaluated": tool_routing_evaluated,
        "top8_tool_recall": top8_recall,
        "tool_execution_recall": execution_recall,
        "tool_selection_valid": tool_gate if tool_routing_evaluated else None,
        "arguments_valid": arguments_valid,
        "required_identifiers_total": len(expected_ids),
        "required_identifiers_resolved": resolved,
        "source_resolution_rate": source_resolution_rate,
        "fabricated_identifiers": fabricated,
        "fabricated_identifier_count": len(fabricated),
        "factual_claim_identifiers_total": len(response_ids),
        "factual_claim_identifiers_linked": len(linked_claim_ids),
        "factual_claim_linkage_rate": factual_claim_linkage_rate,
        "expert_hypothesis_score": None,
    }


def _metric(row: Dict[str, Any], key: str) -> Any:
    metrics = row.get("metrics")
    if isinstance(metrics, dict) and key in metrics:
        return metrics.get(key)
    return row.get(key)


def aggregate(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    items = list(rows)

    def mean(key: str):
        values = [
            float(_metric(item, key))
            for item in items
            if _metric(item, key) is not None
        ]
        return sum(values) / len(values) if values else None

    linkage_items = [
        item
        for item in items
        if _metric(item, "factual_claim_linkage_rate") is not None
    ]
    linked_claim_ids = sum(
        int(_metric(item, "factual_claim_identifiers_linked") or 0)
        for item in linkage_items
    )
    total_claim_ids = sum(
        int(_metric(item, "factual_claim_identifiers_total") or 0)
        for item in linkage_items
    )
    failed_items = [
        item
        for item in items
        if item.get("status") == "failed"
        or _metric(item, "completed") is False
    ]
    failure_taxonomy = Counter()
    for item in failed_items:
        failure_type = _metric(item, "failure_type")
        if not failure_type:
            failure_type = str(item.get("error") or "").split(":", 1)[0].strip()
        failure_taxonomy[failure_type or "incomplete_result"] += 1

    total_ids = sum(
        int(_metric(item, "required_identifiers_total") or 0)
        for item in items
    )
    resolved_ids = sum(
        int(_metric(item, "required_identifiers_resolved") or 0)
        for item in items
    )
    return {
        "n": len(items),
        "scored_n": sum(
            1
            for item in items
            if _metric(item, "task_success") is not None
        ),
        "task_success_rate": mean("task_success"),
        "assertion_score": mean("assertion_score"),
        "top8_tool_recall": mean("top8_tool_recall"),
        "tool_execution_recall": mean("tool_execution_recall"),
        "argument_validity_rate": mean("arguments_valid"),
        "source_resolution_rate": (
            resolved_ids / total_ids
            if total_ids
            else None
        ),
        "factual_claim_linkage_rate": (
            linked_claim_ids / total_claim_ids
            if total_claim_ids
            else None
        ),
        "fabricated_identifier_count": sum(
            int(_metric(item, "fabricated_identifier_count") or 0)
            for item in items
        ),
        "mean_wall_seconds": mean("wall_seconds"),
        "mean_tokens": mean("tokens"),
        "mean_cost_usd": mean("cost_usd"),
        "failures": len(failed_items),
        "failure_taxonomy": dict(sorted(failure_taxonomy.items())),
    }
