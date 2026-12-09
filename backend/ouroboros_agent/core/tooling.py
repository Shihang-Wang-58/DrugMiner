"""Canonical specifications, validation, and structured results for Agent tools."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

from jsonschema import Draft202012Validator


@dataclass(frozen=True)
class ExecutionContext:
    user_id: Optional[str] = None
    conversation_id: Optional[str] = None
    job_id: Optional[str] = None
    is_admin: bool = False
    attachment_ids: tuple = ()


@dataclass
class ToolResult:
    data: Any
    citations: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    ok: bool = True

    def to_dict(self) -> Dict[str, Any]:
        if isinstance(self.data, dict):
            payload = dict(self.data)
        else:
            payload = {"result": self.data}
        payload["_meta"] = {
            "ok": self.ok,
            "citations": self.citations,
            "artifacts": self.artifacts,
            "warnings": self.warnings,
        }
        return payload


ToolHandler = Callable[[Dict[str, Any], ExecutionContext], Any]
AvailabilityCheck = Callable[[], bool]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: ToolHandler
    tags: Set[str] = field(default_factory=set)
    availability_check: Optional[AvailabilityCheck] = None
    version: str = "1.0"
    output_schema: Dict[str, Any] = field(default_factory=lambda: {"type": "object"})
    execution_class: str = "inline"
    timeout_seconds: int = 60
    cost_class: str = "low"
    side_effects: str = "none"
    provenance_required: bool = False
    license: str = "project"
    risk_level: str = "low"

    def is_available(self) -> bool:
        if self.availability_check is None:
            return True
        try:
            return bool(self.availability_check())
        except Exception:
            return False

    def as_openai_tool(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def public_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("handler", None)
        data.pop("availability_check", None)
        data["tags"] = sorted(self.tags)
        data["available"] = self.is_available()
        return data


class ToolArgumentValidationError(ValueError):
    """Raised when a tool call does not satisfy its declared JSON Schema."""

    def __init__(self, tool_name: str, errors: Iterable[str]):
        self.tool_name = tool_name
        self.errors = tuple(str(error) for error in errors)
        super().__init__(
            "Invalid arguments for %s: %s" % (tool_name, "; ".join(self.errors))
        )

    def to_result(self) -> Dict[str, Any]:
        return {
            "status": "error",
            "error": str(self),
            "error_code": "invalid_tool_arguments",
            "tool": self.tool_name,
            "validation_errors": list(self.errors),
            "_meta": {
                "ok": False,
                "citations": [],
                "artifacts": [],
                "warnings": [],
            },
        }


_TOOL_SPECS: Dict[str, ToolSpec] = {}


def _closed_argument_schema(parameters: Dict[str, Any]) -> Dict[str, Any]:
    schema = deepcopy(parameters or {"type": "object"})
    if schema.get("type") == "object":
        schema.setdefault("additionalProperties", False)
    return schema


def validate_tool_arguments(
    tool_name: str,
    arguments: Dict[str, Any],
    parameters: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate a call and reject undeclared top-level arguments by default."""
    if not isinstance(arguments, dict):
        raise ToolArgumentValidationError(tool_name, ["$ must be an object"])

    validator = Draft202012Validator(_closed_argument_schema(parameters))
    errors = []
    for error in sorted(validator.iter_errors(arguments), key=lambda item: list(item.path)):
        path = "$"
        for part in error.absolute_path:
            path += "[%d]" % part if isinstance(part, int) else ".%s" % part
        errors.append("%s: %s" % (path, error.message))
    if errors:
        raise ToolArgumentValidationError(tool_name, errors)
    return arguments


def register_tool(spec: ToolSpec) -> ToolSpec:
    existing = _TOOL_SPECS.get(spec.name)
    if existing and existing is not spec:
        raise ValueError(f"Tool already registered: {spec.name}")
    Draft202012Validator.check_schema(spec.parameters)
    _TOOL_SPECS[spec.name] = spec
    return spec


def get_tool_spec(name: str) -> Optional[ToolSpec]:
    spec = _TOOL_SPECS.get(name)
    return spec if spec and spec.is_available() else None


def list_tool_specs(
    tags: Optional[Iterable[str]] = None,
    include_unavailable: bool = False,
) -> List[ToolSpec]:
    requested = set(tags or [])
    specs = list(_TOOL_SPECS.values())
    if not include_unavailable:
        specs = [spec for spec in specs if spec.is_available()]
    if requested:
        specs = [spec for spec in specs if spec.tags & requested]
    return sorted(specs, key=lambda item: item.name)


def get_registered_openai_tools(tags: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    return [spec.as_openai_tool() for spec in list_tool_specs(tags)]


def execute_registered_tool(
    name: str,
    arguments: Dict[str, Any],
    context: Optional[ExecutionContext] = None,
) -> Dict[str, Any]:
    spec = get_tool_spec(name)
    if not spec:
        raise ValueError(f"Unknown or unavailable registered tool: {name}")
    validate_tool_arguments(spec.name, arguments, spec.parameters)
    result = spec.handler(arguments, context or ExecutionContext())
    if isinstance(result, ToolResult):
        return result.to_dict()
    if isinstance(result, dict):
        return result
    return ToolResult(data=result).to_dict()
