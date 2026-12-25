"""Service specifications, the three description levels and the in-process mock."""

import copy
import re
from dataclasses import dataclass
from functools import lru_cache, partialmethod
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote

import jsonschema
import yaml

DATA = Path(__file__).parent / "data"
SERVICES = ("calendar", "inventory", "shipping")
LEVELS = ("a", "b", "c")
CLOSED = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
NEW_RECORD = {"events": {"attendees": {}}, "shipments": {"status": "created", "notes": []}}


@dataclass(frozen=True)
class Operation:
    """One endpoint; `inputs` maps path, query and body to an object schema."""

    method: str
    template: str
    summary: str
    inputs: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class Service:
    """A specification as text and as a list of operations."""

    text: str
    operations: list[Operation]

    def match(self, method: str, path: str) -> tuple[Operation, dict, dict] | None:
        """Return the operation for a request with its path and query values."""
        route, _, query = path.partition("?")
        for operation in self.operations:
            pattern = re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", operation.template)
            if operation.method == method and (found := re.fullmatch(pattern, route)):
                values = {name: unquote(value) for name, value in found.groupdict().items()}
                return operation, values, dict(parse_qsl(query, keep_blank_values=True))
        return None


@lru_cache
def load_service(name: str) -> Service:
    """Read the OpenAPI file of a service."""
    text = (DATA / f"{name}.yaml").read_text("utf-8")
    operations = []
    for template, methods in yaml.safe_load(text)["paths"].items():
        for method, entry in methods.items():
            inputs = {}
            for place in ("path", "query"):
                fields = [p for p in entry.get("parameters", []) if p["in"] == place]
                inputs[place] = CLOSED | {
                    "properties": {p["name"]: p["schema"] for p in fields},
                    "required": [p["name"] for p in fields if p["required"]],
                }
            content = entry.get("requestBody", {}).get("content", {})
            inputs["body"] = CLOSED | content.get("application/json", {}).get("schema", {})
            operations.append(Operation(method.upper(), template, entry["summary"], inputs))
    return Service(text, operations)


def describe(service: Service, level: str) -> str:
    """Return the description of a service at level a, b or c."""
    if level == "c":
        return service.text
    lines = []
    for operation in service.operations:
        lines.append(f"{operation.method} {operation.template}: {operation.summary}")
        for place, schema in operation.inputs.items() if level == "b" else ():
            for name, field in schema["properties"].items():
                need = "required" if name in schema["required"] else "optional"
                lines.append(f"  {place} {name}: {field['type']}, {need}")
    return "\n".join(lines)


@dataclass(frozen=True)
class Response:
    """The part of an HTTP response that a solution may use."""

    status_code: int
    body: Any

    def json(self) -> Any:
        """Return the decoded body."""
        return self.body

    def raise_for_status(self) -> None:
        """Raise an error if the request failed."""
        if self.status_code >= 400:
            raise ValueError(f"status {self.status_code}")


class MockClient:
    """Client and service in one object; it validates requests and changes the state."""

    def __init__(self, service: Service, state: dict[str, Any]) -> None:
        self._service, self._state = service, state
        self._problems: list[str] = []

    def _request(self, method: str, path: str, *, params: Any = None, json: Any = None) -> Response:
        matched = self._service.match(method, str(path))
        if matched is None:
            self._problems.append("unknown endpoint")
            return Response(404, {"error": "unknown endpoint"})
        operation, path_values, query = matched
        body = {} if json is None else json
        given = {"path": path_values, "query": query | dict(params or {}), "body": body}
        try:
            for place, schema in operation.inputs.items():
                for name, field in schema["properties"].items() if place != "body" else ():
                    if name in given[place]:
                        text = str(given[place][name])
                        number = field["type"] == "integer" and text.isdecimal()
                        given[place][name] = int(text) if number else text
                jsonschema.validate(given[place], schema)
        except jsonschema.ValidationError as error:
            self._problems.append("parameter")
            return Response(422, {"error": error.message})
        fields = operation.inputs["body"]["properties"].items()
        body = {name: field["default"] for name, field in fields if "default" in field} | body
        return Response(*copy.deepcopy(self._apply(operation, path_values, given["query"], body)))

    get = partialmethod(_request, "GET")
    post = partialmethod(_request, "POST")
    put = partialmethod(_request, "PUT")
    patch = partialmethod(_request, "PATCH")
    delete = partialmethod(_request, "DELETE")

    def _apply(self, operation: Operation, path: dict, query: dict, body: dict) -> tuple[int, Any]:
        """Carry out a valid request and return the status and the result."""
        collection, *rest = operation.template.strip("/").split("/")
        records = self._state[collection]
        if not rest and operation.method == "GET":
            return 200, [r for r in records.values() if query.items() <= r.items()]
        if not rest:
            new = copy.deepcopy(NEW_RECORD.get(collection, {})) | body
            if collection != "items":
                new["id"] = max(map(int, records), default=0) + 1
            key = str(new["sku"] if collection == "items" else new["id"])
            if key in records:
                return 409, {"error": "already exists"}
            records[key] = new
            return 201, new
        key = str(next(iter(path.values())))
        if key not in records:
            return 404, {"error": "no such record"}
        record = records[key]
        match operation.method, rest[1:]:
            case "DELETE", []:
                del records[key]
            case "PATCH", []:
                record.update(body)
            case "POST", ["attendees"]:
                record["attendees"][body["email"]] = body["role"]
            case "DELETE", ["attendees", _]:
                record["attendees"].pop(path["email"], None)
            case "POST", ["adjustments"]:
                record["quantity"] += body["delta"]
                record["last_adjustment"] = body["reason"]
            case "POST", ["cancel"]:
                record["status"] = "cancelled"
            case "POST", ["notes"]:
                record["notes"].append(body["text"])
            case "PUT", [attribute]:
                record[attribute] = body
        return 200, record
