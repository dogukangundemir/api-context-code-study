"""Tasks, static check, execution in a separate process and scoring."""

import ast
import builtins
import json
import re
import resource
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from typing import Any

import yaml

from .services import DATA, MockClient, Service, load_service

FAILURES = ("no function", "unknown endpoint", "parameter", "wrong logic")
HTTP_METHODS = {"get", "post", "put", "patch", "delete"}
SAFE_METHODS = {"json", "raise_for_status", "get", "items", "keys", "values", "append", "format"}
SAFE_NAMES = (
    "abs all any bool dict enumerate float int isinstance len list max min next range "
    "set sorted str sum tuple zip Exception KeyError ValueError"
)
SAFE_BUILTINS = {name: getattr(builtins, name) for name in SAFE_NAMES.split()} | {
    "print": lambda *values, **options: None
}


@dataclass(frozen=True)
class Task:
    """A task with the state before it and the only accepted state after it."""

    name: str
    service: str
    text: str
    solution: str
    initial: dict[str, Any]
    expected: dict[str, Any]


def merge_patch(target: Any, patch: Any) -> Any:
    """Apply a JSON merge patch (RFC 7386) and return the new value."""
    if not isinstance(patch, dict):
        return patch
    base = target if isinstance(target, dict) else {}
    merged = base | {key: merge_patch(base.get(key), value) for key, value in patch.items()}
    return {key: value for key, value in merged.items() if value is not None}


def load_tasks() -> list[Task]:
    """Read all tasks; the JSON round trip turns every key into text."""
    content = json.loads(json.dumps(yaml.safe_load((DATA / "tasks.yaml").read_text("utf-8"))))
    tasks = []
    for entry in content["tasks"]:
        service = entry["id"].split("-")[0]
        initial = content["states"][service]
        code = "def solve(client):\n" + textwrap.indent(entry["solution"], "    ")
        expected = merge_patch(initial, entry["expect"])
        tasks.append(Task(entry["id"], service, entry["text"], code, initial, expected))
    return tasks


def find_function(answer: str) -> ast.FunctionDef | None:
    """Return `solve` from the first code block; other top-level statements are ignored."""
    block = re.search(r"```(?:python)?[ \t]*\n(.*?)(?:```|\Z)", answer, re.DOTALL)
    try:
        body = ast.parse(block.group(1) if block else answer).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    return next((n for n in body if isinstance(n, ast.FunctionDef) and n.name == "solve"), None)


def static_check(function: ast.FunctionDef, service: Service) -> str | None:
    """Return the first failure type found without running the code, or None."""
    found = {_check_node(node, service) for node in ast.walk(function)}
    return next((failure for failure in FAILURES if failure in found), None)


def _check_node(node: ast.AST, service: Service) -> str | None:
    match node:
        case ast.Import() | ast.ImportFrom():
            return "wrong logic"
        case ast.Attribute(attr=name) if name.startswith("_"):
            return "wrong logic"
        case ast.Call(func=ast.Attribute(value=ast.Name(id="client"), attr=method)):
            return _check_request(node, method, service)
        case ast.Call(func=ast.Name(id=name)) if name in SAFE_BUILTINS:
            return None
        case ast.Call(func=ast.Attribute(attr=name)) if name in SAFE_METHODS:
            return None
        case ast.Call():
            return "wrong logic"
    return None


def _check_request(node: ast.Call, method: str, service: Service) -> str | None:
    """Compare a request with the specification; computed values are left to the mock."""
    if method not in HTTP_METHODS:
        return "unknown endpoint"
    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
    if len(node.args) != 1 or keywords.keys() - {"params", "json"}:
        return "parameter"
    path = _literal_path(node.args[0])
    if path is None:
        return None
    matched = service.match(method.upper(), path)
    if matched is None:
        return "unknown endpoint"
    for place, keyword in (("query", "params"), ("body", "json")):
        value = keywords.get(keyword, ast.Dict([], []))
        if isinstance(value, ast.Dict) and all(isinstance(k, ast.Constant) for k in value.keys):
            names = {key.value for key in value.keys} | set(matched[2] if place == "query" else ())
            schema = matched[0].inputs[place]
            if names - set(schema["properties"]) or set(schema["required"]) - names:
                return "parameter"
    return None


def _literal_path(node: ast.AST) -> str | None:
    """Return a literal path with * for inserted values, or None if it is computed."""
    if isinstance(node, ast.JoinedStr):
        parts = [p.value if isinstance(p, ast.Constant) else "*" for p in node.values]
        return None if parts[:1] == ["*"] else "".join(parts)
    return str(node.value) if isinstance(node, ast.Constant) else None


def execute(function: ast.FunctionDef, task: Task, time_limit: float) -> dict[str, Any] | None:
    """Run a checked function in a new process; return None if it is stopped."""
    function.returns = None
    for argument in function.args.args:
        argument.annotation = None
    job = {"code": ast.unparse(function), "service": task.service, "state": task.initial}
    command = [sys.executable, "-m", "api_context_code_study.evaluation"]
    try:
        done = subprocess.run(
            command, input=json.dumps(job), capture_output=True, text=True, timeout=time_limit
        )
    except subprocess.TimeoutExpired:
        return None
    return json.loads(done.stdout) if done.returncode == 0 else None


def score(answer: str, task: Task, time_limit: float = 10.0) -> str:
    """Return "correct" or exactly one failure type."""
    function = find_function(answer)
    if function is None:
        return "no function"
    if failure := static_check(function, load_service(task.service)):
        return failure
    result = execute(function, task, time_limit)
    if result and result["finished"] and result["state"] == task.expected:
        return "correct"
    return result["problems"][0] if result and result["problems"] else "wrong logic"


def _worker() -> None:
    """Run one job from standard input and write the final state to standard output."""
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    job = json.load(sys.stdin)
    client = MockClient(load_service(job["service"]), job["state"])
    namespace: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    try:
        exec(job["code"], namespace)
        namespace["solve"](client)
        finished = True
    except Exception:
        finished = False
    result = {"finished": finished, "problems": client._problems, "state": client._state}
    json.dump(result, sys.stdout)


if __name__ == "__main__":
    _worker()
