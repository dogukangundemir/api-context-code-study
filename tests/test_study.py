"""Tests of levels, static check, time limit, scoring and statistics without the model."""

import numpy as np
import pytest
import yaml

from api_context_code_study.evaluation import execute, find_function, load_tasks, score
from api_context_code_study.services import SERVICES, MockClient, describe, load_service
from api_context_code_study.study import bootstrap_interval, summarise

TASKS = {task.name: task for task in load_tasks()}


def solve(line: str) -> str:
    return f"```python\ndef solve(client):\n    {line}\n```"


@pytest.mark.parametrize("name", SERVICES)
def test_each_level_contains_the_previous_one(name: str) -> None:
    short, middle, full = (describe(load_service(name), level) for level in "abc")
    expected = []
    for path, methods in yaml.safe_load(full)["paths"].items():
        for method, entry in methods.items():
            expected.append(f"{method.upper()} {path}: {entry['summary']}")
            fields = [
                (item["in"], item["name"], item["schema"]["type"], item["required"])
                for item in entry.get("parameters", [])
            ]
            if "requestBody" in entry:
                body = entry["requestBody"]["content"]["application/json"]["schema"]
                needed = body.get("required", [])
                for field, schema in body["properties"].items():
                    fields.append(("body", field, schema["type"], field in needed))
            for place, field, kind, required in fields:
                need = "required" if required else "optional"
                expected.append(f"  {place} {field}: {kind}, {need}")
    assert middle.splitlines() == expected
    assert short.splitlines() == [line for line in expected if not line.startswith(" ")]


def test_all_references_pass_and_the_empty_solution_never_does() -> None:
    assert len(TASKS) == 40
    for task in TASKS.values():
        assert score(task.solution, task) == "correct", task.name
        assert score(solve("pass"), task) == "wrong logic", task.name


@pytest.mark.parametrize(
    ("line", "outcome"),
    [
        ("client.delete('/events/3'", "no function"),
        ("client.delete('/event/3')", "unknown endpoint"),
        ("client.delete_event(3)", "unknown endpoint"),
        ("path = '/event/3'; client.delete(path)", "unknown endpoint"),
        ("client.post('/events', json={'title': 'x'})", "parameter"),
        ("client.patch('/events/3', json={'name': 'x'})", "parameter"),
        ("client.patch('/events/3', json={'duration_minutes': 'long'})", "parameter"),
        ("client.get('/events?month=3')", "parameter"),
        ("client.delete('/events/{event_id}')", "parameter"),
        ("client.delete('/events/3'); client.delete('/events/2')", "wrong logic"),
        ("client.delete('/events/3'); [][0]", "wrong logic"),
        ("client.delete('/events/3'); open('file', 'w')", "wrong logic"),
        ("client._state['events'].pop('3')", "wrong logic"),
        ("key = 3; client.delete(f'/events/{key}')", "correct"),
    ],
)
def test_outcome_types(line: str, outcome: str) -> None:
    assert score(solve(line), TASKS["calendar-03"]) == outcome


def test_time_limit_stops_the_process() -> None:
    function = find_function(solve("while True: pass"))
    assert execute(function, TASKS["calendar-03"], time_limit=1.0) is None


def test_changing_a_response_does_not_change_the_state() -> None:
    state = {"events": {"1": {"id": 1, "title": "Old"}}}
    MockClient(load_service("calendar"), state).get("/events/1").json()["title"] = "New"
    assert state["events"]["1"]["title"] == "Old"


def test_statistics_agree_with_values_worked_out_by_hand() -> None:
    values = (np.arange(400) < 100).astype(float)
    margin = 1.96 * (0.25 * 0.75 / 400) ** 0.5
    assert bootstrap_interval(values, 0) == bootstrap_interval(values, 0)
    assert bootstrap_interval(values, 0) == pytest.approx([0.25 - margin, 0.25 + margin], abs=0.006)
    outcomes = {
        "a": ["correct", "no function", "no function", "parameter"],
        "b": ["wrong logic", "correct", "correct", "correct"],
        "c": ["correct"] * 4,
    }
    shared = {"input_tokens": 10, "reached_limit": False, "answer": solve("pass")}
    records = [
        shared | {"level": level, "outcome": outcome}
        for level, row in outcomes.items()
        for outcome in row
    ]
    records[0] |= {"reached_limit": True, "answer": solve("pass") + "\n\nThis function"}
    records[1] |= {"reached_limit": True, "answer": "```python\ndef solve(client):\n    client."}
    records[2] |= {"answer": "def solve(client:"}
    summary = summarise(records, seed=0)
    first = summary["levels"]["a"]
    assert first["outcomes"]["no function"] == 2
    assert (first["reached_limit"], first["cut_off"]) == (2, 1)
    assert first["cut_off_outcomes"]["no function"] == 1
    change = summary["paired"]["a to b"]
    assert (change["gained"], change["lost"], change["difference"]) == (3, 1, 0.5)


def test_code_outside_solve_is_ignored() -> None:
    task = TASKS["calendar-03"]
    assert score("import requests\n" + solve("client.delete('/events/3')"), task) == "correct"
    assert score(solve("import requests; client.delete('/events/3')"), task) == "wrong logic"


def test_another_function_name_is_no_function() -> None:
    answer = "def cancel(client):\n    client.delete('/events/3')"
    assert score(answer, TASKS["calendar-03"]) == "no function"
