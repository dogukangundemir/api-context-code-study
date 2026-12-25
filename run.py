"""Run the whole study and write results/."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure

from api_context_code_study.evaluation import load_tasks, score
from api_context_code_study.services import LEVELS, SERVICES, describe, load_service
from api_context_code_study.study import Generator, summarise

ROOT = Path(__file__).parent
MODEL = ROOT / "assets" / "Qwen--Qwen2.5-Coder-0.5B-Instruct"
RESULTS = ROOT / "results"
TIME_BUDGET = 3600.0


def draw(summary: dict[str, Any], path: Path) -> None:
    """Draw the outcomes of all tasks as one stacked bar per level."""
    names = {"a": "(a) Summary", "b": "(b) Parameters", "c": "(c) Full text"}
    rows = summary["levels"]
    labels = [f"{names[k]}\n{rows[k]['mean_input_tokens']:.0f} input tokens" for k in LEVELS]
    figure = Figure(figsize=(8, 3.4), layout="constrained")
    axes = figure.subplots()
    left = np.zeros(len(LEVELS))
    colors = ("#2a7f62", "#4b4b4b", "#b5452f", "#a86b12", "#66727f")
    for outcome, color in zip(rows["a"]["outcomes"], colors, strict=True):
        widths = [rows[k]["outcomes"][outcome] for k in LEVELS]
        bars = axes.barh(labels, widths, left=left, color=color, label=outcome)
        axes.bar_label(bars, [str(w or "") for w in widths], label_type="center", color="white")
        left += widths
    axes.invert_yaxis()
    axes.set_xlabel(f"Tasks (of {summary['tasks']})")
    figure.legend(loc="outside upper center", ncols=5, frameon=False)
    figure.savefig(path, dpi=150)


def main() -> None:
    """Generate, score and summarise one answer per task and level."""
    start = time.perf_counter()
    torch.set_num_threads(6)
    generator, tasks = Generator(MODEL), load_tasks()

    probe = time.perf_counter()
    longest = describe(load_service("calendar"), "c")
    generator.generate(longest, [task.text for task in tasks if task.service == "calendar"])
    estimate = (time.perf_counter() - probe) * len(LEVELS) * len(SERVICES)
    keep = min(len(tasks), max(10, int(len(tasks) * TIME_BUDGET / estimate)))
    tasks = [tasks[i * len(tasks) // keep] for i in range(keep)]
    print(f"Estimated at most {estimate:.0f} s; using {keep} tasks", flush=True)

    records = []
    for level in LEVELS:
        for service in SERVICES:
            group = [task for task in tasks if task.service == service]
            description = describe(load_service(service), level)
            answers, counts, limits = generator.generate(description, [t.text for t in group])
            with ThreadPoolExecutor(4) as pool:
                outcomes = list(pool.map(score, answers, group))
            for task, count, limit, outcome, answer in zip(
                group, counts, limits, outcomes, answers, strict=True
            ):
                record = {"task": task.name, "level": level, "input_tokens": count}
                record |= {"reached_limit": limit, "outcome": outcome, "answer": answer}
                records.append(record)
            print(f"Level {level}, {service}: {outcomes.count('correct')}/{len(group)}", flush=True)

    summary = summarise(records, seed=0)
    RESULTS.mkdir(exist_ok=True)
    draw(summary, RESULTS / "outcomes.png")
    processor = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
    environment = {
        "processor": processor.group(1) if processor else "unknown",
        "threads": torch.get_num_threads(),
        "seconds": round(time.perf_counter() - start, 1),
    }
    files = {"results": summary, "answers": records, "environment": environment}
    for name, content in files.items():
        (RESULTS / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", "utf-8")
    print(json.dumps({"summary": summary, "environment": environment}, indent=2))


if __name__ == "__main__":
    main()
