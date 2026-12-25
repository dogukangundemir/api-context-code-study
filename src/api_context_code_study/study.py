"""Greedy generation with the language model, and the statistics of the study."""

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .evaluation import FAILURES
from .services import LEVELS

TOKEN_LIMIT = 400
SPLIT = "\n\nTask: "
PROMPT = """Description of the web service:
{description}

Write one Python function `def solve(client):` that completes the task with one or two requests.
Use `client.get`, `client.post`, `client.put`, `client.patch` or `client.delete`.
The first argument is the path. Query parameters go into `params={{...}}` and body fields into
`json={{...}}`. Each request returns a response, and `response.json()` returns its decoded body.
Do not import anything. Answer with the code only."""


class Generator:
    """The language model and its tokenizer, loaded from a local folder."""

    def __init__(self, folder: Path) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            folder, dtype=torch.float32, local_files_only=True
        ).eval()

    @torch.inference_mode()
    def generate(
        self, description: str, tasks: list[str]
    ) -> tuple[list[str], list[int], list[bool]]:
        """Return answers, input token counts and whether each answer reached the token limit.

        The shared description is processed once.
        """
        prompt = PROMPT.format(description=description) + SPLIT
        chats = [[{"role": "user", "content": prompt + task}] for task in tasks]
        texts = self.tokenizer.apply_chat_template(
            chats, tokenize=False, add_generation_prompt=True
        )
        start = texts[0].index(SPLIT)
        prefix = self.tokenizer(texts[0][:start], return_tensors="pt").input_ids
        endings = [text[start:] for text in texts]
        batch = self.tokenizer(endings, padding=True, padding_side="left", return_tensors="pt")
        shared = prefix.expand(len(tasks), -1)
        ids = torch.cat([shared, batch.input_ids], dim=1)
        mask = torch.cat([torch.ones_like(shared), batch.attention_mask], dim=1)
        cache = DynamicCache()
        self.model(input_ids=prefix, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache.batch_repeat_interleave(len(tasks))
        written = self.model.generate(
            input_ids=ids,
            attention_mask=mask,
            past_key_values=cache,
            max_new_tokens=TOKEN_LIMIT,
            do_sample=False,
            repetition_penalty=1.0,
        )
        new = written[:, ids.shape[1] :]
        answers = self.tokenizer.batch_decode(new, skip_special_tokens=True)
        ended = torch.isin(new, torch.tensor(self.model.generation_config.eos_token_id)).any(dim=1)
        return answers, mask.sum(dim=1).tolist(), (~ended).tolist()


def is_cut_off(record: dict[str, Any]) -> bool:
    """Tell whether an answer reached the token limit before its code block was closed."""
    return record["reached_limit"] and record["answer"].count("```") < 2


def bootstrap_interval(values: np.ndarray, seed: int) -> list[float]:
    """Return the 95 percent percentile interval of the mean over tasks."""
    picks = np.random.default_rng(seed).integers(0, len(values), size=(10_000, len(values)))
    return np.percentile(values[picks].mean(axis=1), [2.5, 97.5]).tolist()


def summarise(records: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    """Build the table of levels and the paired comparisons over the same tasks."""
    levels, correct, paired = {}, {}, {}
    for level in LEVELS:
        rows = [record for record in records if record["level"] == level]
        outcomes = [row["outcome"] for row in rows]
        cut = [row["outcome"] for row in rows if is_cut_off(row)]
        correct[level] = np.array([outcome == "correct" for outcome in outcomes], dtype=float)
        levels[level] = {
            "mean_input_tokens": float(np.mean([row["input_tokens"] for row in rows])),
            "outcomes": {name: outcomes.count(name) for name in ("correct", *FAILURES)},
            "reached_limit": sum(row["reached_limit"] for row in rows),
            "cut_off": len(cut),
            "cut_off_outcomes": {name: cut.count(name) for name in ("correct", *FAILURES)},
            "share_correct": float(correct[level].mean()),
            "interval": bootstrap_interval(correct[level], seed),
        }
    for first, second in combinations(LEVELS, 2):
        change = correct[second] - correct[first]
        paired[f"{first} to {second}"] = {
            "gained": int((change > 0).sum()),
            "lost": int((change < 0).sum()),
            "difference": float(change.mean()),
            "interval": bootstrap_interval(change, seed),
        }
    return {"seed": seed, "tasks": len(correct["a"]), "levels": levels, "paired": paired}
