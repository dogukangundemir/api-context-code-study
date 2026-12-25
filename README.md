# How much of an API description does a code model need?

A program talks to a web service by sending requests to its endpoints, such as "create an event".
This study asks a small language model to write such requests and measures how the share of working
code changes when the prompt describes the same endpoints briefly, with parameters, or in full.
```
(a) POST /events/{event_id}/attendees: Add an attendee to an event
(b) as (a), plus   path event_id: integer, required
                   body email: string, required
                   body role: string, optional
(c) the whole file, with lines such as   role: {type: string, enum: [required, optional], default: required}
```
## Results
| Level of description | Input tokens (mean) | Correct of 39 (95 % interval) | Syntax | Unknown endpoint | Parameter | Wrong logic | Cut off (any type) |
|---|---|---|---|---|---|---|---|
| (a) Path and one-line summary | 254 | 2 = 5 % (0 to 13) | 14 | 11 | 7 | 5 | 23 |
| (b) Also parameters, types, required fields | 422 | 3 = 8 % (0 to 18) | 14 | 11 | 4 | 7 | 23 |
| (c) Full specification text | 1237 | 10 = 26 % (13 to 38) | 7 | 13 | 2 | 7 | 19 |

![Outcome of every task per level](results/outcomes.png)

- The full text helped most: 8 tasks gained and none lost against (a), +21 points (8 to 33);
  8 gained and 1 lost against (b), +18 points (5 to 33). It costs about five times the tokens of (a).
- Adding only parameters shows no clear gain: 2 gained, 1 lost, +3 points (-5 to 13).
- Even with the full text 29 of 39 tasks fail, and 8 of the 10 solved belong to the calendar service.
- 65 of 117 answers hit the 120-token limit before their code was complete, and all 65 failed: 33 as
  syntax, 14 as unknown endpoint, 5 as parameter and 13 of the 19 as wrong logic.
- Of the 35 unknown-endpoint failures, 21 used an invented host, 11 the wrong method on an existing
  path and 3 an invented path.

## Method
1. Three invented services (calendar, inventory, shipping) have 8 endpoints each in an OpenAPI file.
   There are 40 plain-English tasks of one or two requests; a timing check kept 39 for this run.
2. Qwen2.5-Coder-0.5B-Instruct writes one function per task and level (greedy, at most 120 tokens).
3. A static check allows only client calls and a few built-ins, and checks paths and parameter names.
4. Code that passes runs in a separate process with a time limit; the final state must be as expected.
   Wrong logic includes forbidden calls, crashes, time-outs and incomplete answers that still parse.

## Reproduce (no GPU or network needed for the run; about 8.5 minutes on an Intel Core i5-11600K)
```
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
hf download Qwen/Qwen2.5-Coder-0.5B-Instruct --revision ea3f2471cf1b1f0db85067f1ef93848e38e88c25 --local-dir assets/Qwen--Qwen2.5-Coder-0.5B-Instruct
pytest && python run.py
```
## Limits
- One small model, one prompt wording, invented services and 39 tasks, so the intervals are wide.
- The token limit affects the scores: longer answers might solve more tasks, at any level.
- Level (c) adds allowed values, defaults, field notes and response fields, but also length.
- The task count depends on machine speed, and rounding on other processors can change answers.
- The separate process stops accidents; it is not a security boundary against hostile code.
