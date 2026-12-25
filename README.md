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
| Level of description | Input tokens (mean) | Correct of 40 (95 % interval) | No function | Unknown endpoint | Parameter | Wrong logic |
|---|---|---|---|---|---|---|
| (a) Path and one-line summary | 254 | 2 = 5 % (0 to 13) | 2 | 21 | 12 | 3 |
| (b) Also parameters, types, required fields | 422 | 4 = 10 % (3 to 20) | 1 | 19 | 11 | 5 |
| (c) Full specification text | 1239 | 15 = 38 % (23 to 53) | 0 | 17 | 5 | 3 |

![Outcome of every task per level](results/outcomes.png)

- The full text helped most: 13 tasks gained and none lost against (a), +33 points (18 to 48);
  11 gained and none lost against (b), +28 points (15 to 43). It costs about five times the tokens of (a).
- Adding only parameters shows no clear gain: 3 gained, 1 lost, +5 points (-5 to 15).
- Even with the full text, 25 of 40 tasks fail, and 9 of the 15 solved belong to the calendar service.
- The most common failure is an unknown endpoint (57 of 120 answers). In 34 of these, the answer
  contains a full web address, although the prompt asks for the path only.

## Method
1. Three invented services (calendar, inventory, shipping) have 8 endpoints each in an OpenAPI file.
   There are 40 plain-English tasks of one or two requests.
2. Qwen2.5-Coder-0.5B-Instruct writes one function per task and level (greedy, at most 400 tokens;
   7 of 120 answers reached this limit, none of them correct).
3. Only the function `solve` is checked and run. Code outside it is ignored, including the line
   `import requests` that the model adds to every answer although the prompt forbids it. The check allows
   only client calls and a few built-ins, and compares paths and parameter names with the specification.
4. Code that passes runs in a separate process with a time limit; the final state must be as expected.
   Wrong logic includes forbidden calls, crashes and time-outs. No function means that no readable
   `solve` was found: one answer was cut off, two used another name.

## Reproduce (Linux; no GPU or network needed for the run; about 27 minutes on an Intel Core i5-11600K)
```
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
hf download Qwen/Qwen2.5-Coder-0.5B-Instruct --revision ea3f2471cf1b1f0db85067f1ef93848e38e88c25 --local-dir assets/Qwen--Qwen2.5-Coder-0.5B-Instruct
pytest && python run.py
```
## Limits
- One small model, one prompt wording, invented services and 40 tasks, so the intervals are wide.
- Level (c) adds allowed values, defaults, field notes and response fields, but also length.
- On a slow machine a timing check reduces the number of tasks; this did not happen here.
- The separate process stops accidents; it is not a security boundary against hostile code.
