# Evaluation-Dashboard-RAG

## Purpose

**The problem.** A question answering system changes often, and nobody can read every answer after every change. Many teams
let a language model grade the answers, without asking whether the grader is any good. **The data:** answers of my own RAG
projects, with a label for right or wrong, and the stored runs of seven of them. **The method:** test the judge against the
labels first, then compare two versions question by question, and call a version worse only if chance does not explain
it. **What it is for:** to know whether a change helped, and to stop the ones that do harm before they are released.

**[Walkthrough notebook](walkthrough.ipynb)**: the project as a lesson, step by step: agreement and kappa by hand, small and large
judges, paired tests, what a judge's mistakes do to a comparison, and when the gate turns red. It reads the stored records
and needs no language model. Run from top to bottom on GitHub Actions. To open it yourself:
`uv run --group notebook --with jupyterlab jupyter lab walkthrough.ipynb`.

## In short

Teams change a prompt, a model or a chunk size in their RAG system and guess whether it helped. This tool scores a
run on a fixed question set, keeps it with its settings, shows it next to earlier runs, and fails the build when
the answers became worse beyond chance.

![Dashboard with six runs of one project. The run that was damaged on purpose is marked as worse.](docs/dashboard.png)

*Six stored runs of [Visa-Rules-Citation-RAG](https://github.com/ozeripek84/Visa-Rules-Citation-RAG). The last two
were damaged on purpose, and the dashboard marks them as worse. The other three changes made no clear difference,
although their percentages are higher.*

```mermaid
flowchart LR
    Q[Question set] --> S[Your RAG system]
    S --> F[Run file: one row per question]
    F -->|answers without a verdict| J[Judge: code or language model]
    J --> F
    F --> M[Metrics]
    M --> G{Gate in CI}
    G -->|below a limit, or worse than the baseline| R[Red build]
    G -->|fine| O[Green build]
    F --> D[(SQLite)]
    D --> P[Dashboard: one HTML file]
```

## Results

### It gives the numbers that the projects had published

The tool was taken out of the evaluation code of seven RAG projects, each with its own scoring. Their results were
converted to run files and scored again.

<!-- stored -->
29 runs, 192 numbers compared with the published ones, 0 differ.

| Project | Runs | Questions | Best run | Right answers (95% interval) | Runs damaged on purpose |
|---|---|---|---|---|---|
| [Codebase-QA-RAG](https://github.com/ozeripek84/Codebase-QA-RAG) | 3 | 52 | `neighbours` | 25/42, 59.5% (44 to 73) | 0 |
| [Defence-Research-Agentic-RAG](https://github.com/ozeripek84/Defence-Research-Agentic-RAG) | 5 | 48 or 144 | `agent` | 30/40, 75.0% (60 to 86) | 1 |
| [Multilingual-Support-RAG](https://github.com/ozeripek84/Multilingual-Support-RAG) | 4 | 240 or 420 | `gates_off` | 36/240, 15.0% (11 to 20) | 0 |
| [Production-API-RAG](https://github.com/ozeripek84/Production-API-RAG) | 4 | 78 | `pieces_440` | 49/58, 84.5% (73 to 92) | 1 |
| [Secure-Access-RAG](https://github.com/ozeripek84/Secure-Access-RAG) | 3 | 124 | `all` | 40/44, 90.9% (79 to 96) | 0 |
| [Text2SQL-Analyst-RAG](https://github.com/ozeripek84/Text2SQL-Analyst-RAG) | 4 | 76 | `full_schema` | 19/66, 28.8% (19 to 41) | 1 |
| [Visa-Rules-Citation-RAG](https://github.com/ozeripek84/Visa-Rules-Citation-RAG) | 6 | 78 | `full` | 48/58, 82.8% (71 to 90) | 2 |
<!-- /stored -->

The projects answer different questions with different models, so the rows do not compare with each other.

### Can a language model judge the answers?

160 real answers of three projects were labelled right or wrong by an AI assistant. Then each judge decided on the
same answers with the same rule. 80 more answers were damaged on purpose (the answer to another question, or every
number changed), and a judge that works lets none of them through.

<!-- findings -->
- **The model decides, not the way of asking.** The two models with 4 billion parameters agree with the
  labels on 93 to 96% of the answers, however they are asked, and let at most 1 of 80
  damaged answers through. The differences between these four rows, and to the code, are within chance.
- **The small models are no judges.** They call almost everything right, also 60 to 68 of the
  70 wrong answers. An agreement of 58% looks like a result, but somebody who
  always says "right" gets 56% here. That is why the table shows kappa, which is zero for such a
  judge.
- **Most mistakes are on answers that are hard to call.** 21 of the 34 mistakes of the
  large models fall on the 16 answers that were marked as borderline before any
  judge ran.
- **The default is `qwen3.5:4b` with `facts`.** It writes down the fact that it compared, so a person can
  check a verdict. `tev1:4b` needs 3.9 instead of 10.2 seconds, but gives a
  probability and no reason.
<!-- /findings -->

<!-- judges -->
| Judge | How it is asked | Agrees with the label | Kappa (95% interval) | Wrong answers let through | Right answers rejected | Damaged answers let through | Median time |
|---|---|---|---|---|---|---|---|
| Code, no model | key facts of the reference in the answer | 96.9% | 0.94 (0.87 to 0.99) | 3/70 | 2/90 | | |
| qwen2.5:0.5b | yes or no | 58.1% | 0.07 (-0.03 to 0.18) | 60/70 | 7/90 | 64/80 | 0.4 s |
| qwen2.5:0.5b | write the fact, then decide | 58.1% | 0.05 (-0.02 to 0.14) | 65/70 | 2/90 | 61/80 | 1.8 s |
| qwen2.5:0.5b | GEval of DeepEval | 53.1% | -0.05 (-0.13 to 0.02) | 68/70 | 7/90 | 76/80 | 2.5 s |
| tev1:0.8b | probability of yes | 58.1% | 0.05 (-0.01 to 0.13) | 66/70 | 1/90 | 63/80 | 1.1 s |
| qwen3.5:4b | yes or no | 93.8% | 0.87 (0.79 to 0.94) | 5/70 | 5/90 | 0/80 | 4.7 s |
| qwen3.5:4b | write the fact, then decide | 95.6% | 0.91 (0.84 to 0.96) | 4/70 | 3/90 | 1/80 | 10.2 s |
| qwen3.5:4b | GEval of DeepEval | 93.1% | 0.86 (0.77 to 0.94) | 2/70 | 9/90 | 1/80 | 16.4 s |
| tev1:4b | probability of yes | 96.2% | 0.92 (0.86 to 0.97) | 4/70 | 2/90 | 1/80 | 3.9 s |
<!-- /judges -->

*Kappa is agreement beyond chance: 0 for a judge that guesses, 1 for one that always agrees. All judges ran on virtual
machines of GitHub Actions without a GPU ([`measure.yml`](.github/workflows/measure.yml)), so the times hold for such
a machine. The code was not run on the damaged answers.*

Agreement by part of the set:

<!-- parts -->
| Judge | Visa rules, labelled earlier | Visa rules, new | Shop support, six languages | Without the borderline answers |
|---|---|---|---|---|
| Code, no model | 40/40 | 38/40 | 77/80 | 142/144 |
| qwen2.5:0.5b, yes or no | 30/40 | 29/40 | 34/80 | 81/144 |
| qwen2.5:0.5b, write the fact, then decide | 31/40 | 29/40 | 33/80 | 80/144 |
| qwen2.5:0.5b, GEval of DeepEval | 25/40 | 28/40 | 32/80 | 74/144 |
| tev1:0.8b, probability of yes | 28/40 | 31/40 | 34/80 | 80/144 |
| qwen3.5:4b, yes or no | 40/40 | 38/40 | 72/80 | 140/144 |
| qwen3.5:4b, write the fact, then decide | 39/40 | 40/40 | 74/80 | 141/144 |
| qwen3.5:4b, GEval of DeepEval | 38/40 | 35/40 | 76/80 | 140/144 |
| tev1:4b, probability of yes | 39/40 | 39/40 | 76/80 | 142/144 |
<!-- /parts -->

**The answers were labelled by the author's AI assistant (Claude), not by a human.** So this table shows agreement
with those labels, not with people. The labels were made and committed before any judge ran, by reading question,
reference and answer without the verdict of the code. Borderline answers are marked in
[`evals/labels.json`](evals/labels.json), with the reason.

### Does the gate stop a worse change?

| Case | Result |
|---|---|
| A normal run against the baseline | passes, on every push |
| A run with the passages of other questions | stopped, on every push |
| [Pull request with worse answers](https://github.com/ozeripek84/Evaluation-Dashboard-RAG/pull/1) | CI turned red |
| [Visa-Rules-Citation-RAG](https://github.com/ozeripek84/Visa-Rules-Citation-RAG/pull/1) | uses the GitHub Action on its stored answers |
| [Production-API-RAG](https://github.com/ozeripek84/Production-API-RAG/pull/2) | uses the Python package on answers that the real containers give during CI |

## Run it

```bash
git clone https://github.com/ozeripek84/Evaluation-Dashboard-RAG && cd Evaluation-Dashboard-RAG
uv run evalkit add runs/*/*.json
uv run evalkit dashboard        # writes dashboard.html, open it in a browser
```

Scoring, gate and dashboard use only the Python standard library.

### With your own system

Write one JSON file per run. A row needs `id`, `answerable`, `answered` and `correct`; everything else (retrieved
documents, citations, time, tokens, cost) is optional and shows up in the dashboard if it is there. The format is
described in [`runs.py`](src/rag_evalkit/runs.py).

```json
{"project": "my-bot", "name": "chunks-200", "date": "2026-12-25", "set": "60 questions",
 "settings": {"chunk words": 200, "model": "small"},
 "rows": [{"id": "q1", "answerable": true, "answered": true, "correct": true, "ms": 840}]}
```

```bash
uvx --from git+https://github.com/ozeripek84/Evaluation-Dashboard-RAG evalkit compare before.json after.json
```

In GitHub Actions:

```yaml
- uses: ozeripek84/Evaluation-Dashboard-RAG@main
  with:
    run: after.json
    baseline: before.json
    min: accuracy=0.8 hit_rate=0.9
    max: invented=1 ms_p95=20000
```

If your rows have no `correct` yet, but `question`, `reference` and `answer`, a language model can fill it in:

```bash
uv run --extra judge evalkit judge run.json --method facts --out judged.json
```

## Bring your own model

Only the judge needs a language model. The repository holds no key, and the default is a free local model in
[Ollama](https://ollama.com): `ollama pull qwen3.5:4b`. To use another one, copy `.env.example` to `.env` and fill in
one of these.

Any service or local server with an OpenAI-compatible API (it must support JSON-schema output):

```bash
LLM_PROVIDER=openai
LLM_MODEL=<model id>
OPENAI_BASE_URL=<address ending in /v1>
OPENAI_API_KEY=<your key, or any word if the server needs none>
```

Anthropic:

```bash
LLM_PROVIDER=anthropic
LLM_MODEL=<model id>
ANTHROPIC_API_KEY=<your key>
```

Another model in Ollama: `LLM_MODEL=<name>` alone. Decision models such as `tev1` need `--method decision`.

One command tells you how far your judge can be trusted, on the 160 labelled answers:

```bash
uv run --extra judge python evals/trust_judge.py --method facts
```

The tests run each of these paths against a fake server. No hosted model has been called for real.

## Design decisions

**"Worse" needs proof.** Two runs of the same system rarely get the same score. The gate and the dashboard compare
question by question with an exact sign-flip test: if swapping the two runs at random would often give a difference
as large, there is "no clear change". A run that loses five answers and gains none is still within chance (p = 0.063).
A percentage alone hides that.

**The same question asked again is one question.** One project asks every question in six languages, another asks
three times. Such rows carry a `group` and are added up before the test. Otherwise one hard question counts six times.

**No data is not zero.** A metric that a run holds nothing for is empty in the dashboard, and a gate that has a limit
on it fails. A gate that passes because a field was renamed is worse than none.

**One page, no server.** The dashboard is a single HTML file with the data inside. Python computes every number, the
page only shows them. [`check_dashboard.py`](evals/check_dashboard.py) counts them again from the run files with
separate code, in CI.

**A fixed baseline, not the last run.** Many small losses in a row would each pass a comparison with the previous
run. The baseline changes only when somebody replaces the file.

## What did not work

- **A very small model as judge.** Half a billion parameters are fast enough to judge in every CI run, but the model
  waves nearly everything through. So no model judges in CI here: the gate uses verdicts that are already in the run
  file.
- **A framework as a shortcut to a better judge.** GEval of DeepEval got the same model and the same rule. It was the
  slowest way of asking and showed no gain over a plain yes-or-no question.
- **My first test of the dashboard check.** I damaged a number to see the check fail, and it passed. The check was
  fine, but the number I had changed is not shown on the page. The test now damages one that is.

## Limits

- No human has checked the labels. The AI assistant that made them also wrote the judge prompts and, in the source
  projects, the key facts that the code looks for. That favours the code in the table. A person may draw the line
  elsewhere, above all on the borderline answers.
- The labelled answers are short facts from two subjects: visa rules and a web shop. How the judges do on long answers,
  on other subjects or without a reference answer was not measured.
- Right and wrong answers were drawn on purpose in similar numbers. The shares in this set say nothing about how
  often those projects are right.
- Every stored run that notes a cost notes $0, because the projects ran local models. The cost column has never seen a bill.
- The median times in the dashboard come from different machines, some of them busy. They compare runs of one project
  at best.
- The gate can only see what the question set covers.

## Sources and licences

Code: [MIT](LICENSE). The run files come from the seven repositories linked above, each at the commit that is noted in
the file. The answers about visa rules quote GOV.UK pages
([Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)), pages of
the Dutch immigration service ([reuse allowed with source mentioned](https://ind.nl/en/proclaimer)) and of the European
Commission ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The shop is invented.

[DeepEval](https://github.com/confident-ai/deepeval) (Apache 2.0) provides GEval, with telemetry switched off. Judge
models: [Qwen2.5 0.5B](https://ollama.com/library/qwen2.5), [Qwen3.5 4B](https://ollama.com/library/qwen3.5) (Apache 2.0)
and [Tev1](https://ollama.com/library/tev1) (Apache 2.0 and MIT), run in Ollama.

This is an independent portfolio project. It contains no system or data of any employer.
