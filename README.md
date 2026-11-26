# ForgeAI: the agent that builds agents

ForgeAI takes a one-paragraph brief and a folder of documents and produces a declarative agent, an
evaluation set generated from those documents, a log of every fix it tried, and a quality report
that leads with what still fails.

## Quick start

```powershell
pip install -r requirements.txt
copy .env.example .env      # then put your API key in .env
```

```powershell
python -m forge build --brief demos/hr/brief.txt --docs demos/hr/docs --out runs/hr
```

```powershell
python -m forge chat runs/hr -v
```

```powershell
streamlit run app.py
```

| Flag for `build` | Effect |
|---|---|
| `--auto` | Unattended. Unanswered questions become "choose the conservative option". |
| `--answers file.json` | Answers the clarifying questions from a JSON list, in order. |
| `--approve` | Human checkpoint: approve or edit `requirements.json` before generation. |
| `--max-tokens`, `--max-minutes` | Budget, checked between optimizer iterations. |

**Unattended run on an unseen brief:**

```powershell
python -m forge build --brief path/to/brief.txt --docs path/to/folder --out runs/review --auto
```

## Model

Any OpenAI-compatible endpoint works. Set `LLM_PROVIDER` to `groq` (default model
`openai/gpt-oss-20b`), `gemini` (default model the open `gemma-4-26b-a4b-it`), `openrouter`, `huggingface`, `nvidia`, `ollama` or `custom`; override with
`LLM_MODEL` and `JUDGE_MODEL`. Provider model lists change, so if a model is rejected, set
`LLM_MODEL` to one your account offers. On a free tier, a rate-limit reply is waited out and
retried; `LLM_MIN_INTERVAL` spaces calls out. A full run makes many calls, so check your daily quota.

## Pipeline

```
brief + folder
  -> intake        at most 5 questions (capped in code) -> requirements
  -> guard         each requested topic needs a verbatim quote, verified in code
  -> generator     prompt, retrieval parameters, gated tools, output contract
  -> eval set      generated from the documents, each case verified, dev/holdout split
  -> judge         deterministic checks + narrow LLM checks + self-test
  -> optimizer     classify failures -> one targeted fix -> re-run -> keep or revert (max 3)
  -> report        scorecards, open failures, limits of the evidence
```

## How the factory distrusts itself

The model is assumed to be small and wrong some of the time.

| Risk | Check | Code |
|---|---|---|
| Guard "finds" support that is not there | The quoted sentence must exist in the documents; a second call asks whether it answers the topic. Otherwise the topic is refused. | `forge/intake.py` |
| A requested topic silently disappears | Requests are extracted separately and re-added if the requirements drop them. | `forge/intake.py` |
| Topic added at the human checkpoint | It goes through the same guard. | `forge/pipeline.py` |
| Unneeded tools | `csv_lookup` needs a CSV and a requirement about it. Other tools need a trigger phrase or a verified quote from the request, then a confirmation call. | `forge/generator.py` |
| Prompt writer hard-codes facts | Instructions with numbers not in the brief, or that invite outside knowledge, are dropped and recorded. | `forge/generator.py` |
| Broken test cases | Evidence must be an exact quote, facts must be in it and not in the question, and "unanswerable" questions are checked against the documents. Rejects are saved. | `forge/evalgen.py` |
| Agent invents citations | Contract validation with two repair tries, then it fails closed (refuses). | `forge/runtime.py` |
| Optimizer cheats | Rules containing expected facts or restating test questions are rejected. About a third of cases are held out from it. | `forge/optimizer.py` |
| A "fix" makes things worse | Kept only if more dev cases pass and no refusal case regresses; otherwise reverted and logged. | `forge/pipeline.py` |
| A lenient or biased judge | See below. The judge is probed with known right and wrong answers every run. | `forge/judge.py` |

### Judge defences

- **Position bias:** one answer is judged at a time; nothing is compared A against B.
- **Verbosity bias:** no quality ratings. Each fact is a yes/no, and "yes" needs a quote that is
  really in the answer. The self-test pads wrong answers with confident filler.
- **Self-preference:** a missing number vetoes the model's "yes"; `JUDGE_MODEL` can differ from the
  agent's model.
- **Grounding:** numbers absent from the evidence are flagged in code, and the expected source must
  be cited.

### Failure categories

They are decided from the execution trace, not by asking a model.

| Category | Condition | Targeted fix |
|---|---|---|
| `retrieval_miss` | Expected evidence never reached the model | The retrieval setting that most raises evidence recall, measured offline |
| `wrong_refusal` | Evidence was there and the agent refused | Add a prompt rule |
| `hallucination` | Unsupported numbers or claims | Turn on the runtime number guard, then prompt rules |
| `prompt_defect` | Incomplete, wrong, mis-cited, or the scope rule was ignored | Add a prompt rule |

## Tool registry

`csv_lookup`, `calculator` (parsed arithmetic, no `eval`), `weather` (open-meteo, keyless),
`current_date`. Defined in `forge/tools.py`.

`current_date` and a `csv_lookup` on the question are run in code whenever attached, because the small
model often skipped them (marked `automatic` in the trace). With a calculator attached, an answer that
contains a figure found in neither the evidence nor a tool result is rejected.

## Problems found in real runs, and the fixes

| Observed | Fix |
|---|---|
| The guard refused order totals and quotation validity, because it expected documents to do the arithmetic and know the date | The checker is told which part a tool supplies; documents must still supply the inputs with a verbatim quote |
| The guard reported leave topics as missing although they were documented | Small corpora are now checked in full instead of through top-k retrieval |
| The agent never called a tool; it applied a discount threshold wrongly and did not say a quotation had expired | Automatic lookups, calculator rules and the number check |
| Correct answers were refused after citing a passage that was not supplied | The repair message lists the valid citations |
| Eval cases demanded facts the question did not ask for | A second check drops unasked facts |
| No or few two-document cases | Fallback merges two verified questions from different files |

## Results of the committed runs, and where they mislead

| Run | Holdout | All cases | Verdict in report |
|---|---|---|---|
| `runs/hr` | 7/8 | 27/28 | Passes most generated tests |
| `runs/procurement` | 8/8 | 25/28 | Not ready without human review |

These are single runs with only 8 holdout cases each. Checked by hand afterwards:

- **A kept fix lowered the HR holdout score from 8/8 to 7/8.** The scope rule added in iteration 2 raised
  the dev score from 19/20 to 20/20, so it was kept. On holdout case E21 ("what about trip cost reports
  after 45 days") the first agent gave the documented answer and the final agent refused. The keep/revert
  decision uses dev cases only, so it could not see this; the holdout score is what exposed it. One case is
  limited evidence, but this run does not show that the fix improved the agent on unseen questions.

- **Wrong order total (E28).** For three units of NM-FIV-2210 the first-draft agent gave USD 3720.00 as the
  total and left out the USD 180 freight; by the documents the total is USD 3900.00. The eval case was
  labelled "must refuse", although the documents can answer it, so the report records a scope failure and
  does not identify the wrong total. The procurement holdout score says nothing reliable about order totals.
- **Wrong guard flag.** `look up stock` is marked NOT GROUNDABLE although the catalogue has a `stock_qty`
  column: the second relevance check rejected a catalogue row. In one chat check the agent still answered a
  stock question correctly (14 units of NM-PRS-0415).
- **Doubtful eval case (E24).** "What is the current date?" is expected to be refused.
- **HR runs no tools,** as intended for that brief.

### Fixed after the committed runs

In a manual chat the agent had today's date and the expiry date (13 November 2026) and still answered
"still valid". `forge/validity.py` now repeats the comparison in code: a verdict that contradicts the cited
expiry date is sent back, and refused if it stays wrong. Afterwards, three live Kestrel questions answered
"expired" and one Nordmar question answered "still valid". The committed run artifacts were produced
before this check. It only reads dates like `13 November 2026` or `2026-11-13` after words such as
"until", and stays silent when cited dates fall on both sides of today.

Still open: in the same chat, "What would 3 of NM-FIV-2210 cost including discount and freight?" was
refused. The documents give USD 3900.00.

## Run artifacts (`runs/<name>/`)

`requirements.{json,md}`, `agent_v1.json` (first draft), `agent.json` (shipped), `docs/`,
`eval_set.json`, `eval_rejected.json`, `judge_selftest.json`, `iterations/`,
`change_log.{json,md}`, `scorecard.{json,md}`, `report.md`, `run.log`.

Generation prompts for the eval set (and every other stage) are in `forge/prompts.py`. Demo document
synthesis prompts are in `demos/SYNTHESIS_PROMPTS.md`.

## Tests

```powershell
pip install pytest
```

```powershell
python -m pytest -q
```

The tests use a scripted stand-in for the model that misbehaves on purpose (invented quotes, extra
tools, fake citations, a gullible judge). They test the guard rails, not model quality. The evidence
about quality is in `runs/`.

## Hosting (Streamlit Community Cloud)

1. Push the repository to GitHub, including `runs/`.
2. At share.streamlit.io, create an app with `app.py` as the entry point.
3. In the app's **Secrets**, add `LLM_PROVIDER = "groq"` and `GROQ_API_KEY = "..."`.

Visitors spend your API quota. Each UI build is capped by `UI_MAX_TOKENS` (checked between optimizer
iterations); there is no per-visitor limit. Uploaded documents are sent to the model provider, so do
not upload confidential files.

## Known limitations

- Retrieval is lexical (BM25). A question that shares no words with the passage can be missed.
- Scanned PDFs have no text and are reported as unreadable (no OCR). PDF tables may extract badly.
- Generated cases test retrieved facts and refusals. They do not reliably test tool use or
  multi-step arithmetic; the report warns when an attached tool was never exercised.
- Eval questions and the agent come from the same model family, so scores are likely optimistic.
  A dozen or fewer holdout cases give wide confidence intervals, printed in the report.
- The number guard cannot catch a wrong figure that appears elsewhere in the context.
- Tool triggers are English keyword patterns plus model checks; unusual phrasing can be missed.
- The small agent model still gets some multi-step order totals wrong (for example applying a discount
  below its threshold). In a spot check, a 4-unit order ended in a refusal because the number check
  blocked the reply. The check cannot catch a wrong choice that uses only numbers already seen.
- Merged two-document cases are built from two single-document questions, so one half can also be
  tested on the other side of the dev/holdout split.
- Budgets stop new iterations; they do not interrupt one already running.

## Not implemented

Prompt tournament, hand-written human baseline, regression mode.

## AI assistance

Built with the help of an AI coding assistant (Claude), as the assignment permits.
