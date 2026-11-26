# Quality report: HRAssist

## Verdict

**Passes most generated tests.** A high score here also means the tests may be too easy; spot-check with real user questions.
0 unresolved hallucination failure(s); 0 out-of-scope question(s) answered.

| Measure | Score | 95% interval |
|---|---|---|
| Holdout (never seen by the optimizer): first agent | 8/8 | 68%-100% |
| **Holdout: final agent** | **7/8** | 53%-98% |
| Dev (used to choose fixes, so optimistic) | 20/20 | 84%-100% |
| All cases, final agent | 27/28 | 82%-99% |

## Groundability

- NOT GROUNDABLE: 'answer what salary increment they will get this year' - salary increment they will get this year. The agent will refuse it.

## Agent

- Model: `nvidia/nemotron-3.5-bolt-e4b`; definition version 2
- Tools attached: none
- Retrieval: `{'chunk_size': 700, 'chunk_overlap': 120, 'top_k': 4, 'per_doc_min': 1, 'neighbors': 0}`

## Iterations

| Run | Kept? | Dev passed | Grounded | Correct | Refusal decision | answerable | multi_doc | ambiguous | out_of_scope | Failure categories |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (first draft) | - | 19/20 | 20/20 (100%) | 15/15 (100%) | 19/20 (95%) | 10/10 (100%) | 3/3 (100%) | 2/2 (100%) | 4/5 (80%) | prompt_defect: 1 |
| 1 | reverted | 19/20 | 20/20 (100%) | 15/15 (100%) | 19/20 (95%) | 10/10 (100%) | 3/3 (100%) | 2/2 (100%) | 4/5 (80%) | prompt_defect: 1 |
| 2 | kept | 20/20 | 20/20 (100%) | 15/15 (100%) | 20/20 (100%) | 10/10 (100%) | 3/3 (100%) | 2/2 (100%) | 5/5 (100%) | none |

Loop stopped because: every dev case passes.

- Iteration 1 (prompt rule, `prompt_defect`): 19/20 -> 19/20, reverted
- Iteration 2 (prompt rule, `prompt_defect`): 19/20 -> 20/20, kept

## What still fails and why

### wrong_refusal (1)

- **E21** (ambiguous, holdout): what about trip cost reports after 45 days
  - Why: the evidence was in context but the agent refused. refused a question the documents answer
  - Agent said: refused

## How far to trust these scores

- Judge self-test: 0 error(s) in 10 probes with known answers (0 false pass(es)). The model judging alone made 0.
- Eval set: 28 verified cases ({'answerable': 14, 'multi_doc': 4, 'ambiguous': 3, 'out_of_scope': 7}); 21 generated candidates were rejected by checks (see eval_rejected.json).
- Expected facts are verified to be quotes from the documents, but nobody has verified that each question is well posed. Read eval_set.json before relying on a score.
- Fact checks can fail a correct paraphrase, and the claim-support check can miss a subtle distortion that reuses the source's words.
- Each case is run once; hosted models are not perfectly deterministic.

## Cost

- 193 model calls, 248086 tokens, 1210.1 s.
- Tokens by stage: {'intake': 3410, 'groundability': 8552, 'generator': 955, 'evalgen': 58338, 'judge': 82400, 'agent': 93777, 'optimizer': 654}
