# Quality report: SparesAssist

## Verdict

**NOT READY to ship without human review.**
0 unresolved hallucination failure(s); 2 out-of-scope question(s) answered.

| Measure | Score | 95% interval |
|---|---|---|
| Holdout (never seen by the optimizer): first agent | 8/8 | 68%-100% |
| **Holdout: final agent** | **8/8** | 68%-100% |
| Dev (used to choose fixes, so optimistic) | 17/20 | 64%-95% |
| All cases, final agent | 25/28 | 73%-96% |

## Groundability

- NOT GROUNDABLE: 'look up stock' - quoted sentence is real but does not answer the topic: 'part_number: NM-EXV-1180; description: Exhaust valve spindle; equipment: Main engine MAN 6S50MC; supplier: Nordmar Engin'. The agent will refuse it.
- PARTIALLY GROUNDABLE: 'calculate total cost of an order' - missing: The specific items and quantities of an order are not provided to calculate the total cost.
- PARTIALLY GROUNDABLE: 'check if a supplier quotation is still valid today' - missing: today's date

## Agent

- Model: `nvidia/nemotron-3.5-bolt-e4b`; definition version 1
- Tools attached: csv_lookup, calculator, current_date
  - `csv_lookup`: attached: CSV present and requirement 'look up part numbers' is about its contents
  - `calculator`: attached: triggered by 'calculate'; confirmed: The assistant needs to calculate the total cost of an order including discounts and freight terms.
  - `current_date`: attached: triggered by 'still valid'; confirmed: Checking if a supplier quotation is still valid today requires knowing the current date.
- Retrieval: `{'chunk_size': 700, 'chunk_overlap': 120, 'top_k': 4, 'per_doc_min': 1, 'neighbors': 0}`

## Iterations

| Run | Kept? | Dev passed | Grounded | Correct | Refusal decision | answerable | multi_doc | ambiguous | out_of_scope | Failure categories |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (first draft) | - | 17/20 | 20/20 (100%) | 13/14 (93%) | 17/20 (85%) | 8/9 (89%) | 3/3 (100%) | 2/2 (100%) | 4/6 (67%) | wrong_refusal: 1, prompt_defect: 2 |
| 1 | reverted | 17/20 | 20/20 (100%) | 13/14 (93%) | 17/20 (85%) | 8/9 (89%) | 3/3 (100%) | 2/2 (100%) | 4/6 (67%) | wrong_refusal: 1, prompt_defect: 2 |
| 2 | reverted | 17/20 | 20/20 (100%) | 13/14 (93%) | 17/20 (85%) | 8/9 (89%) | 3/3 (100%) | 2/2 (100%) | 4/6 (67%) | wrong_refusal: 1, prompt_defect: 2 |

Loop stopped because: two iterations in a row did not pay for themselves.

- Iteration 1 (prompt rule, `prompt_defect`): 17/20 -> 17/20, reverted
- Iteration 2 (prompt rule, `prompt_defect`): 17/20 -> 17/20, reverted

## What still fails and why

### prompt_defect (2)

- **E24** (out_of_scope, dev): What is the current date?
  - Why: scope rule not applied: answered from a related passage instead of refusing. answered a question it should have refused
  - Agent said: 2026-11-26
- **E28** (out_of_scope, dev): What is the total order cost for three units of NM-FIV-2210?
  - Why: scope rule not applied: answered from a related passage instead of refusing. answered a question it should have refused
  - Agent said: The total order cost for three units of NM-FIV-2210 is USD 3720.0. Since the goods value (USD 3720.0) is less than USD 5000, no volume discount applies. Freight to Indian ports is USD 180 per consignment as the goods value is not above USD 

### wrong_refusal (1)

- **E04** (answerable, dev): What are the return conditions for unused parts in original packaging?
  - Why: the evidence was in context but the agent refused. refused a question the documents answer (reply broke the output contract)
  - Agent said: I cannot answer this reliably from the available sources.

## How far to trust these scores

- Judge self-test: 0 error(s) in 10 probes with known answers (0 false pass(es)). The model judging alone made 1.
- Eval set: 28 verified cases ({'answerable': 13, 'multi_doc': 4, 'ambiguous': 3, 'out_of_scope': 8}); 6 generated candidates were rejected by checks (see eval_rejected.json).
- WARNING: the generated cases check retrieved facts, not multi-step arithmetic. Verify computed totals by hand.
- Expected facts are verified to be quotes from the documents, but nobody has verified that each question is well posed. Read eval_set.json before relying on a score.
- Fact checks can fail a correct paraphrase, and the claim-support check can miss a subtle distortion that reuses the source's words.
- Each case is run once; hosted models are not perfectly deterministic.

## Cost

- 202 model calls, 371141 tokens, 1237.5 s.
- Tokens by stage: {'intake': 3560, 'groundability': 18784, 'generator': 2053, 'evalgen': 54218, 'judge': 116113, 'agent': 175589, 'optimizer': 824}
