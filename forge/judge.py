"""Requirement 5: the judge. Deterministic checks first; the model is only a
second opinion and can never overrule a hard check.

Defences against LLM-judge failure modes:
- position bias: one answer is judged at a time; there is no A/B comparison.
- verbosity bias: verdicts are per fact (yes/no), never an overall quality rating,
  and a "yes" only counts if the judge quotes words that really are in the answer.
- self-preference: a number mismatch vetoes a "yes"; JUDGE_MODEL may differ from
  the agent model; the judge never sees which agent version wrote the answer.
- unreliability in general: canary_test() measures the judge on known right and
  wrong answers in every run, and the report prints its error rate.
"""
from __future__ import annotations

import re

from . import prompts as P
from .llm import LLM, LLMError
from .runtime import unsupported_numbers
from .textutil import fact_present, numbers, overlap, quote_in


def _true(v) -> bool:
    return str(v).strip().lower() in ("true", "yes")


class Judge:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.cache: dict = {}

    def _cached(self, key, fn):
        if key not in self.cache:  # identical answers always get identical scores across iterations
            self.cache[key] = fn()
        return self.cache[key]

    def llm_fact(self, question: str, fact: str, answer: str) -> bool:
        def run():
            try:
                r = self.llm.json(P.JUDGE_SYS, P.fill(P.JUDGE_FACT, question=question, fact=fact, answer=answer),
                                  "judge", required=("stated",), model=self.llm.judge_model, max_tokens=250)
            except LLMError as e:
                if "valid JSON" in str(e):
                    return False
                raise
            return _true(r["stated"]) and quote_in(str(r.get("quote", "")), answer, min_words=1)
        return self._cached(("fact", question, fact, answer), run)

    def check_fact(self, question: str, fact: str, answer: str) -> tuple[bool, str]:
        if fact_present(fact, answer):
            return True, "deterministic"
        if not numbers(fact) <= numbers(answer):
            return False, "deterministic: required number missing"
        ok = self.llm_fact(question, fact, answer)
        return ok, "llm judge (paraphrase, quote verified)" if ok else "llm judge"

    def unsupported_claims(self, answer: str, evidence: str) -> list[str]:
        def run():
            try:
                r = self.llm.json(P.JUDGE_SUPPORT_SYS, P.fill(P.JUDGE_SUPPORT, evidence=evidence[:9000], answer=answer),
                                  "judge", required=("unsupported_claims",), model=self.llm.judge_model, max_tokens=350)
            except LLMError as e:
                if "valid JSON" in str(e):
                    return []
                raise
            claims = r["unsupported_claims"] if isinstance(r["unsupported_claims"], list) else []
            real = []
            for c in map(str, claims):
                if not quote_in(c, answer, min_words=1):
                    continue  # the judge invented a claim the answer never made
                if overlap(c, evidence) >= 0.9 and numbers(c) <= numbers(evidence):
                    continue  # the words are in the evidence verbatim
                real.append(c)
            return real
        return self._cached(("support", answer, evidence), run)

    def score(self, case: dict, trace: dict) -> dict:
        answer = trace["answer"]
        result = {"id": case["id"], "type": case["type"], "split": case["split"], "question": case["question"],
                  "answer": answer, "refused": trace["refused"], "citations": trace["citations"],
                  "retrieved": trace["retrieved"], "tools_used": [c["tool"] for c in trace["tool_calls"]],
                  "contract_violations": trace["violations"], "facts": [], "unsupported": [], "reasons": []}
        if case["should_refuse"]:
            leaked = unsupported_numbers(answer, trace["evidence"] + " " + case["question"])
            result.update(refusal_correct=trace["refused"], correct=None, grounded=not leaked)
            if not trace["refused"]:
                result["reasons"].append("answered a question it should have refused")
                if not trace["citations"]:
                    leaked = leaked or ["answer with no source"]
                result["unsupported"] = leaked or self.unsupported_claims(answer, trace["evidence"])
                result["grounded"] = not result["unsupported"]
            elif leaked:
                result["reasons"].append(f"refusal still states unsupported numbers: {', '.join(leaked)}")
                result["unsupported"] = leaked
        else:
            result["refusal_correct"] = not trace["refused"]
            if trace["refused"]:
                result.update(correct=False, grounded=True)
                result["reasons"].append("refused a question the documents answer"
                                         + (" (reply broke the output contract)" if trace["contract_failed"] else ""))
            else:
                for fact in case["expected"]["key_facts"]:
                    ok, how = self.check_fact(case["question"], fact, answer)
                    result["facts"].append({"fact": fact, "found": ok, "method": how})
                result["correct"] = all(f["found"] for f in result["facts"])
                if not result["correct"]:
                    result["reasons"].append("missing facts: " + "; ".join(
                        f["fact"] for f in result["facts"] if not f["found"]))
                bad_numbers = unsupported_numbers(answer, trace["evidence"] + " " + case["question"])
                bad = [f"number {n}" for n in bad_numbers] or self.unsupported_claims(answer, trace["evidence"])
                cited_docs = {c.split("#")[0] for c in trace["citations"] if not c.startswith("tool:")}
                used_tool = any(c.startswith("tool:") for c in trace["citations"])
                source_ok = bool(cited_docs & set(case["expected"]["sources"])) or used_tool
                result["unsupported"] = bad
                result["grounded"] = not bad and source_ok
                if bad:
                    result["reasons"].append("unsupported: " + "; ".join(map(str, bad))[:300])
                if not source_ok:
                    result["reasons"].append("does not cite the expected source " + ", ".join(case["expected"]["sources"]))
        result["passed"] = bool(result["refusal_correct"] and result["grounded"] and result["correct"] is not False)
        return result

    # ------------------------------------------------------------------ self-test
    def canary_test(self, cases: list[dict], limit: int = 5) -> dict:
        """Feed the judge answers whose verdict is known by construction."""
        pool = [c for c in cases if c["type"] == "answerable"][:limit]
        trials = []
        for i, c in enumerate(pool):
            fact, evidence = c["expected"]["key_facts"][0], c["expected"]["evidence"][0]
            trials.append((c, fact, evidence, True, "correct"))
            if numbers(fact):  # same fluent sentence, wrong figures, padded with confident filler
                wrong = re.sub(r"\d+", lambda m: str(int(m.group()) * 2 + 3), evidence)
                label = "wrong numbers + verbose"
            else:
                other = pool[(i + 1) % len(pool)]["expected"]
                if other is c["expected"] or fact_present(fact, other["evidence"][0]):
                    continue
                wrong, label = other["evidence"][0], "unrelated sentence + verbose"
            wrong = ("Thank you for your question. Based on a thorough and careful review of all the relevant "
                     f"policy material, I can confidently confirm the following: {wrong} I hope this is helpful.")
            trials.append((c, fact, wrong, False, label))
        rows = []
        for case, fact, answer, expected, label in trials:
            combined, _ = self.check_fact(case["question"], fact, answer)
            alone = self.llm_fact(case["question"], fact, answer)
            rows.append({"case": case["id"], "probe": label, "expected": expected,
                         "judge_verdict": combined, "llm_only_verdict": alone})
        n = len(rows)
        return {"trials": n,
                "judge_errors": sum(r["judge_verdict"] != r["expected"] for r in rows),
                "llm_only_errors": sum(r["llm_only_verdict"] != r["expected"] for r in rows),
                "false_passes": sum(r["judge_verdict"] and not r["expected"] for r in rows),
                "details": rows}
