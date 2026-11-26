"""The factory: brief + folder -> requirements -> agent -> evals -> optimize -> report.
Every artifact is written as soon as it exists, so an interrupted run still leaves evidence."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

from .docs import load_folder
from .evalgen import EvalGenerator, coverage_warnings
from .generator import generate_agent
from .intake import groundability_guard, interview, requirements_markdown, write_requirements
from .judge import Judge
from .llm import LLM, LLMError
from .optimizer import MAX_ITERATIONS, Optimizer, classify
from .report import changelog_markdown, final_report, scorecard_markdown, summarize
from .runtime import Agent


def apply_edits(llm: LLM, original: dict, edited: dict, docs) -> dict:
    """Human checkpoint. The requester may edit anything, but a topic they ADD must still pass the
    groundability guard: approval is not evidence that the documents cover it."""
    out = dict(original)
    for key in ("agent_name", "scope", "audience", "tone"):
        out[key] = str(edited[key])
    for key in ("must_answer", "must_refuse"):
        if not isinstance(edited[key], list):
            raise ValueError(f"{key} must be a list")
        out[key] = [str(x).strip() for x in edited[key] if str(x).strip()]
    added = [t for t in out["must_answer"] if t not in original["must_answer"]]
    if added:
        check = groundability_guard(llm, {**out, "must_answer": added, "must_refuse": []}, docs)
        out["must_answer"] = [t for t in out["must_answer"] if t not in added] + check["must_answer"]
        out["must_refuse"] = out["must_refuse"] + check["must_refuse"]
        out["groundability"] = original["groundability"] + check["groundability"]
        out["flags"] = original["flags"] + check["flags"]
    out["status"] = "ok" if out["must_answer"] else "blocked"
    out["human_checkpoint"] = "edited" if any(out[k] != original[k] for k in
                                              ("agent_name", "scope", "audience", "tone",
                                               "must_answer", "must_refuse")) else "approved unchanged"
    return out


class Factory:
    def __init__(self, llm: LLM, out: str | Path, log: Callable[[str], None] = print):
        self.llm, self.out, self._log = llm, Path(out), log
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "run.log").write_text("", encoding="utf-8")

    def log(self, message: str):
        line = f"[{self.llm.budget.snapshot()['seconds']:>7}s] {message}"
        with open(self.out / "run.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        self._log(line)

    def save(self, name: str, content):
        path = self.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not isinstance(content, str):
            content = json.dumps(content, indent=2, ensure_ascii=False)
        path.write_text(content, encoding="utf-8")

    # ------------------------------------------------------------ stages
    def requirements(self, brief: str, docs_folder: str | Path, answer: Callable[[str], str]) -> tuple[dict, list]:
        docs, warnings = load_folder(docs_folder)
        target = self.out / "docs"
        if target.resolve() != Path(docs_folder).resolve():
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(docs_folder, target)
        for w in warnings:
            self.log(f"WARNING {w}")
        self.save("brief.txt", brief)
        self.log(f"1/5 intake: {len(docs)} documents")
        talk = interview(self.llm, brief, docs, answer)
        req = write_requirements(self.llm, brief, talk)
        self.log("2/5 groundability guard")
        req = groundability_guard(self.llm, req, docs)
        req["document_warnings"] = warnings
        self.save_requirements(req)
        for flag in req["flags"]:
            self.log("  " + flag)
        return req, docs

    def save_requirements(self, req: dict):
        self.save("requirements.json", req)
        self.save("requirements.md", requirements_markdown(req))

    def evaluate(self, definition: dict, docs, cases: list[dict], judge: Judge) -> list[dict]:
        agent = Agent(definition, docs, self.llm)
        results, errors = [], 0
        for case in cases:
            try:
                trace = agent.ask(case["question"])
                result = judge.score(case, trace)
                if not result["passed"]:
                    result["category"], result["why"] = classify(case, result, trace["evidence"])
                    result["should_refuse"] = case["should_refuse"]
                errors = 0
            except LLMError as e:
                errors += 1
                if errors >= 3:
                    raise
                result = {"id": case["id"], "type": case["type"], "split": case["split"], "question": case["question"],
                          "answer": "", "refused": False, "passed": False, "grounded": None, "correct": None,
                          "refusal_correct": None, "reasons": [str(e)], "unsupported": [], "citations": [],
                          "category": "infrastructure_error", "why": "model call failed",
                          "should_refuse": case["should_refuse"]}
            results.append(result)
        return results

    def build(self, req: dict, docs) -> dict:
        if req["status"] == "blocked":
            self.log("BLOCKED: no requested topic is supported by the documents. No agent generated.")
            self.save("report.md", f"# Quality report: {req['agent_name']}\n\n**BLOCKED at the requirements stage.** "
                      "The documents support none of the requested topics, so generating an agent would only "
                      "produce hallucinations.\n\n" + "\n".join(f"- {f}" for f in req["flags"]) + "\n")
            return {"status": "blocked", "flags": req["flags"]}

        self.log("3/5 generating agent definition")
        agent = generate_agent(self.llm, req, docs)
        self.save("agent_v1.json", agent)
        self.save("agent.json", agent)
        self.log(f"  tools: {agent['tools'] or 'none'}")

        self.log("4/5 generating eval set")
        generator = EvalGenerator(self.llm, req, docs, self.log)
        cases = generator.generate()
        self.save("eval_set.json", cases)
        self.save("eval_rejected.json", generator.rejected)
        warnings = coverage_warnings(cases) + req.get("document_warnings", [])
        dev = [c for c in cases if c["split"] == "dev"]
        holdout = [c for c in cases if c["split"] == "holdout"]
        self.log(f"  {len(cases)} cases ({len(dev)} dev, {len(holdout)} holdout), "
                 f"{len(generator.rejected)} candidates rejected")
        if not dev or not holdout:
            raise LLMError("eval generation produced too few verified cases to test the agent; see eval_rejected.json")

        self.log("5/5 critic-optimizer loop")
        judge = Judge(self.llm)
        canary = judge.canary_test(cases)
        self.save("judge_selftest.json", canary)
        self.log(f"  judge self-test: {canary['judge_errors']}/{canary['trials']} errors")

        best = agent
        best_results = self.evaluate(best, docs, dev, judge)
        holdout_first = self.evaluate(agent, docs, holdout, judge)
        self.save("iterations/iter_0_results.json", best_results)
        self.save("iterations/holdout_first.json", holdout_first)
        rows = [{"label": "0 (first draft)", "decision": "-", "summary": summarize(best_results)}]
        changes: list[dict] = []
        self.log(f"  iteration 0: dev {rows[0]['summary']['passed']}/{len(dev)}")

        optimizer = Optimizer(self.llm, docs, dev, cases)
        stop, flat, last_cost = f"reached the maximum of {MAX_ITERATIONS} iterations", 0, 0
        for i in range(1, MAX_ITERATIONS + 1):
            failures = [r for r in best_results if not r["passed"] and r["category"] != "infrastructure_error"]
            if not failures:
                stop = "every dev case passes"
                break
            budget = self.llm.budget
            reason = budget.exhausted()
            if not reason and budget.max_tokens and budget.tokens + last_cost > budget.max_tokens:
                reason = "the remaining token budget is smaller than the previous iteration's cost"
            if reason:
                stop = reason
                break
            before_tokens = budget.tokens
            try:
                change = optimizer.propose(best, failures)
                if change is None:
                    stop = "no untried targeted fix applies to the remaining failures"
                    break
                candidate = change.pop("agent")
                self.log(f"  iteration {i}: {change['kind']} fix for {change['category']}")
                results = self.evaluate(candidate, docs, dev, judge)
            except LLMError as e:
                stop = f"model calls failed during iteration {i}: {e}"
                break
            last_cost = budget.tokens - before_tokens
            old = {r["id"]: r["passed"] for r in best_results}
            fixed = [r["id"] for r in results if r["passed"] and not old[r["id"]]]
            broken = [r["id"] for r in results if not r["passed"] and old[r["id"]]]
            newly_unsafe = [r["id"] for r in results if r["id"] in broken and r["type"] == "out_of_scope"]
            before, after = sum(old.values()), sum(r["passed"] for r in results)
            if after > before and len(newly_unsafe) == 0:
                decision, why = "kept", "more dev cases pass and no refusal case regressed"
                best, best_results, flat = candidate, results, 0
            else:
                decision, flat = "reverted", flat + 1
                why = (f"broke refusal case(s) {', '.join(newly_unsafe)}" if newly_unsafe
                       else "did not increase the number of passing dev cases")
            changes.append({"iteration": i, **change, "before": f"{before}/{len(dev)}",
                            "after": f"{after}/{len(dev)}", "fixed": fixed, "broken": broken,
                            "decision": decision, "decision_reason": why, "tokens": last_cost})
            rows.append({"label": str(i), "decision": decision, "summary": summarize(results)})
            self.save(f"iterations/iter_{i}_results.json", results)
            self.save(f"iterations/agent_iter_{i}.json", candidate)
            self.save("change_log.json", changes)
            self.log(f"  iteration {i}: dev {after}/{len(dev)} -> {decision}")
            if flat >= 2:
                stop = "two iterations in a row did not pay for themselves"
                break

        changed = best["version"] != agent["version"]
        holdout_final = self.evaluate(best, docs, holdout, judge) if changed else holdout_first
        self.save("agent.json", best)
        self.save("iterations/holdout_final.json", holdout_final)
        self.save("change_log.json", changes)
        self.save("change_log.md", changelog_markdown(changes))
        self.save("scorecard.json", {"iterations": rows, "holdout_first": summarize(holdout_first),
                                     "holdout_final": summarize(holdout_final), "stop_reason": stop,
                                     "budget": self.llm.budget.snapshot()})
        self.save("scorecard.md", scorecard_markdown(rows))
        self.save("report.md", final_report(
            agent=best, requirements=req, cases=cases, rows=rows, changes=changes, final=best_results,
            holdout_first=holdout_first, holdout_final=holdout_final, canary=canary, warnings=warnings,
            rejected=generator.rejected, budget=self.llm.budget.snapshot(), stop_reason=stop))
        final = summarize(holdout_final)
        self.log(f"done: holdout {final['passed']}/{final['total']}. Report: {self.out / 'report.md'}")
        return {"status": "ok", "agent": best, "stop_reason": stop}
