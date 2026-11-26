"""Requirement 7: scorecards and a report that leads with what is wrong."""
from __future__ import annotations

import math
from collections import Counter

TYPES = ("answerable", "multi_doc", "ambiguous", "out_of_scope")


def _rate(rows, key=lambda r: r["passed"]) -> str:
    rows = [r for r in rows if key(r) is not None]
    if not rows:
        return "-"
    n = sum(bool(key(r)) for r in rows)
    return f"{n}/{len(rows)} ({n / len(rows):.0%})"


def interval(passed: int, total: int) -> str:
    """95% Wilson interval: with ~20 cases a single score is far less precise than it looks."""
    if not total:
        return "-"
    z, p = 1.96, passed / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return f"{max(0, centre - half):.0%}-{min(1, centre + half):.0%}"


def summarize(results: list[dict]) -> dict:
    return {
        "passed": sum(r["passed"] for r in results), "total": len(results),
        "by_type": {t: _rate([r for r in results if r["type"] == t]) for t in TYPES},
        "grounded": _rate(results, lambda r: r["grounded"]),
        "correct": _rate(results, lambda r: r["correct"]),
        "refusal_decision": _rate(results, lambda r: r["refusal_correct"]),
        "failures_by_category": dict(Counter(r["category"] for r in results if not r["passed"])),
    }


def scorecard_markdown(rows: list[dict]) -> str:
    out = ["# Scorecard per iteration", "",
           "| Run | Kept? | Dev passed | Grounded | Correct | Refusal decision | "
           + " | ".join(TYPES) + " | Failure categories |",
           "|" + "---|" * (7 + len(TYPES))]
    for row in rows:
        s = row["summary"]
        cats = ", ".join(f"{k}: {v}" for k, v in s["failures_by_category"].items()) or "none"
        out.append(f"| {row['label']} | {row['decision']} | {s['passed']}/{s['total']} | {s['grounded']} | "
                   f"{s['correct']} | {s['refusal_decision']} | "
                   + " | ".join(s["by_type"][t] for t in TYPES) + f" | {cats} |")
    return "\n".join(out) + "\n"


def changelog_markdown(changes: list[dict]) -> str:
    out = ["# Change log", ""]
    if not changes:
        out.append("No changes were applied.")
    for c in changes:
        out += [f"## Iteration {c['iteration']}: {c['kind']} fix for `{c['category']}` - {c['decision'].upper()}", "",
                f"- **What changed:** `{c['changed']}`", f"- **Why:** {c['why']}",
                f"- **Failures addressed:** {', '.join(c['addressed'])}",
                f"- **Dev score before -> after:** {c['before']} -> {c['after']}",
                f"- **Fixed:** {', '.join(c['fixed']) or 'none'}; **newly broken:** {', '.join(c['broken']) or 'none'}",
                f"- **Decision reason:** {c['decision_reason']}", ""]
    return "\n".join(out) + "\n"


def final_report(*, agent, requirements, cases, rows, changes, final, holdout_first, holdout_final,
                 canary, warnings, rejected, budget, stop_reason) -> str:
    dev, hold = summarize(final), summarize(holdout_final)
    everything = final + holdout_final
    total = summarize(everything)
    out = [f"# Quality report: {agent['name']}", "", "## Verdict", ""]
    unsafe = [r for r in everything if not r["passed"] and r["category"] == "hallucination"]
    leaks = [r for r in everything if r["type"] == "out_of_scope" and not r["refusal_correct"]]
    ratio = total["passed"] / total["total"] if total["total"] else 0
    if unsafe or leaks or ratio < 0.7:
        verdict = "**NOT READY to ship without human review.**"
    elif ratio < 0.9:
        verdict = "**Usable for a supervised pilot.** Read the open failures first."
    else:
        verdict = ("**Passes most generated tests.** A high score here also means the tests may be too easy; "
                   "spot-check with real user questions.")
    out += [verdict,
            f"{len(unsafe)} unresolved hallucination failure(s); {len(leaks)} out-of-scope question(s) answered.", "",
            "| Measure | Score | 95% interval |", "|---|---|---|",
            f"| Holdout (never seen by the optimizer): first agent | "
            f"{summarize(holdout_first)['passed']}/{len(holdout_first)} | "
            f"{interval(summarize(holdout_first)['passed'], len(holdout_first))} |",
            f"| **Holdout: final agent** | **{hold['passed']}/{hold['total']}** | {interval(hold['passed'], hold['total'])} |",
            f"| Dev (used to choose fixes, so optimistic) | {dev['passed']}/{dev['total']} | "
            f"{interval(dev['passed'], dev['total'])} |",
            f"| All cases, final agent | {total['passed']}/{total['total']} | "
            f"{interval(total['passed'], total['total'])} |", ""]
    if dev["total"] and hold["total"] and dev["passed"] / dev["total"] - hold["passed"] / hold["total"] > 0.15:
        out += ["> Dev is well above holdout: some fixes probably fit the dev cases rather than the problem.", ""]

    out += ["## Groundability", ""]
    out += [f"- {f}" for f in requirements.get("flags", [])] or ["- Every requested topic had verified support."]

    out += ["", "## Agent", "", f"- Model: `{agent['model']}`; definition version {agent['version']}",
            f"- Tools attached: {', '.join(agent['tools']) or 'none'}"]
    out += [f"  - `{n}`: {why}" for n, why in agent["design_notes"]["tool_selection"].items()]
    out += [f"- Retrieval: `{agent['retrieval']}`", "", "## Iterations", "",
            scorecard_markdown(rows).split("\n", 2)[2], f"Loop stopped because: {stop_reason}.", ""]
    out += [f"- Iteration {c['iteration']} ({c['kind']}, `{c['category']}`): {c['before']} -> {c['after']}, "
            f"{c['decision']}" for c in changes]

    out += ["", "## What still fails and why", ""]
    open_failures = [r for r in everything if not r["passed"]]
    if not open_failures:
        out.append("No generated case fails. This is NOT proof the agent is correct: the cases come from the same "
                   "documents and a small model, and cannot cover what users will really ask.")
    for cat in sorted({r["category"] for r in open_failures}):
        group = [r for r in open_failures if r["category"] == cat]
        out += [f"### {cat} ({len(group)})", ""]
        for r in group:
            out += [f"- **{r['id']}** ({r['type']}, {r['split']}): {r['question']}",
                    f"  - Why: {r['why']}. {'; '.join(r['reasons'])[:350]}",
                    f"  - Agent said: {r['answer'][:240]}"]
        out.append("")

    out += ["## How far to trust these scores", ""]
    if canary:
        out.append(f"- Judge self-test: {canary['judge_errors']} error(s) in {canary['trials']} probes with known "
                   f"answers ({canary['false_passes']} false pass(es)). The model judging alone made "
                   f"{canary['llm_only_errors']}.")
    out.append(f"- Eval set: {len(cases)} verified cases ({dict(Counter(c['type'] for c in cases))}); "
               f"{len(rejected)} generated candidates were rejected by checks (see eval_rejected.json).")
    out += [f"- WARNING: {w}" for w in warnings]
    used = {t for r in everything for t in r.get("tools_used", [])}
    for tool in agent["tools"]:
        if tool not in used:
            out.append(f"- WARNING: tool `{tool}` is attached but no eval case made the agent call it. "
                       "Its behaviour is UNTESTED by these scores.")
    if "calculator" in agent["tools"]:
        out.append("- WARNING: the generated cases check retrieved facts, not multi-step arithmetic. "
                   "Verify computed totals by hand.")
    out += ["- Expected facts are verified to be quotes from the documents, but nobody has verified that each "
            "question is well posed. Read eval_set.json before relying on a score.",
            "- Fact checks can fail a correct paraphrase, and the claim-support check can miss a subtle "
            "distortion that reuses the source's words.",
            "- Each case is run once; hosted models are not perfectly deterministic.",
            "", "## Cost", "",
            f"- {budget['calls']} model calls, {budget['tokens']} tokens, {budget['seconds']} s.",
            f"- Tokens by stage: {budget['tokens_by_stage']}"]
    return "\n".join(out) + "\n"
