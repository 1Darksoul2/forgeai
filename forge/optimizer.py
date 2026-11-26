"""Requirement 6: classify every failure, apply ONE targeted fix, re-run, keep it
only if the evidence says it helped."""
from __future__ import annotations

import copy
from collections import Counter

from . import prompts as P
from .docs import Document
from .generator import render_system_prompt
from .intake import _strings
from .llm import LLM, LLMError
from .retrieval import Index
from .textutil import fact_present, numbers, overlap, quote_in

MAX_ITERATIONS = 3
CATEGORIES = ("retrieval_miss", "hallucination", "wrong_refusal", "prompt_defect")

FALLBACK_RULES = {
    "wrong_refusal": "Before refusing, re-read every CONTEXT passage. If any passage or table row answers the "
                     "question, even in different words, answer it and cite that passage.",
    "hallucination": "Before answering, check that every name, number and condition appears in a cited passage or "
                     "tool result. If one does not, remove it; if nothing is left, refuse.",
    "prompt_defect": "State every figure, condition and exception from the passages that bears on the question, "
                     "check all passages for a second relevant part, and cite each one you used.",
    "scope": "Before answering, check the question against MUST REFUSE and the scope. A related passage is not "
             "enough: refuse unless the exact thing asked is stated.",
}


def _has_evidence(fact: str, quote: str, text: str) -> bool:
    return quote_in(quote, text) or fact_present(fact, text)


def evidence_shown(case: dict, text: str) -> bool:
    exp = case["expected"]
    quotes = exp["evidence"] if len(exp["evidence"]) == len(exp["key_facts"]) else None
    if quotes:  # one quote per fact (two-document cases): every half must be present
        return all(_has_evidence(f, q, text) for f, q in zip(exp["key_facts"], quotes))
    return any(quote_in(q, text) for q in exp["evidence"]) or all(fact_present(f, text) for f in exp["key_facts"])


def classify(case: dict, result: dict, trace_evidence: str) -> tuple[str, str]:
    """Decided from the execution trace, not by asking a model what went wrong."""
    if case["should_refuse"]:
        if result["unsupported"]:
            return "hallucination", "answered an out-of-scope question with unsupported content"
        return "prompt_defect", "scope rule not applied: answered from a related passage instead of refusing"
    if not evidence_shown(case, trace_evidence):
        return "retrieval_miss", "the passage with the expected fact never reached the model"
    if result["refused"]:
        return "wrong_refusal", "the evidence was in context but the agent refused"
    if result["unsupported"]:
        return "hallucination", "stated content not backed by the evidence it was shown"
    return "prompt_defect", "evidence was in context but the answer was incomplete, wrong or mis-cited"


def retrieval_recall(docs: list[Document], config: dict, cases: list[dict]) -> tuple[float, int]:
    """Offline and free: how many answerable cases get their evidence retrieved?"""
    index = Index(docs, config)
    answerable = [c for c in cases if not c["should_refuse"]]
    hit, size = 0, 0
    for c in answerable:
        text = "\n\n".join(x.text for x in index.search(c["question"]))
        size += len(text)
        hit += evidence_shown(c, text)
    return (hit / len(answerable) if answerable else 1.0), size // max(1, len(answerable))


def retrieval_fix(docs, config: dict, cases: list[dict]) -> tuple[dict | None, str]:
    base, _ = retrieval_recall(docs, config, cases)
    options = {
        "top_k +2": {"top_k": min(config["top_k"] + 2, 10)},
        "top_k +4": {"top_k": min(config["top_k"] + 4, 12)},
        "reserve one slot per document": {"per_doc_min": 1},
        "include neighbouring chunks": {"neighbors": 1},
        "larger chunks": {"chunk_size": min(int(config["chunk_size"] * 1.5), 1600), "chunk_overlap": 200},
        "smaller chunks, more of them": {"chunk_size": max(int(config["chunk_size"] * 0.65), 300),
                                         "top_k": min(config["top_k"] + 3, 10)},
    }
    trials = []
    for label, change in options.items():
        new = {**config, **change}
        if new == config:
            continue
        recall, size = retrieval_recall(docs, new, cases)
        if recall > base + 1e-9 and size <= 9000:
            trials.append((-recall, size, label, new))
    if not trials:
        return None, f"no retrieval setting raises offline recall above {base:.0%}"
    recall, size, label, new = min(trials, key=lambda t: t[:2])
    return new, f"{label}: offline evidence recall {base:.0%} -> {-recall:.0%} (about {size} context chars)"


def leaks_answers(rule: str, cases: list[dict]) -> str | None:
    """A rule that smuggles test answers into the prompt would fake an improvement."""
    for c in cases:
        for fact in c["expected"]["key_facts"]:
            if (len(fact) > 3 and quote_in(fact, rule, min_words=1)) or \
                    (any(len(n) > 1 for n in numbers(fact)) and numbers(fact) <= numbers(rule)):
                return f"contains an expected fact ({fact})"
        if len(c["question"].split()) > 4 and overlap(c["question"], rule) >= 0.7:
            return "restates a test question"
    if len(rule) > 400:
        return "too long"
    return None


class Optimizer:
    def __init__(self, llm: LLM, docs: list[Document], dev_cases: list[dict], all_cases: list[dict]):
        self.llm, self.docs, self.dev, self.all = llm, docs, dev_cases, all_cases
        self.tried: set[tuple] = set()

    def _llm_rules(self, agent: dict, category: str, failures: list[dict]) -> tuple[list[str], str]:
        shown = "\n".join(f"- Q: {f['question']}\n  got: {f['answer'][:200]}\n  problem: {f['why']}; "
                          f"{'; '.join(f['reasons'])[:250]}" for f in failures[:5])
        notes = []
        try:
            r = self.llm.json(P.OPTIMIZER_SYS, P.fill(P.OPTIMIZER_RULE, prompt=agent["system_prompt"],
                                                      category=category, failures=shown),
                              "optimizer", required=("rules",))
        except LLMError as e:
            if "valid JSON" not in str(e):
                raise
            return [], "model gave no usable rules"
        rules = []
        for rule in _strings(r["rules"], 2):
            problem = leaks_answers(rule, self.all)
            if problem:
                notes.append(f"rejected rule '{rule[:80]}': {problem}")
            elif all(overlap(rule, old) < 0.8 for old in agent["prompt_parts"]["rules"]):
                rules.append(rule)
        return rules, "; ".join([str(r.get("diagnosis", ""))] + notes)

    def propose(self, agent: dict, failures: list[dict]) -> dict | None:
        """Pick the largest failure category that still has an untried fix."""
        counts = Counter(f["category"] for f in failures)
        for category, _ in sorted(counts.items(), key=lambda kv: (-kv[1], CATEGORIES.index(kv[0]))):
            group = [f for f in failures if f["category"] == category]
            new = copy.deepcopy(agent)
            new["version"] = agent["version"] + 1
            if category == "retrieval_miss" and ("retrieval",) not in self.tried:
                config, why = retrieval_fix(self.docs, agent["retrieval"], self.dev)
                if config:
                    changed = {k: [agent["retrieval"][k], v] for k, v in config.items() if agent["retrieval"][k] != v}
                    new["retrieval"] = config
                    return self._change(new, category, group, "retrieval", changed, why, ("retrieval", str(config)))
                self.tried.add(("retrieval",))
            if category == "retrieval_miss":
                continue  # a prompt edit cannot repair a passage that never arrives
            if category == "hallucination" and not agent["guards"]["verify_numbers"] \
                    and ("verify_numbers",) not in self.tried:
                new["guards"]["verify_numbers"] = True
                return self._change(new, category, group, "guard", {"verify_numbers": [False, True]},
                                    "turn on the runtime check that rejects numbers absent from the evidence",
                                    ("verify_numbers",))
            scope = category == "prompt_defect" and sum(f["should_refuse"] for f in group) > len(group) / 2
            key = "scope" if scope else category
            if ("llm_rule", key) not in self.tried:
                rules, why = self._llm_rules(agent, category, group)
                if rules:
                    return self._rules(new, category, group, rules, why, ("llm_rule", key))
                self.tried.add(("llm_rule", key))
            if ("fallback_rule", key) not in self.tried and FALLBACK_RULES[key] not in agent["prompt_parts"]["rules"]:
                return self._rules(new, category, group, [FALLBACK_RULES[key]],
                                   "built-in rule for this failure category", ("fallback_rule", key))
        return None

    def _rules(self, new, category, group, rules, why, key):
        new["prompt_parts"]["rules"] = new["prompt_parts"]["rules"] + rules
        new["system_prompt"] = render_system_prompt(new["prompt_parts"])
        return self._change(new, category, group, "prompt rule", {"rules_added": rules}, why, key)

    def _change(self, agent, category, group, kind, changed, why, key):
        self.tried.add(key)
        return {"agent": agent, "category": category, "kind": kind, "changed": changed, "why": why,
                "addressed": [f["id"] for f in group]}
