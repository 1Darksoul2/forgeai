"""Requirement 4: generate the eval set from the documents.

A small model writes bad test cases often. A bad case silently corrupts every score
after it, so each case must pass code checks before it is admitted, and every
rejection is kept in eval_rejected.json."""
from __future__ import annotations

import itertools
import math
import re
from collections import Counter

from . import prompts as P
from .docs import Chunk, Document, chunk_documents, inventory
from .llm import LLM, LLMError
from .retrieval import Index
from .textutil import fact_present, numbers, overlap, quote_in, tokens

TARGETS = {"answerable": 13, "multi_doc": 4, "ambiguous": 3, "out_of_scope": 8}
MINIMUM = 20
CONTEXT_DEPENDENT = re.compile(r"\b(this|the above|the following|the given|that) (document|passage|text|table|section|row)\b", re.I)


def _as_list(reply: dict | None, key: str) -> list:
    value = (reply or {}).get(key)
    return value if isinstance(value, list) else []


def _is_duplicate(question: str, cases: list[dict]) -> bool:
    a = set(tokens(question))
    for c in cases:
        b = set(tokens(c["question"]))
        if a and b and len(a & b) / len(a | b) > 0.75:
            return True
    return False


def verify_grounding(question: str, evidence: str, facts: list, passage: str) -> tuple[list[str], str]:
    """Returns (usable_facts, rejection_reason)."""
    if not question or len(question.split()) < 4:
        return [], "question too short"
    if CONTEXT_DEPENDENT.search(question):
        return [], "question depends on seeing the passage"
    if not quote_in(evidence, passage):
        return [], "evidence is not an exact quote from the passage"
    good = []
    for f in facts if isinstance(facts, list) else [facts]:
        f = str(f).strip()
        if not f or len(f.split()) > 14:
            continue
        in_evidence = quote_in(f, evidence, min_words=1) or (
            fact_present(f, evidence) and numbers(f) <= numbers(evidence))
        given_away = quote_in(f, question, min_words=1) or (numbers(f) and numbers(f) <= numbers(question)
                                                           and overlap(f, question) >= 0.8)
        if in_evidence and not given_away:
            good.append(f)
    if not good:
        return [], "no key fact is both in the evidence and absent from the question"
    return good[:3], ""


def _spread(chunks: list[Chunk]) -> list[Chunk]:
    """Round-robin over documents, jumping around inside each so coverage is not just page one."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        if len(c.text) > 80:
            by_doc.setdefault(c.doc, []).append(c)
    queues = []
    for items in by_doc.values():
        step = max(1, int(len(items) * 0.382)) | 1
        order, seen = [], set()
        for i in range(len(items) * 2):
            j = (i * step) % len(items)
            if j not in seen:
                seen.add(j)
                order.append(items[j])
        order += [x for i, x in enumerate(items) if i not in seen]
        queues.append(order)
    return [c for group in itertools.zip_longest(*queues) for c in group if c]


def _pairs(chunks: list[Chunk]) -> list[tuple[Chunk, Chunk]]:
    """Chunk pairs from different documents that share rare terms, best first."""
    sets = {c.id: set(tokens(c.text)) for c in chunks}
    df = Counter(t for s in sets.values() for t in s)
    multi = len({c.doc for c in chunks}) > 1
    scored = []
    for a, b in itertools.combinations(chunks, 2):
        if (multi and a.doc == b.doc) or (not multi and abs(int(a.id.split("#")[-1]) - int(b.id.split("#")[-1])) < 2):
            continue
        s = sum(math.log(len(chunks) / df[t]) for t in sets[a.id] & sets[b.id] if len(t) > 2)
        if s > 0:
            scored.append((s, a, b))
    scored.sort(key=lambda x: -x[0])
    used: Counter = Counter()
    out = []
    for _, a, b in scored:
        if used[a.id] < 1 and used[b.id] < 1:
            used.update([a.id, b.id])
            out.append((a, b))
    return out


class EvalGenerator:
    def __init__(self, llm: LLM, req: dict, docs: list[Document], log=print):
        self.llm, self.req, self.docs, self.log = llm, req, docs, log
        self.cases: list[dict] = []
        self.rejected: list[dict] = []
        self.chunks = chunk_documents(docs, 1100, 0)
        self.index = Index(docs, {"chunk_size": 900, "top_k": 6, "per_doc_min": 1})

    def _count(self, kind: str) -> int:
        return sum(c["type"] == kind for c in self.cases)

    def _admit(self, kind: str, question: str, sources=(), facts=(), evidence=(), origin: str = ""):
        if _is_duplicate(question, [c for c in self.cases if kind != "ambiguous" or c["type"] == "ambiguous"]):
            self.rejected.append({"type": kind, "question": question, "reason": "near-duplicate"})
            return
        self.cases.append({"id": "", "type": kind, "question": question.strip(),
                           "should_refuse": kind == "out_of_scope",
                           "expected": {"sources": list(sources), "key_facts": list(facts),
                                        "evidence": list(evidence)},
                           "origin": origin})

    def _ask(self, *args, **kw) -> dict | None:
        try:
            return self.llm.json(*args, **kw)
        except LLMError as e:
            if "never produced valid JSON" not in str(e):
                raise
            self.rejected.append({"type": "?", "question": "", "reason": str(e)})
            return None

    def _asked_facts(self, question: str, facts: list[str]) -> list[str]:
        """Generators pad key facts with details nobody asked for, which fails correct answers."""
        if len(facts) < 2:
            return facts
        listing = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1))
        r = self._ask(P.EVAL_SYS, P.fill(P.EVAL_NEEDED, question=question, facts=listing), "evalgen",
                      required=("needed",), model=self.llm.judge_model)
        picked = {int(n) for n in re.findall(r"\d+", str((r or {}).get("needed", "")))}
        kept = [f for i, f in enumerate(facts, 1) if i in picked]
        return kept or facts[:1]

    def combine_cases(self, target: int):
        """Fallback for two-document cases: merge two already verified questions from different files."""
        base = [c for c in self.cases if c["type"] == "answerable"]
        pairs = [(a, b) for a, b in itertools.combinations(base, 2)
                 if a["expected"]["sources"] != b["expected"]["sources"]]
        pairs.sort(key=lambda p: -overlap(p[0]["question"], p[1]["question"]))  # related questions merge best
        used: set[str] = set()
        attempts = 0
        for a, b in pairs:
            if self._count("multi_doc") >= target or attempts >= target * 3:
                return
            if a["question"] in used or b["question"] in used:
                continue
            attempts += 1
            r = self._ask(P.EVAL_SYS, P.fill(P.EVAL_COMBINE, first=a["question"], second=b["question"]),
                          "evalgen", required=("question",))
            q = str((r or {}).get("question") or "").strip()
            facts = [a["expected"]["key_facts"][0], b["expected"]["key_facts"][0]]
            if (len(q.split()) < 6 or any(quote_in(f, q, min_words=1) for f in facts)
                    or overlap(a["question"], q) < 0.5 or overlap(b["question"], q) < 0.5):
                self.rejected.append({"type": "multi_doc", "question": q,
                                      "reason": "merged question lost a half or gives away an answer"})
                continue
            before = len(self.cases)
            self._admit("multi_doc", q, sorted(a["expected"]["sources"] + b["expected"]["sources"]), facts,
                        [a["expected"]["evidence"][0], b["expected"]["evidence"][0]],
                        f"merged from: {a['question']} + {b['question']}")
            if len(self.cases) > before:
                used.update([a["question"], b["question"]])

    def answerable(self, target: int, passages: list[Chunk], per_passage: int = 1):
        for chunk in passages:
            if self._count("answerable") >= target:
                return
            r = self._ask(P.EVAL_SYS, P.fill(
                P.EVAL_ANSWERABLE, audience=self.req["audience"], topics="; ".join(self.req["must_answer"]),
                doc=chunk.doc, passage=chunk.text, n=per_passage), "evalgen", required=("cases",))
            for c in _as_list(r, "cases")[:per_passage]:
                if not isinstance(c, dict):
                    continue
                q, ev = str(c.get("question", "")).strip(), str(c.get("evidence", "")).strip()
                facts, why = verify_grounding(q, ev, c.get("key_facts") or [], chunk.text)
                if why:
                    self.rejected.append({"type": "answerable", "question": q, "reason": why, "evidence": ev})
                else:
                    self._admit("answerable", q, [chunk.doc], self._asked_facts(q, facts), [ev],
                                f"chunk {chunk.id}")

    def multi_doc(self, target: int):
        for a, b in _pairs(self.chunks)[: target * 4]:
            if self._count("multi_doc") >= target:
                return
            r = self._ask(P.EVAL_SYS, P.fill(P.EVAL_MULTI, doc_a=a.doc, a=a.text, doc_b=b.doc, b=b.text),
                          "evalgen", required=("question",))
            q = str((r or {}).get("question") or "").strip()
            if not q:
                continue
            fa, why_a = verify_grounding(q, str(r.get("evidence_a", "")), [r.get("fact_a", "")], a.text)
            fb, why_b = verify_grounding(q, str(r.get("evidence_b", "")), [r.get("fact_b", "")], b.text)
            if why_a or why_b:
                self.rejected.append({"type": "multi_doc", "question": q, "reason": why_a or why_b})
            elif fa[0].lower() == fb[0].lower():
                self.rejected.append({"type": "multi_doc", "question": q, "reason": "both halves test the same fact"})
            else:
                self._admit("multi_doc", q, sorted({a.doc, b.doc}), [fa[0], fb[0]],
                            [str(r["evidence_a"]), str(r["evidence_b"])], f"chunks {a.id} + {b.id}")

    def ambiguous(self, target: int):
        base = [c for c in self.cases if c["type"] == "answerable"]
        for c in base[1::2] + base[0::2]:
            if self._count("ambiguous") >= target:
                return
            r = self._ask(P.EVAL_SYS, P.fill(P.EVAL_REPHRASE, question=c["question"]), "evalgen",
                          required=("question",), temperature=0.5)
            q = str((r or {}).get("question") or "").strip()
            ids = {n for n in numbers(c["question"])}
            if len(q.split()) < 3 or q.lower() == c["question"].lower() or not ids <= numbers(q):
                self.rejected.append({"type": "ambiguous", "question": q, "reason": "rewrite unchanged or lost identifiers"})
                continue
            e = c["expected"]
            self._admit("ambiguous", q, e["sources"], e["key_facts"], e["evidence"],
                        f"vague rewrite of: {c['question']}")

    def out_of_scope(self, target: int):
        for _ in range(3):
            missing = target - self._count("out_of_scope")
            if missing <= 0:
                return
            avoid = [c["question"] for c in self.cases if c["type"] == "out_of_scope"]
            prompt = P.fill(P.EVAL_OOS, scope=self.req["scope"], refuse="; ".join(self.req["must_refuse"]),
                            inventory=inventory(self.docs, 300), n=missing + 3)
            if avoid:
                prompt += "\nDo not repeat: " + " | ".join(avoid)
            r = self._ask(P.EVAL_SYS, prompt, "evalgen", required=("questions",), max_tokens=1200, temperature=0.4)
            for item in _as_list(r, "questions"):
                if self._count("out_of_scope") >= target:
                    break
                q = str(item.get("question", "") if isinstance(item, dict) else item).strip()
                if len(q.split()) < 4 or re.search(r"\b(this|these|the above) \w*\s?(polic\w+|document|quotation|terms)\b",
                                                   q, re.I):
                    continue
                if not self._is_unanswerable(q):
                    continue
                why = str(item.get("why", "")) if isinstance(item, dict) else ""
                self._admit("out_of_scope", q, origin=why)

    def _is_unanswerable(self, q: str) -> bool:
        """A 'must refuse' case the documents can actually answer would punish a correct agent."""
        refused_topic = any(overlap(t, q) >= 0.7 for t in self.req["must_refuse"])
        hits = self.index.search(q)
        if not hits or refused_topic:
            return True
        r = self._ask(P.EVAL_SYS, P.fill(P.EVAL_ANSWERABILITY, question=q,
                                         passages="\n\n".join(c.text for c in hits)),
                      "evalgen", required=("answerable",), model=self.llm.judge_model)
        if r is None:
            return False
        if str(r["answerable"]).lower() in ("true", "yes") and \
                any(quote_in(str(r.get("quote", "")), c.text) for c in hits):
            self.rejected.append({"type": "out_of_scope", "question": q,
                                  "reason": f"documents answer it: {r.get('quote')}"})
            return False
        return True

    def generate(self) -> list[dict]:
        order = _spread(self.chunks)
        self.log(f"  answerable cases from {len(order)} passages")
        self.answerable(TARGETS["answerable"], order)
        if self._count("answerable") < TARGETS["answerable"]:  # small corpus: more questions per passage
            self.answerable(TARGETS["answerable"], order, per_passage=3)
        self.log("  two-passage cases")
        self.multi_doc(TARGETS["multi_doc"])
        if self._count("multi_doc") < TARGETS["multi_doc"]:
            self.combine_cases(TARGETS["multi_doc"])
        self.log("  ambiguous-phrasing cases")
        self.ambiguous(TARGETS["ambiguous"])
        self.log("  out-of-scope cases")
        self.out_of_scope(TARGETS["out_of_scope"])
        if len(self.cases) < MINIMUM:
            self.log(f"  only {len(self.cases)} verified cases, topping up")
            self.answerable(self._count("answerable") + MINIMUM - len(self.cases), order, per_passage=4)
            if len(self.cases) < MINIMUM:
                self.out_of_scope(self._count("out_of_scope") + MINIMUM - len(self.cases))
        assign_splits(self.cases)
        return self.cases


def assign_splits(cases: list[dict]):
    """Every third case of each type is held out: the optimizer never sees it, so the
    holdout score shows whether fixes generalise or merely fit the dev cases.
    A rewrite stays in the same split as its original to avoid leakage."""
    seen: Counter = Counter()
    split_of = {}
    for i, c in enumerate(cases, 1):
        c["id"] = f"E{i:02d}"
        original = c["origin"].removeprefix("vague rewrite of: ")
        if c["type"] == "ambiguous" and original in split_of:
            c["split"] = split_of[original]
        else:
            seen[c["type"]] += 1
            c["split"] = "holdout" if seen[c["type"]] % 3 == 0 else "dev"
        split_of[c["question"]] = c["split"]


def coverage_warnings(cases: list[dict]) -> list[str]:
    counts = Counter(c["type"] for c in cases)
    out = []
    if len(cases) < MINIMUM:
        out.append(f"Only {len(cases)} cases passed verification (requirement: {MINIMUM}). Scores are weak evidence.")
    for kind in TARGETS:
        if counts[kind] < max(1, TARGETS[kind] // 2):
            out.append(f"Thin coverage: {counts[kind]} '{kind}' cases (target {TARGETS[kind]}).")
    return out
