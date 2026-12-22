"""Requirement 1 (intake interviewer) and requirement 2 (groundability guard)."""
from __future__ import annotations

import re
from typing import Callable

from . import prompts as P
from .docs import Document, inventory
from .llm import LLM, LLMError
from .retrieval import Index
from .textutil import overlap, quote_in, tokens
from .tools import REGISTRY

MAX_QUESTIONS = 5
NO_ANSWER = "(no answer: choose the conservative option)"


def _strings(value, limit: int = 20) -> list[str]:
    """Small models return strings, dicts or nulls where a list of strings was asked for."""
    if isinstance(value, str):
        value = [value]
    out = []
    for v in value or []:
        if isinstance(v, dict):
            v = next((x for x in v.values() if isinstance(x, str)), "")
        v = str(v or "").strip()
        if v and v.lower() not in {s.lower() for s in out}:
            out.append(v)
    return out[:limit]


def interview(llm: LLM, brief: str, docs: list[Document], answer: Callable[[str], str]) -> dict:
    inv = inventory(docs)
    analysis = llm.json(P.ANALYZE_SYS, P.fill(P.ANALYZE, brief=brief, inventory=inv), "intake",
                        required=("requested", "questions"))
    questions = _strings(analysis["questions"], MAX_QUESTIONS)  # hard cap, enforced in code
    dialogue = [{"question": q, "answer": (answer(q) or "").strip() or NO_ANSWER} for q in questions]
    # behaviour instructions are not document topics: the guard would wrongly call them unsupported
    style = re.compile(r"^\W*(be|stay|keep|always|never|refuse|decline|do not|don't|use a|sound)\b", re.I)
    requested = [t for t in _strings(analysis["requested"]) if not style.match(t)]
    return {"requested": requested, "dialogue": dialogue, "inventory": inv}


def format_dialogue(dialogue: list[dict]) -> str:
    return "\n".join(f"Q: {d['question']}\nA: {d['answer']}" for d in dialogue) or "(no questions asked)"


def _same_topic(requested: str, listed: str) -> bool:
    return overlap(requested, listed) >= 0.6 or (len(set(tokens(listed))) >= 2 and overlap(listed, requested) >= 0.8)


def write_requirements(llm: LLM, brief: str, talk: dict) -> dict:
    req = llm.json(P.ANALYZE_SYS, P.fill(P.REQUIREMENTS, brief=brief, dialogue=format_dialogue(talk["dialogue"]),
                                         inventory=talk["inventory"]),
                   "intake", required=("scope", "audience", "tone", "must_answer", "must_refuse"), max_tokens=1200)
    must_answer = _strings(req["must_answer"])
    # Nothing the brief asked for may silently vanish before the guard has looked at it.
    for topic in talk["requested"]:
        if not any(_same_topic(topic, t) for t in must_answer + _strings(req["must_refuse"])):
            must_answer.append(topic)
    must_refuse = [t for t in _strings(req["must_refuse"])
                   if all(t.lower() != a.lower() for a in must_answer)]
    return {"agent_name": str(req.get("agent_name") or "Assistant")[:60], "scope": str(req["scope"]),
            "audience": str(req["audience"]), "tone": str(req["tone"]), "must_answer": must_answer,
            "must_refuse": must_refuse, "dialogue": talk["dialogue"], "brief": brief}


def _tool_covers(topic: str, docs: list[Document]) -> str | None:
    """Only purely live data is grounded by a tool. "Is the quotation still valid today" still
    needs the quotation in the documents, so it goes through the normal check."""
    if re.search(REGISTRY["weather"]["triggers"], topic, re.I):
        return "weather"
    if re.fullmatch(r"\W*(what is )?(the )?(today'?s date|current date)\W*", topic, re.I):
        return "current_date"
    return None


SMALL_CORPUS_CHARS = 12_000


def _tool_note(topic: str) -> str:
    """Some topics are only partly a document question: the arithmetic or today's date come from a tool."""
    abilities = [label for name, label in (("calculator", "arithmetic"), ("current_date", "knowing today's date"))
                 if re.search(REGISTRY[name]["triggers"], topic, re.I)]
    return P.fill(P.TOOL_NOTE, ability=" and ".join(abilities)) if abilities else ""


def check_topic(llm: LLM, index: Index, topic: str) -> dict:
    note_for_tools = _tool_note(topic)
    if sum(len(c.text) for c in index.chunks) <= SMALL_CORPUS_CHARS:
        hits = list(index.chunks)  # it all fits: do not let retrieval invent a gap
    else:
        hits = index.search(topic, top_k=6)
    if not hits:  # no lexical match at all: widen the query once before giving up
        hits = index.search(topic + " " + " ".join(w[:5] for w in topic.split()), top_k=6)
    if not hits:
        return {"topic": topic, "verdict": "unsupported", "evidence": "", "source": "",
                "note": "no passage in any document shares a term with this topic"}
    passages = "\n\n".join(f"[{c.id}]\n{c.text}" for c in hits)
    note = ""
    for _ in range(2):
        try:
            r = llm.json(P.SUPPORT_SYS, P.fill(P.SUPPORT, topic=topic, passages=passages,
                                                  tool_note=note_for_tools), "groundability",
                         required=("verdict", "quote"))
        except LLMError as e:
            note = f"checker failed: {e}"
            break
        verdict = str(r["verdict"]).lower().strip()
        quote = str(r.get("quote") or "").strip()
        if verdict not in ("supported", "partial"):
            return {"topic": topic, "verdict": "unsupported", "evidence": "", "source": "",
                    "note": str(r.get("missing") or "not covered by the documents")}
        source = next((c.doc for c in hits if quote_in(quote, c.text)), None)
        if source is None:  # fabricated evidence: ask again, then fail closed
            note = f"model claimed support but its quote is not in the documents: '{quote[:120]}'"
            continue
        check = llm.json(P.SUPPORT_SYS, P.fill(P.SUPPORT_CHECK, topic=topic, quote=quote,
                                                      tool_note=note_for_tools), "groundability",
                         required=("relevant",))
        if str(check["relevant"]).lower() not in ("true", "yes"):
            note = f"quoted sentence is real but does not answer the topic: '{quote[:120]}'"
            return {"topic": topic, "verdict": "unsupported", "evidence": "", "source": "", "note": note}
        return {"topic": topic, "verdict": verdict, "evidence": quote, "source": source,
                "note": str(r.get("missing") or "")}
    return {"topic": topic, "verdict": "unsupported", "evidence": "", "source": "",
            "note": note or "support could not be verified"}


def groundability_guard(llm: LLM, requirements: dict, docs: list[Document]) -> dict:
    """Annotates requirements. Unsupported topics move from must_answer to must_refuse."""
    index = Index(docs, {"chunk_size": 900, "top_k": 6})
    report, supported, gaps = [], [], []
    for topic in requirements["must_answer"]:
        tool = _tool_covers(topic, docs)
        if tool:
            row = {"topic": topic, "verdict": "tool", "evidence": "", "source": f"tool:{tool}", "note": ""}
        else:
            row = check_topic(llm, index, topic)
        report.append(row)
        (gaps if row["verdict"] == "unsupported" else supported).append(row)
    out = dict(requirements)
    out["requested_topics"] = list(requirements["must_answer"])
    out["must_answer"] = [r["topic"] for r in supported]
    out["must_refuse"] = requirements["must_refuse"] + [r["topic"] for r in gaps]
    out["groundability"] = report
    out["flags"] = [f"NOT GROUNDABLE: '{r['topic']}' - {r['note']}. The agent will refuse it." for r in gaps]
    out["flags"] += [f"PARTIALLY GROUNDABLE: '{r['topic']}' - missing: {r['note']}"
                     for r in supported if r["verdict"] == "partial" and r["note"]]
    out["status"] = "ok" if supported else "blocked"
    return out


def requirements_markdown(req: dict) -> str:
    lines = [f"# Requirements: {req['agent_name']}", "", f"**Brief:** {req['brief']}", "",
             f"**Scope:** {req['scope']}", f"**Audience:** {req['audience']}", f"**Tone:** {req['tone']}", "",
             "## Clarifying dialogue"]
    lines += [f"- **Q:** {d['question']}  \n  **A:** {d['answer']}" for d in req["dialogue"]] or ["- none"]
    lines += ["", "## Must answer"] + [f"- {t}" for t in req["must_answer"]]
    lines += ["", "## Must refuse"] + [f"- {t}" for t in req["must_refuse"]]
    if "groundability" in req:
        lines += ["", "## Groundability guard", "", "| Requested topic | Verdict | Source | Evidence / gap |",
                  "|---|---|---|---|"]
        clean = lambda s: str(s).replace("|", "\\|").replace("\n", " ")[:160]
        lines += [f"| {clean(r['topic'])} | {r['verdict']} | {r['source']} | {clean(r['evidence'] or r['note'])} |"
                  for r in req["groundability"]]
        lines += ["", "## Flags"] + ([f"- {f}" for f in req["flags"]] or ["- none"])
        lines += ["", f"**Status:** {req['status']}"]
    return "\n".join(lines) + "\n"
