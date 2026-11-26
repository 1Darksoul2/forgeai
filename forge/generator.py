"""Requirement 3: produce the declarative agent definition."""
from __future__ import annotations

import re

from . import prompts as P
from .docs import Document
from .intake import _strings, format_dialogue
from .llm import LLM
from .retrieval import DEFAULT_CONFIG
from .textutil import numbers, overlap, quote_in
from .tools import REGISTRY

OUTPUT_CONTRACT = {
    "type": "object",
    "required": ["answer", "refused", "citations"],
    "properties": {
        "answer": {"type": "string", "minLength": 1},
        "refused": {"type": "boolean"},
        "citations": {"type": "array", "items": {"type": "string"},
                      "rule": "ids of retrieved passages or 'tool:<name>'; at least one unless refused"},
    },
}


def retrieval_config(docs: list[Document]) -> tuple[dict, list[str]]:
    """Parameters derived from the shape of the corpus; the optimizer may retune them with evidence."""
    cfg, why = dict(DEFAULT_CONFIG), []
    prose = [d for d in docs if d.kind != "csv"]
    total = sum(len(d.text) for d in docs)
    if prose:
        lines = [len(l) for d in prose for l in d.text.splitlines() if len(l.strip()) > 40]
        typical = sorted(lines)[len(lines) // 2] if lines else 200
        cfg["chunk_size"] = 900 if typical > 350 else 700
        why.append(f"chunk_size {cfg['chunk_size']}: median prose line is {typical} chars")
    else:
        cfg["chunk_size"] = 500
        why.append("chunk_size 500: table-only corpus, chunked by whole rows")
    cfg["top_k"] = 4 if total < 60_000 else 6
    why.append(f"top_k {cfg['top_k']}: corpus is {total} chars")
    if len(docs) > 1:
        cfg["per_doc_min"] = 1
        why.append(f"per_doc_min 1: {len(docs)} documents, answers may span files")
    return cfg, why


def select_tools(llm: LLM, req: dict, docs: list[Document]) -> tuple[list[str], dict]:
    """Candidates come from code triggers and from the model; each must survive a gate."""
    request = "\n".join([req["brief"], format_dialogue(req["dialogue"]), "Topics: " + "; ".join(req["must_answer"])])
    # triggers only look at what is wanted: not at refused topics or at the factory's own questions
    wanted = "\n".join([req["brief"]] + [d["answer"] for d in req["dialogue"]] + req["must_answer"])
    wanted = " ".join(s for s in re.split(r"(?<=[.!?\n])\s*", wanted)
                      if not re.search(r"\b(no|not|never|don't|without|refuse|decline|exclude)\b", s, re.I))
    csvs = [d for d in docs if d.kind == "csv"]
    listing = "\n".join(f"- {n}: {t['description']}" for n, t in REGISTRY.items())
    proposed = llm.json(P.TOOL_SELECT_SYS, P.fill(
        P.TOOL_SELECT, brief=req["brief"], dialogue=format_dialogue(req["dialogue"]),
        topics="; ".join(req["must_answer"]), docs=", ".join(d.name for d in docs), tools=listing),
        "generator", required=("tools",))
    quotes = {}
    for item in proposed["tools"] if isinstance(proposed["tools"], list) else []:
        if isinstance(item, dict) and item.get("name") in REGISTRY:
            quotes[item["name"]] = str(item.get("quote") or "")

    chosen, log = [], {}
    for name, tool in REGISTRY.items():
        match = re.search(tool["triggers"], wanted, re.I) if tool["triggers"] else None
        if tool["needs_csv"]:
            if not csvs:
                if name in quotes:
                    log[name] = "rejected: no CSV file in the folder"
                continue
            table_text = " ".join(" ".join(d.columns) + " " + d.name.replace("_", " ") for d in csvs)
            table_text += " " + " ".join(d.text[:3000] for d in csvs)
            touches = [t for t in req["must_answer"] if overlap(t, table_text) >= 0.5]
            if touches or name in quotes:
                chosen.append(name)
                log[name] = ("attached: CSV present and " +
                             (f"requirement '{touches[0]}' is about its contents" if touches
                              else "the model identified a need"))
            else:
                log[name] = "rejected: no requirement is about the table contents"
            continue
        quoted = name in quotes and quote_in(quotes[name], request, min_words=2)
        if not match and not quoted:
            if name in quotes:
                log[name] = "rejected: model proposed it without a real phrase from the request"
            continue
        verdict = llm.json(P.TOOL_SELECT_SYS, P.fill(P.TOOL_CONFIRM, request=request, tool=name,
                                                     description=tool["description"]),
                           "generator", required=("needed",))
        if str(verdict["needed"]).lower() in ("true", "yes"):
            chosen.append(name)
            log[name] = (f"attached: triggered by '{match.group(0) if match else quotes[name]}'; "
                         f"confirmed: {verdict.get('reason', '')}")
        else:
            log[name] = f"rejected by confirmation check: {verdict.get('reason', '')}"
    return chosen, log


def _safe_instructions(items: list[str], brief: str) -> tuple[list[str], list[str]]:
    kept, dropped = [], []
    for text in items:
        if re.search(r"(general|your own|prior|outside) knowledge|make (an )?(educated )?(guess|assum)", text, re.I) \
                and not re.search(r"\b(not|never|don't|avoid)\b", text, re.I):
            dropped.append(f"{text} (invites ungrounded answers)")
        elif {n for n in numbers(text) if len(n) > 1} - numbers(brief):
            dropped.append(f"{text} (hard-codes a number that should be retrieved)")
        else:
            kept.append(text)
    return kept, dropped


def render_system_prompt(parts: dict) -> str:
    bullet = lambda xs: "\n".join(f"- {x}" for x in xs)
    text = [parts["role"], f"Scope: {parts['scope']}", f"Audience: {parts['audience']}. Tone: {parts['tone']}.",
            "", "GROUNDING RULES", bullet(P.GROUNDING_RULES),
            "", "YOU HELP WITH", bullet(parts["must_answer"]),
            "", "MUST REFUSE", bullet(parts["must_refuse"] or ["anything outside the scope above"])]
    if parts["instructions"]:
        text += ["", "DOMAIN INSTRUCTIONS", bullet(parts["instructions"])]
    if parts.get("rules"):
        text += ["", "ADDITIONAL RULES", bullet(parts["rules"])]
    return "\n".join(text)


def generate_agent(llm: LLM, req: dict, docs: list[Document]) -> dict:
    tools, tool_log = select_tools(llm, req, docs)
    cfg, why = retrieval_config(docs)
    summary = (f"Scope: {req['scope']}\nAudience: {req['audience']}\nTone: {req['tone']}\n"
               f"Must answer: {'; '.join(req['must_answer'])}\nMust refuse: {'; '.join(req['must_refuse'])}")
    written = llm.json(P.PROMPT_WRITER_SYS, P.fill(
        P.PROMPT_WRITER, requirements=summary, docs=", ".join(d.name for d in docs),
        tools=", ".join(tools) or "none"), "generator", required=("role", "instructions"))
    instructions, dropped = _safe_instructions(_strings(written["instructions"], 6), req["brief"])
    parts = {"role": str(written["role"]).strip(), "scope": req["scope"], "audience": req["audience"],
             "tone": req["tone"], "must_answer": req["must_answer"], "must_refuse": req["must_refuse"],
             "instructions": instructions, "rules": []}
    return {
        "schema_version": 1,
        "name": req["agent_name"],
        "version": 1,
        "model": llm.model,
        "docs_dir": "docs",
        "prompt_parts": parts,
        "system_prompt": render_system_prompt(parts),
        "retrieval": cfg,
        "tools": tools,
        "guards": {"verify_numbers": False, "require_citation": True},
        "output_contract": OUTPUT_CONTRACT,
        "design_notes": {"tool_selection": tool_log, "retrieval": why, "dropped_instructions": dropped},
    }
