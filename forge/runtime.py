"""Requirement 8: a generic runner that loads any produced definition.
The evals and the chat UI use this same code, so what is scored is what ships."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from . import prompts as P
from . import validity
from .docs import Document, load_folder
from .llm import LLM, extract_json
from .retrieval import Index
from .textutil import looks_like_refusal, numbers, tokens
from .tools import REGISTRY, ToolError, run_tool

MAX_TOOL_CALLS = 5


def validate_contract(obj, allowed_citations: set[str], require_citation: bool) -> list[str]:
    if not isinstance(obj, dict):
        return ["reply is not a JSON object"]
    errors = []
    if not isinstance(obj.get("answer"), str) or not obj["answer"].strip():
        errors.append("'answer' must be a non-empty string")
    if not isinstance(obj.get("refused"), bool):
        errors.append("'refused' must be true or false")
    cites = obj.get("citations")
    if not isinstance(cites, list) or not all(isinstance(c, str) for c in cites):
        errors.append("'citations' must be a list of strings")
    else:
        bad = [c for c in cites if c not in allowed_citations]
        if bad:
            errors.append(f"citations {bad} were not provided to you")
        if require_citation and obj.get("refused") is False and not [c for c in cites if c in allowed_citations]:
            errors.append("a non-refusal needs at least one citation")
    return errors


def _clean_citations(obj) -> None:
    if isinstance(obj, dict) and isinstance(obj.get("citations"), list):
        obj["citations"] = [c.strip().strip("[]").strip() if isinstance(c, str) else c for c in obj["citations"]]


def unsupported_numbers(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer that appear nowhere in what the agent was shown."""
    answer_nums = {n for n in numbers(answer) if len(n) > 1}  # single digits are mostly list markers
    return sorted(answer_nums - numbers(evidence))


class Agent:
    def __init__(self, definition: dict, docs: list[Document], llm: LLM):
        self.d, self.docs, self.llm = definition, docs, llm
        self.index = Index(docs, definition["retrieval"])

    @classmethod
    def load(cls, path: str | Path, llm: LLM) -> "Agent":
        path = Path(path)
        if path.is_dir():
            path = path / "agent.json"
        definition = json.loads(path.read_text(encoding="utf-8"))
        docs, _ = load_folder(path.parent / definition["docs_dir"])
        return cls(definition, docs, llm)

    def _system(self) -> str:
        text = self.d["system_prompt"] + "\n\n" + P.AGENT_PROTOCOL
        if self.d["tools"]:
            listing = "\n".join(
                f"- {n}: {REGISTRY[n]['description']} args: {json.dumps(REGISTRY[n]['args'])}"
                for n in self.d["tools"])
            for t in self.docs:
                if t.kind == "csv" and "csv_lookup" in self.d["tools"]:
                    listing += f"\n  table {t.name}, columns: {', '.join(t.columns)}"
            text += P.fill(P.AGENT_TOOL_PROTOCOL, tools=listing)
            if "calculator" in self.d["tools"]:
                text += P.CALCULATOR_RULE
            if "current_date" in self.d["tools"]:
                text += P.DATE_RULE
        return text

    def _automatic_calls(self, question: str) -> list[tuple[str, dict, dict]]:
        """Small models often skip tools. Calls that need no judgement are made in code."""
        planned = []
        if "current_date" in self.d["tools"]:
            planned.append(("current_date", {}))
        if "csv_lookup" in self.d["tools"]:
            planned.append(("csv_lookup", {"query": question}))
        done = []
        for name, args in planned:
            try:
                result = run_tool(name, args, self.docs, self.d["tools"])
            except ToolError:
                continue
            if name != "csv_lookup" or result["matches"]:
                done.append((name, args, result))
        return done

    def _date_error(self, obj: dict, hits, question: str) -> str | None:
        if "current_date" not in self.d["tools"] or obj["refused"]:
            return None
        texts = [c.text for c in hits if c.id in obj["citations"] and validity.EXPIRY.search(" ".join(c.text.split()))]
        if not texts:  # only the date tool was cited: use passages from a file the question names
            asked = set(tokens(question))
            texts = [c.text for c in hits if asked & (set(tokens(c.doc.rsplit(".", 1)[0].replace("_", " ")))
                                                      - {"supplier", "term", "polic"})]
        today = dt.date.fromisoformat(run_tool("current_date", {}, self.docs, self.d["tools"])["date"])
        return validity.contradiction(obj["answer"], texts, today)

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        history = history or []
        query = question
        if history and len(question.split()) < 8:  # short follow-ups need the previous turn to retrieve
            query = history[-1]["question"] + " " + question
        hits = self.index.search(query)
        allowed = {c.id for c in hits}
        context = "\n\n".join(f"[{c.id}]\n{c.text}" for c in hits) or "(no matching passages)"
        messages = [{"role": "system", "content": self._system()}]
        for turn in history[-3:]:
            messages += [{"role": "user", "content": turn["question"]},
                         {"role": "assistant", "content": json.dumps(
                             {"answer": turn["answer"], "refused": turn["refused"], "citations": []})}]
        messages.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"})

        evidence = context
        calls, violations, repairs, obj = [], [], 0, None
        for name, args, result in self._automatic_calls(question):
            allowed.add(f"tool:{name}")
            shown = json.dumps(result, ensure_ascii=False)[:2500]
            evidence += f"\n\nTOOL {name}: {shown}"
            messages[-1]["content"] += f"\n\nTOOL RESULT ({name}, cite as \"tool:{name}\"): {shown}"
            calls.append({"tool": name, "args": args, "result": result, "automatic": True})
        # with a calculator attached, any figure the model works out in its head is rejected
        check_numbers = self.d["guards"]["verify_numbers"] or "calculator" in self.d["tools"]
        for _ in range(MAX_TOOL_CALLS + 3):
            raw = self.llm.chat(messages, stage="agent", max_tokens=700, model=self.d.get("model"))
            try:
                obj = extract_json(raw)
            except ValueError:
                obj = None
            if isinstance(obj, dict) and obj.get("tool") and "answer" not in obj:
                name, args = str(obj["tool"]), obj.get("args") or {}
                if sum(not c.get("automatic") for c in calls) >= MAX_TOOL_CALLS:
                    result = {"error": "tool limit reached; answer now"}
                else:
                    try:
                        result = run_tool(name, args, self.docs, self.d["tools"])
                        allowed.add(f"tool:{name}")
                    except ToolError as e:
                        result = {"error": str(e)}
                calls.append({"tool": name, "args": args, "result": result})
                shown = json.dumps(result, ensure_ascii=False)[:2500]
                evidence += f"\n\nTOOL {name}: {shown}"
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"TOOL RESULT ({name}): {shown}\n"
                                                         f"Cite it as \"tool:{name}\" if you use it."}]
                obj = None
                continue
            _clean_citations(obj)
            errors = validate_contract(obj, allowed, self.d["guards"]["require_citation"])
            if not errors and not obj["refused"] and check_numbers:
                bad = unsupported_numbers(obj["answer"], evidence + " " + question)
                if bad:
                    errors = [f"these numbers are not in the CONTEXT or TOOL RESULTS: {', '.join(bad)}. "
                              "Remove them, compute them with an attached tool, or refuse"]
            if not errors and (wrong := self._date_error(obj, hits, question)):
                errors = [wrong]
            if not errors:
                break
            violations.append("; ".join(errors))
            if repairs >= 2:
                break
            repairs += 1
            valid = ", ".join(sorted(allowed)) or "(none: refuse instead)"
            messages += [{"role": "assistant", "content": raw[:1500] or "(empty)"},
                         {"role": "user", "content": f"Invalid reply: {'; '.join(errors)}. "
                                                     f"The only citations you may use are: {valid}. "
                                                     "Send a corrected JSON object."}]

        errors = validate_contract(obj, allowed, self.d["guards"]["require_citation"])
        if not errors and not obj["refused"] and check_numbers \
                and unsupported_numbers(obj["answer"], evidence + " " + question):
            errors = ["ungrounded numbers remain"]
        if not errors and self._date_error(obj, hits, question):
            errors = ["wrong date comparison remains"]
        if errors:  # fail closed: an answer that breaks the contract is never shown as fact
            obj = {"answer": "I cannot answer this reliably from the available sources.",
                   "refused": True, "citations": []}
        refused = obj["refused"] or (looks_like_refusal(obj["answer"]) and not obj["citations"])
        return {"question": question, "answer": obj["answer"].strip(), "refused": bool(refused),
                "citations": [c for c in obj["citations"] if c in allowed],
                "retrieved": [c.id for c in hits], "tool_calls": calls, "evidence": evidence,
                "violations": violations, "contract_failed": bool(errors)}
