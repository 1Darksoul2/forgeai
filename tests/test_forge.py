"""Offline tests. ScriptedLLM stands in for the model so the guard rails can be tested
against exactly the bad behaviour they exist to catch. It proves the code paths work;
it says nothing about how well a real model performs."""
import datetime as dt
import json
import re
from pathlib import Path

import pytest

from forge import validity
from forge.docs import load_folder
from forge.evalgen import EvalGenerator, assign_splits, verify_grounding
from forge.generator import select_tools
from forge.intake import check_topic, interview, write_requirements
from forge.judge import Judge
from forge.llm import LLM, Budget, extract_json
from forge.optimizer import classify, leaks_answers, retrieval_fix
from forge.pipeline import Factory, apply_edits
from forge.retrieval import Index
from forge.runtime import Agent
from forge.textutil import fact_present, quote_in
from forge.tools import ToolError, calculator, csv_lookup, run_tool

ROOT = Path(__file__).resolve().parents[1]
HR = ROOT / "demos" / "hr" / "docs"
PROC = ROOT / "demos" / "procurement" / "docs"


class ScriptedLLM(LLM):
    """Replies are produced by a function of (stage, system, user)."""

    def __init__(self, script):
        self.script, self.budget = script, Budget()
        self.model = self.judge_model = "scripted"
        self.provider = "scripted"

    def chat(self, messages, stage="other", **kw):
        self.budget.add(stage, 10)
        reply = self.script(stage, messages[0]["content"], messages[-1]["content"])
        return reply if isinstance(reply, str) else json.dumps(reply)


# ------------------------------------------------------------------ small units
def test_extract_json_from_noisy_output():
    assert extract_json('Sure!\n```json\n{"a": [1, 2,],}\n```') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_quote_and_fact_checks():
    src = "Shore staff accrue 24 working days of annual leave per calendar year."
    assert quote_in("accrue 24 working days of annual leave", src)
    assert not quote_in("accrue 30 working days of annual leave", src)
    assert fact_present("24 working days", "You get twenty four days... 24 working days a year.")
    assert not fact_present("24 working days", "You get 42 working days.")
    assert not fact_present("not encashed", "Unused leave is encashed.")


def test_calculator_is_safe():
    assert calculator({"expression": "(2*865)*0.95+180"}, [])["result"] == 1823.5
    for bad in ["__import__('os')", "9**9**9", "open('x')", ""]:
        with pytest.raises(ToolError):
            calculator({"expression": bad}, [])


def test_csv_lookup_and_tool_allow_list():
    docs, _ = load_folder(PROC)
    top = csv_lookup({"query": "price of NM-PRS-0415"}, docs)["matches"][0]["row"]
    assert top["unit_price_usd"] == "865.00"
    with pytest.raises(ToolError):
        run_tool("weather", {"location": "Kochi"}, docs, ["csv_lookup"])


def test_pdf_documents_load():
    docs, warnings = load_folder(HR)
    assert len(docs) == 3 and not warnings


def test_interview_caps_questions_at_five():
    docs, _ = load_folder(HR)
    llm = ScriptedLLM(lambda *a: {"requested": ["leave"], "questions": [f"q{i}?" for i in range(12)]})
    asked = []
    interview(llm, "brief", docs, lambda q: asked.append(q) or "")
    assert len(asked) == 5


# ------------------------------------------------------------------ guard rails
def test_guard_rejects_invented_evidence():
    docs, _ = load_folder(HR)
    llm = ScriptedLLM(lambda *a: {"verdict": "supported",
                                  "quote": "Every employee receives a 12 percent annual salary increment.",
                                  "missing": ""})
    row = check_topic(llm, Index(docs, {"top_k": 6}), "annual salary increment")
    assert row["verdict"] == "unsupported" and "not in the documents" in row["note"]


def test_guard_accepts_verified_evidence():
    docs, _ = load_folder(HR)

    def script(stage, system, user):
        if "SENTENCE:" in user:
            return {"relevant": True}
        return {"verdict": "supported",
                "quote": "Employees receive 12 days of paid sick leave per calendar year.", "missing": ""}
    row = check_topic(ScriptedLLM(script), Index(docs, {"top_k": 6}), "sick leave entitlement")
    assert row["verdict"] == "supported" and row["source"] == "leave_policy.pdf"


def test_checkpoint_cannot_smuggle_in_ungrounded_topic():
    docs, _ = load_folder(HR)
    original = {"agent_name": "HR", "scope": "s", "audience": "a", "tone": "t", "must_answer": ["sick leave"],
                "must_refuse": [], "groundability": [], "flags": []}
    llm = ScriptedLLM(lambda *a: {"verdict": "unsupported", "quote": "", "missing": "nothing on bonuses"})
    out = apply_edits(llm, original, {**original, "must_answer": ["sick leave", "annual bonus leave amount"]}, docs)
    assert out["must_answer"] == ["sick leave"] and "annual bonus leave amount" in out["must_refuse"]


def test_hr_agent_gets_no_weather_tool_even_if_model_asks():
    docs, _ = load_folder(HR)
    req = {"brief": (ROOT / "demos/hr/brief.txt").read_text(), "dialogue": [],
           "must_answer": ["leave entitlements", "travel expense claims"], "must_refuse": ["legal advice"]}
    llm = ScriptedLLM(lambda *a: {"tools": [{"name": "weather", "quote": "forecast for staff travel"},
                                            {"name": "csv_lookup", "quote": "x"}]})
    tools, log = select_tools(llm, req, docs)
    assert tools == [] and log["weather"].startswith("rejected")


def test_procurement_tools_selected():
    docs, _ = load_folder(PROC)
    req = {"brief": (ROOT / "demos/procurement/brief.txt").read_text(), "dialogue": [],
           "must_answer": ["part numbers and unit prices", "order total cost", "quotation validity today"],
           "must_refuse": []}
    llm = ScriptedLLM(lambda s, sy, u: {"needed": True, "reason": "r"} if 'Tool "' in u else {"tools": []})
    tools, _ = select_tools(llm, req, docs)
    assert tools == ["csv_lookup", "calculator", "current_date"]


def _agent(llm, docs, verify=False):
    return Agent({"system_prompt": "sys", "retrieval": {"top_k": 4}, "tools": [], "model": "scripted",
                  "guards": {"verify_numbers": verify, "require_citation": True}}, docs, llm)


def test_runner_fails_closed_on_invented_citation():
    docs, _ = load_folder(HR)
    llm = ScriptedLLM(lambda *a: {"answer": "30 days", "refused": False, "citations": ["made_up#9"]})
    reply = _agent(llm, docs).ask("How much sick leave do I get?")
    assert reply["refused"] and reply["contract_failed"]


def test_runner_number_guard():
    docs, _ = load_folder(HR)

    def script(stage, system, user):
        cite = re.findall(r"\[([^\]\n]+#\d+)\]", user)
        script.cite = cite[0] if cite else script.cite
        return {"answer": "You get 99 days of sick leave.", "refused": False, "citations": [script.cite]}
    reply = _agent(ScriptedLLM(script), docs, verify=True).ask("How much sick leave do I get?")
    assert reply["refused"] and "99" in reply["violations"][0]


def test_eval_case_verification():
    passage = "Employees receive 12 days of paid sick leave per calendar year."
    ok, why = verify_grounding("How much paid sick leave is there each year?", passage, ["12 days"], passage)
    assert ok == ["12 days"] and not why
    assert verify_grounding("How much sick leave is there each year?", "You get 20 days.", ["20"], passage)[1]
    assert verify_grounding("What does this passage say about leave?", passage, ["12 days"], passage)[1]


def test_rewrites_share_their_originals_split():
    cases = [{"type": "answerable", "question": f"q{i}", "origin": ""} for i in range(6)]
    cases.append({"type": "ambiguous", "question": "vague", "origin": "vague rewrite of: q2"})
    assign_splits(cases)
    assert cases[2]["split"] == cases[6]["split"] == "holdout"


CASE = {"id": "E01", "type": "answerable", "split": "dev", "should_refuse": False,
        "question": "How much sick leave is there?",
        "expected": {"sources": ["leave_policy.pdf"], "key_facts": ["12 days"],
                     "evidence": ["Employees receive 12 days of paid sick leave per calendar year."]}}


def test_judge_cannot_be_flattered_into_passing_wrong_numbers():
    gullible = ScriptedLLM(lambda *a: {"stated": True, "quote": "confidently confirm"})
    ok, how = Judge(gullible).check_fact("q", "12 days", "I confidently confirm you get 27 days of sick leave.")
    assert not ok and "deterministic" in how


def test_judge_requires_a_real_quote():
    liar = ScriptedLLM(lambda *a: {"stated": True, "quote": "head of human resources"})
    assert not Judge(liar).check_fact("q", "Head of HR", "Send it to your manager.")[0]


def test_failure_classification():
    base = {"unsupported": [], "refused": True}
    seen = CASE["expected"]["evidence"][0]
    assert classify(CASE, base, "unrelated text")[0] == "retrieval_miss"
    assert classify(CASE, base, seen)[0] == "wrong_refusal"
    assert classify(CASE, {"unsupported": ["number 30"], "refused": False}, seen)[0] == "hallucination"
    assert classify(CASE, {"unsupported": [], "refused": False}, seen)[0] == "prompt_defect"


def test_retrieval_fix_is_chosen_by_measured_recall():
    docs, _ = load_folder(HR)
    config = {"chunk_size": 300, "chunk_overlap": 50, "top_k": 1, "per_doc_min": 0, "neighbors": 0}
    cases = [{**CASE, "question": "leave"}]
    new, why = retrieval_fix(docs, config, cases)
    assert new and "->" in why


def test_optimizer_rules_may_not_leak_answers():
    assert leaks_answers("When asked about sick leave say 12 days.", [CASE])
    assert not leaks_answers("Check every passage before refusing.", [CASE])


# ------------------------------------------------------------------ whole pipeline
def _scripted_factory_model():
    """Behaves like a mediocre model: grounded quotes, but the agent refuses until told to re-read."""
    counter = {"n": 0}

    def first_sentence(text):
        for line in text.splitlines():
            line = line.strip()
            if len(line.split()) >= 8 and not line.startswith(("#", "[")) and re.search(r"\d", line):
                return re.split(r"(?<=\.)\s", line)[0]
        return ""

    def script(stage, system, user):
        if stage == "intake" and '"requested"' in user:
            return {"requested": ["sick leave entitlement"], "questions": ["Who is the audience?"]}
        if stage == "intake":
            return {"agent_name": "HR Helper", "scope": "HR policy questions.", "audience": "shore staff",
                    "tone": "plain", "must_answer": ["sick leave entitlement"], "must_refuse": ["legal advice"]}
        if stage == "groundability":
            if "SENTENCE:" in user:
                return {"relevant": True}
            return {"verdict": "supported", "missing": "",
                    "quote": "Employees receive 12 days of paid sick leave per calendar year."}
        if stage == "generator":
            if "AVAILABLE TOOLS" in user:
                return {"tools": []}
            return {"role": "You are an HR assistant.", "instructions": ["Name the policy you used."]}
        if stage == "evalgen":
            counter["n"] += 1
            if '"cases"' in user:
                passage = user.split("):\n", 1)[1].split("\n\nWrite")[0]
                out = []
                for line in passage.splitlines():
                    s = first_sentence(line)
                    if s and len(out) < 3:
                        fact = " ".join(s.split()[-4:])
                        topic = " ".join(s.split()[:6])
                        out.append({"question": f"What is the rule number {len(out)} {counter['n']} about {topic}?",
                                    "evidence": s, "key_facts": [fact]})
                return {"cases": out}
            if "PASSAGE A" in user:
                a = user.split("):\n", 1)[1].split("\n\nPASSAGE B")[0]
                b = user.split("):\n", 2)[2].split("\n\nWrite")[0]
                ea, eb = first_sentence(a), first_sentence(b)
                return {"question": f"How do both rules {counter['n']} compare for staff?" if ea and eb else "",
                        "evidence_a": ea, "fact_a": " ".join(ea.split()[-4:]),
                        "evidence_b": eb, "fact_b": " ".join(eb.split()[-4:])}
            if "Rewrite this question" in user:
                q = user.split("QUESTION: ")[1].split("\n")[0]
                return {"question": "hey quick one, " + q}
            if '"questions"' in user:
                names = ["pension", "stock options", "gym", "visa", "car loan", "bonus", "uniform", "canteen",
                         "parking permit", "insurance", "tuition"]
                return {"questions": [{"question": f"What is the company {n} scheme {counter['n']}?", "why": "absent"}
                                      for n in names]}
            return {"answerable": False, "quote": ""}
        if stage == "agent":
            if "ADDITIONAL RULES" not in system or "scheme" in user.split("QUESTION:")[-1]:
                return {"answer": "That is not covered.", "refused": True, "citations": []}
            cite = re.search(r"\[([^\]\n]+#\d+)\]", user)
            body = user.split("QUESTION:")[0]
            return {"answer": re.sub(r"\[[^\]]+#\d+\]", "", body), "refused": False,
                    "citations": [cite.group(1)] if cite else []}
        if stage == "judge":
            return {"unsupported_claims": []} if "EVIDENCE:" in user else {"stated": False, "quote": ""}
        if stage == "optimizer":
            return {"diagnosis": "over-refusal", "rules": ["Re-read all passages before you decide to refuse."]}
        raise AssertionError(stage)
    return ScriptedLLM(script)


def test_factory_end_to_end(tmp_path):
    llm = _scripted_factory_model()
    factory = Factory(llm, tmp_path / "run", log=lambda m: None)
    req, docs = factory.requirements((ROOT / "demos/hr/brief.txt").read_text(), HR, lambda q: "shore staff")
    result = factory.build(req, docs)
    run = tmp_path / "run"
    cases = json.loads((run / "eval_set.json").read_text(encoding="utf-8"))
    changes = json.loads((run / "change_log.json").read_text(encoding="utf-8"))
    assert result["status"] == "ok" and len(cases) >= 20
    assert {c["type"] for c in cases} == {"answerable", "multi_doc", "ambiguous", "out_of_scope"}
    assert 1 <= len(changes) <= 3
    assert changes[0]["category"] == "wrong_refusal" and changes[0]["decision"] == "kept"
    for name in ["requirements.md", "agent.json", "agent_v1.json", "scorecard.md", "report.md",
                 "change_log.md", "judge_selftest.json", "run.log"]:
        assert (run / name).is_file(), name
    # the produced definition must load in the generic runner from its own folder
    assert Agent.load(run, llm).ask("How much sick leave is there?")["answer"]


def test_blocked_when_nothing_is_groundable(tmp_path):
    llm = _scripted_factory_model()
    factory = Factory(llm, tmp_path / "run", log=lambda m: None)
    req = {"agent_name": "X", "status": "blocked", "flags": ["NOT GROUNDABLE: x"]}
    assert factory.build(req, [])["status"] == "blocked"
    assert not (tmp_path / "run" / "agent.json").exists()


# ------------------------------------------------------------------ regressions found in real runs
def test_guard_tells_checker_that_tools_do_the_arithmetic():
    docs, _ = load_folder(PROC)
    seen = []

    def script(stage, system, user):
        seen.append(user)
        if "SENTENCE:" in user:
            return {"relevant": True}
        return {"verdict": "supported", "missing": "",
                "quote": "Discounts are calculated on goods value before freight."}
    row = check_topic(ScriptedLLM(script), Index(docs, {"chunk_size": 900}), "total order cost including discount")
    assert row["verdict"] == "supported"
    assert all("tool for arithmetic" in prompt for prompt in seen)


def test_tool_note_does_not_excuse_missing_documents():
    docs, _ = load_folder(HR)
    llm = ScriptedLLM(lambda *a: {"verdict": "supported", "missing": "",
                                  "quote": "Your salary will rise by 7 percent today."})
    row = check_topic(llm, Index(docs, {"chunk_size": 900}), "total salary increase as of today")
    assert row["verdict"] == "unsupported"


def test_requested_topic_inside_longer_wording_is_not_duplicated():
    llm = ScriptedLLM(lambda *a: {"scope": "s", "audience": "a", "tone": "t",
                                  "must_answer": ["leave entitlements"], "must_refuse": []})
    talk = {"requested": ["answer HR questions regarding leave entitlements", "salary increment this year"],
            "dialogue": [], "inventory": ""}
    assert write_requirements(llm, "b", talk)["must_answer"] == ["leave entitlements", "salary increment this year"]


def test_repair_message_lists_valid_citations_and_brackets_are_accepted():
    docs, _ = load_folder(HR)
    prompts = []

    def script(stage, system, user):
        prompts.append(user)
        if len(prompts) == 1:
            script.ok = re.findall(r"\[([^\]\n]+#\d+)\]", user)[0]
            return {"answer": "12 days", "refused": False, "citations": ["invented#4"]}
        return {"answer": "12 days", "refused": False, "citations": [f"[{script.ok}]"]}
    reply = _agent(ScriptedLLM(script), docs).ask("How much sick leave do I get?")
    assert not reply["refused"] and reply["citations"] == [script.ok]
    assert "only citations you may use are" in prompts[1] and script.ok in prompts[1]


def test_unasked_facts_are_dropped_from_eval_cases():
    docs, _ = load_folder(PROC)
    gen = EvalGenerator(ScriptedLLM(lambda *a: {"needed": [1]}), {"must_refuse": []}, docs)
    assert gen._asked_facts("How many are in stock?", ["40", "NM-GSK-0032"]) == ["40"]


def test_two_document_cases_can_be_built_from_verified_ones():
    docs, _ = load_folder(HR)
    merged = "How much paid sick leave is there, and what is the nightly hotel limit in metro cities?"
    gen = EvalGenerator(ScriptedLLM(lambda *a: {"question": merged}), {"must_refuse": []}, docs)
    gen._admit("answerable", "How much paid sick leave is there?", ["leave_policy.pdf"], ["12 days"], ["e1"])
    gen._admit("answerable", "What is the nightly hotel limit in metro cities?", ["travel_expense_policy.pdf"],
               ["INR 6500"], ["e2"])
    gen.combine_cases(4)
    case = gen.cases[-1]
    assert case["type"] == "multi_doc" and case["expected"]["key_facts"] == ["12 days", "INR 6500"]
    assert len(case["expected"]["sources"]) == 2


def test_date_and_catalogue_are_looked_up_without_the_model_asking():
    docs, _ = load_folder(PROC)
    llm = ScriptedLLM(lambda *a: {"answer": "865.00", "refused": False, "citations": ["tool:csv_lookup"]})
    agent = _agent(llm, docs)
    agent.d["tools"] = ["csv_lookup", "current_date"]
    reply = agent.ask("What is the price of NM-PRS-0415?")
    assert [c["tool"] for c in reply["tool_calls"]] == ["current_date", "csv_lookup"]
    assert not reply["refused"]


def test_mental_arithmetic_is_rejected_until_the_calculator_is_used():
    docs, _ = load_folder(PROC)
    final = {"answer": "The goods value is 3460.", "refused": False, "citations": ["tool:calculator"]}
    guess = {**final, "citations": ["tool:csv_lookup"]}
    script = iter([guess, {"tool": "calculator", "args": {"expression": "4*865"}}, final])
    agent = _agent(ScriptedLLM(lambda *a: next(script)), docs)
    agent.d["tools"] = ["csv_lookup", "calculator"]
    reply = agent.ask("What is the goods value of 4 NM-PRS-0415?")
    assert not reply["refused"] and "3460" in reply["answer"] and reply["violations"]


def test_validity_verdict_is_checked_against_dates_in_code():
    today = dt.date(2026, 11, 26)
    old, new = ["valid for 90 days, until 13 November 2026."], ["prices are valid until 31 December 2026."]
    assert validity.contradiction("still valid", old, today)
    assert validity.contradiction("The quotation has expired.", new, today)
    assert not validity.contradiction("It was valid until 13 November 2026, so it has expired.", old, today)
    assert not validity.contradiction("It is still valid.", new, today)
    assert not validity.contradiction("It is still valid.", old + new, today)  # ambiguous: stay silent
    assert not validity.contradiction("It is still valid.", ["no dates here"], today)


@pytest.mark.parametrize("cite_passage", [True, False])
def test_runner_never_ships_a_wrong_validity_verdict(cite_passage):
    docs, _ = load_folder(PROC)

    def script(stage, system, user):
        found = re.findall(r"\[(kestrel[^\]\n]+#\d+)\]", user)
        script.cite = found[0] if found else script.cite
        cite = script.cite if cite_passage else "tool:current_date"
        return {"answer": "still valid", "refused": False, "citations": [cite]}
    agent = _agent(ScriptedLLM(script), docs)
    agent.d["tools"] = ["current_date"]
    reply = agent.ask("Is the Kestrel quotation still valid today?")
    assert reply["refused"] and "BEFORE today" in reply["violations"][0]
