from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .llm import LLM, Budget, LLMError
from .pipeline import Factory, apply_edits
from .runtime import Agent


def _asker(args):
    canned = []
    if args.answers:
        canned = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    count = [0]

    def ask(question: str) -> str:
        i = count[0]
        count[0] += 1
        print(f"\nQuestion {i + 1}: {question}")
        if i < len(canned):
            print(f"> {canned[i]}  (from answers file)")
            return canned[i]
        if args.auto or not sys.stdin.isatty():
            print("> (unattended: no answer)")
            return ""
        try:
            return input("> ")
        except EOFError:
            return ""
    return ask


def cmd_build(args) -> int:
    try:
        is_file = Path(args.brief).is_file()
    except (OSError, ValueError):  # a long paragraph is not a valid path
        is_file = False
    brief = Path(args.brief).read_text(encoding="utf-8-sig") if is_file else args.brief
    brief = brief.strip()
    llm = LLM(budget=Budget(args.max_tokens, args.max_minutes * 60))
    factory = Factory(llm, args.out)
    factory.log(f"provider {llm.provider}, model {llm.model}, judge {llm.judge_model}")
    req, docs = factory.requirements(brief, args.docs, _asker(args))
    if args.approve:
        path = factory.out / "requirements.json"
        print(f"\nCHECKPOINT: review {factory.out / 'requirements.md'}. To change anything, edit {path}.")
        while True:
            if input("Press Enter to approve (after saving edits), or type 'abort': ").strip().lower() == "abort":
                return 1
            try:
                edited = json.loads(path.read_text(encoding="utf-8-sig"))
                req = apply_edits(llm, req, edited, docs)
                break
            except (ValueError, KeyError, TypeError) as e:
                print(f"requirements.json is invalid: {e}")
        factory.save_requirements(req)
        factory.log(f"requirements approved by the requester ({req['human_checkpoint']})")
    result = factory.build(req, docs)
    return 0 if result["status"] == "ok" else 2


def _show(reply: dict, verbose: bool):
    print(f"\n{'[REFUSED] ' if reply['refused'] else ''}{reply['answer']}")
    if reply["citations"]:
        print("sources: " + ", ".join(reply["citations"]))
    if verbose:
        for call in reply["tool_calls"]:
            print(f"tool {call['tool']}({call['args']}) -> {str(call['result'])[:300]}")
        print("retrieved: " + ", ".join(reply["retrieved"]))


def cmd_chat(args) -> int:
    agent = Agent.load(args.agent, LLM())
    if args.question:
        _show(agent.ask(args.question), args.verbose)
        return 0
    print(f"{agent.d['name']} (tools: {', '.join(agent.d['tools']) or 'none'}). Type 'exit' to quit.")
    history = []
    while True:
        try:
            question = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if question.lower() in ("exit", "quit"):
            return 0
        if not question:
            continue
        try:
            reply = agent.ask(question, history)
        except LLMError as e:
            print(f"error: {e}")
            continue
        history.append(reply)
        _show(reply, args.verbose)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # Windows consoles choke on rupee signs and arrows
    p = argparse.ArgumentParser(prog="forge", description="ForgeAI: the agent that builds agents")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="brief + documents -> tested agent")
    b.add_argument("--brief", required=True, help="text, or path to a text file")
    b.add_argument("--docs", required=True, help="document folder")
    b.add_argument("--out", required=True, help="run output folder")
    b.add_argument("--auto", action="store_true", help="unattended: do not wait for answers")
    b.add_argument("--answers", help="JSON list of answers to the clarifying questions, in order")
    b.add_argument("--approve", action="store_true", help="pause so the requester can approve/edit requirements")
    b.add_argument("--max-tokens", type=int, default=0, help="token budget (0 = unlimited)")
    b.add_argument("--max-minutes", type=float, default=0, help="time budget (0 = unlimited)")
    b.set_defaults(fn=cmd_build)
    c = sub.add_parser("chat", help="run any produced agent")
    c.add_argument("agent", help="run folder or agent.json")
    c.add_argument("-q", "--question", help="ask once and exit")
    c.add_argument("-v", "--verbose", action="store_true")
    c.set_defaults(fn=cmd_chat)
    args = p.parse_args(argv)
    if args.command == "build" and args.approve and (args.auto or not sys.stdin.isatty()):
        p.error("--approve needs an interactive terminal and cannot be combined with --auto")
    try:
        return args.fn(args)
    except (LLMError, FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
