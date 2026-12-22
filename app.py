"""Streamlit UI: run the factory, read its evidence, chat with any produced agent.
Run with:  streamlit run app.py"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path

import streamlit as st

from forge.docs import SUPPORTED, load_folder
from forge.intake import MAX_QUESTIONS, NO_ANSWER, groundability_guard, interview, requirements_markdown, \
    write_requirements
from forge.llm import LLM, Budget, LLMError, load_env
from forge.pipeline import Factory, apply_edits
from forge.runtime import Agent

ROOT = Path(__file__).parent
DEMO_RUNS = ROOT / "runs"
load_env()
# Local use: set FORGE_RUNS_DIR (a folder) and FORGE_SHOW_ALL_RUNS=1 in .env to keep built agents between
# restarts. Hosted use (default): temp folder, and each visitor sees only the runs from their own session.
USER_RUNS = Path(os.getenv("FORGE_RUNS_DIR") or Path(tempfile.gettempdir()) / "forgeai_runs")
SHOW_ALL_RUNS = os.getenv("FORGE_SHOW_ALL_RUNS") == "1"

st.set_page_config(page_title="ForgeAI", layout="wide")

try:  # hosted deployments keep the key in Streamlit secrets
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:
    pass


def session_runs() -> dict[str, Path]:
    """Committed demo runs plus the runs built in THIS browser session (visitors do not see each other's)."""
    runs = {f"demo: {p.parent.name}": p.parent for p in sorted(DEMO_RUNS.glob("*/agent.json"))}
    saved = [p.parent for p in sorted(USER_RUNS.glob("*/agent.json"))] if SHOW_ALL_RUNS else []
    for p in saved + [Path(x) for x in st.session_state.get("my_runs", [])]:
        if (Path(p) / "agent.json").is_file():
            runs[f"yours: {Path(p).name}"] = Path(p)
    return runs


load_env()  # local runs: pick up .env so the key tab does not claim "no key"
PROVIDER_CHOICES = ["nvidia", "groq", "openrouter", "gemini", "huggingface"]


# a model that exists for each provider (blank model box -> this, never the model names in .env)
UI_DEFAULT_MODELS = {"gemini": "gemini-2.5-flash", "nvidia": "nvidia/nemotron-3.5-bolt-e4b",
                     "groq": "openai/gpt-oss-20b", "openrouter": "meta-llama/llama-3.1-8b-instruct",
                     "huggingface": "meta-llama/Llama-3.1-8B-Instruct"}


def make_llm(budget: Budget | None = None) -> LLM:
    """Use the key typed in the API key tab if there is one, else the environment / .env."""
    key = st.session_state.get("user_key", "")
    if not key:
        return LLM(budget=budget)
    provider = st.session_state.get("user_provider") or "nvidia"
    model = st.session_state.get("user_model") or UI_DEFAULT_MODELS.get(provider)
    return LLM(provider=provider, model=model, judge_model=model, api_key=key, budget=budget)


st.title("ForgeAI - the agent that builds agents")
key_tab, chat_tab, build_tab, evidence_tab = st.tabs(
    ["API key", "Chat with an agent", "Build a new agent", "Evidence"])

with key_tab:
    st.write("Chat and Build call a language model, so they need **your own API key**. "
             "The key is kept only in this browser session's memory: it is never written to disk, "
             "never logged and never shared with other visitors. Reading the saved demo runs "
             "in the Evidence tab needs no key.")
    provider = st.selectbox("Provider", PROVIDER_CHOICES, key="user_provider")
    typed = st.text_input("API key", type="password", key="user_key_input")
    model = st.text_input("Model name (optional; blank = a sensible default, gemini-2.5-flash for Gemini)", key="user_model_input")
    if st.button("Use this key", type="primary", disabled=not typed.strip()):
        st.session_state.user_key = typed.strip()
        st.session_state.user_model = model.strip()
        st.success(f"Key set for {provider} (length {len(typed.strip())}). Now use the Chat or Build tab.")
    if st.session_state.get("user_key"):
        st.caption("A key is active for this session.")
        if st.button("Forget the key"):
            for k in ("user_key", "user_model", "user_key_input"):
                st.session_state.pop(k, None)
            st.rerun()
    elif not os.getenv("LLM_API_KEY") and not any(os.getenv(k) for k in (
            "NVIDIA_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "HF_TOKEN")):
        st.warning("No key set yet.")

with build_tab:
    st.caption("1. Brief and documents  ->  2. Clarifying questions  ->  3. Approve requirements  ->  4. Build")
    brief = st.text_area("One-paragraph brief", height=100)
    uploads = st.file_uploader("Documents", accept_multiple_files=True,
                               type=[s.lstrip(".") for s in sorted(SUPPORTED)])
    if st.button("Continue", type="primary", disabled=not (brief.strip() and uploads)):
        try:
            work = USER_RUNS / f"run_{int(time.time())}_{os.urandom(3).hex()}"
            source = work / "docs"
            source.mkdir(parents=True)
            for f in uploads:
                safe = re.sub(r"[^\w.\- ]", "_", Path(f.name).name).lstrip(".") or "file.txt"
                (source / safe).write_bytes(f.getvalue())
            docs, _ = load_folder(source)
            llm = make_llm(Budget(max_tokens=int(os.getenv("UI_MAX_TOKENS", "400000"))))
            # first pass only collects the questions; answers are gathered in the form below
            with st.spinner("Reading documents..."):
                asked: list[str] = []
                talk = interview(llm, brief.strip(), docs, lambda q: asked.append(q) or "")
            req = None
            if not talk["dialogue"]:  # the brief was clear: nothing to ask, go straight to the requirements
                with st.spinner("Brief is clear. Writing requirements and checking groundability..."):
                    req = write_requirements(llm, brief.strip(), talk)
                    req = groundability_guard(llm, req, docs)
            st.session_state.job = {"work": str(work), "brief": brief.strip(), "talk": talk, "llm": llm,
                                    "docs": docs, "req": req}
        except Exception as e:  # show every failure instead of a blank screen
            st.error(f"{type(e).__name__}: {e}")

    job = st.session_state.get("job")
    if job and not job["req"]:
        st.subheader(f"Clarifying questions (max {MAX_QUESTIONS}; blank = conservative default)")
        with st.form("answers"):
            answers = [st.text_input(d["question"], key=f"a{i}_{job['work']}")
                       for i, d in enumerate(job["talk"]["dialogue"])]
            if st.form_submit_button("Write requirements"):
                try:
                    for d, a in zip(job["talk"]["dialogue"], answers):
                        d["answer"] = a.strip() or NO_ANSWER
                    with st.spinner("Writing requirements and checking groundability..."):
                        req = write_requirements(job["llm"], job["brief"], job["talk"])
                        req = groundability_guard(job["llm"], req, job["docs"])
                    job["req"] = req
                    st.rerun()
                except LLMError as e:
                    st.error(str(e))

    if job and job["req"]:
        req = job["req"]
        for flag in req["flags"]:
            st.warning(flag)
        st.markdown(requirements_markdown(req))
        editable = {k: req[k] for k in ("agent_name", "scope", "audience", "tone", "must_answer", "must_refuse")}
        edited = st.text_area("Human checkpoint: edit before generation if needed",
                              json.dumps(editable, indent=2), height=320, key=f"edit_{job['work']}")
        if st.button("Approve and build", type="primary"):
            try:
                final = apply_edits(job["llm"], req, json.loads(edited), job["docs"])
                box, lines = st.empty(), []

                def log(line):
                    lines.append(line)
                    box.code("\n".join(lines[-25:]))

                factory = Factory(job["llm"], job["work"], log)
                factory.save_requirements(final)
                factory.save("brief.txt", job["brief"])
                with st.spinner("Building, testing and optimizing. This takes several minutes."):
                    result = factory.build(final, job["docs"])
                if result["status"] == "ok":
                    st.session_state.setdefault("my_runs", []).append(job["work"])
                    st.success("Done. Open the Chat or Evidence tab and pick your run.")
                    st.button("Refresh")
                else:
                    st.error("Blocked: the documents cannot support the brief.")
            except (LLMError, ValueError, KeyError, TypeError) as e:
                st.error(str(e))

with chat_tab:
    runs = session_runs()
    if not runs:
        st.info("No agent yet. Build one in the next tab.")
    else:
        name = st.selectbox("Agent", list(runs), key="chat_run")
        run = runs[name]
        history = st.session_state.setdefault(f"history_{run}", [])
        definition = json.loads((run / "agent.json").read_text(encoding="utf-8"))
        st.caption(f"{definition['name']} | tools: {', '.join(definition['tools']) or 'none'}")
        for turn in history:
            st.chat_message("user").write(turn["question"])
            with st.chat_message("assistant"):
                if turn["refused"]:
                    st.caption("refused")
                st.write(turn["answer"])
                if turn["citations"]:
                    st.caption("Sources: " + ", ".join(turn["citations"]))
                with st.expander("Trace"):
                    st.json({"retrieved": turn["retrieved"], "tool_calls": turn["tool_calls"],
                             "contract_repairs": turn["violations"]})
        with st.form("ask", clear_on_submit=True):
            question = st.text_input("Question", max_chars=1000)
            if st.form_submit_button("Send") and question.strip():
                try:
                    agent = Agent.load(run, make_llm())
                    with st.spinner("Thinking..."):
                        history.append(agent.ask(question.strip(), history))
                    st.rerun()
                except (LLMError, ValueError, FileNotFoundError) as e:
                    st.error(str(e))

with evidence_tab:
    runs = session_runs()
    if runs:
        run = runs[st.selectbox("Run", list(runs), key="evidence_run")]
        files = [f for f in ["report.md", "scorecard.md", "change_log.md", "requirements.md", "agent.json",
                             "eval_set.json", "eval_rejected.json", "judge_selftest.json", "run.log"]
                 if (run / f).is_file()]
        pick = st.radio("Artifact", files, horizontal=True)
        text = (run / pick).read_text(encoding="utf-8")
        if pick.endswith(".md"):
            st.markdown(text)
        else:
            st.code(text, language="json" if pick.endswith(".json") else None)
        st.download_button("Download", text, file_name=pick)
    else:
        st.info("No runs yet.")
