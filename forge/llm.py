"""Provider-agnostic client for any OpenAI-compatible chat endpoint.

Every stage of the factory goes through LLM.json(), which assumes the model is
small and unreliable: it extracts JSON from noisy text, validates required keys,
and re-asks with the parse error before giving up.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import requests

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-20b"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "meta-llama/llama-3.1-8b-instruct"),
    "huggingface": ("https://router.huggingface.co/v1", "HF_TOKEN", "meta-llama/Llama-3.1-8B-Instruct"),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "nvidia/nemotron-3.5-bolt-e4b"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemma-4-26b-a4b-it"),
    "ollama": ("http://localhost:11434/v1", None, "qwen2.5:3b"),
    "custom": (None, "LLM_API_KEY", None),
}


class LLMError(RuntimeError):
    pass


def load_env(path: str | os.PathLike = ".env") -> None:
    """Minimal .env loader. Existing environment variables win."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


class Budget:
    """Token / wall-clock budget shared by every stage of one factory run."""

    def __init__(self, max_tokens: int = 0, max_seconds: float = 0):
        self.max_tokens, self.max_seconds = max_tokens, max_seconds
        self.start = time.time()
        self.tokens = 0
        self.calls = 0
        self.by_stage: dict[str, int] = {}

    def add(self, stage: str, tokens: int) -> None:
        self.tokens += tokens
        self.calls += 1
        self.by_stage[stage] = self.by_stage.get(stage, 0) + tokens

    def exhausted(self) -> str | None:
        if self.max_tokens and self.tokens >= self.max_tokens:
            return f"token budget exhausted ({self.tokens}/{self.max_tokens})"
        if self.max_seconds and time.time() - self.start >= self.max_seconds:
            return f"time budget exhausted ({self.max_seconds:.0f}s)"
        return None

    def snapshot(self) -> dict:
        return {"tokens": self.tokens, "calls": self.calls,
                "seconds": round(time.time() - self.start, 1), "tokens_by_stage": dict(self.by_stage),
                "max_tokens": self.max_tokens, "max_seconds": self.max_seconds}


def extract_json(text: str):
    """Return the first JSON object/array found in text, tolerating fences, prose and trailing commas."""
    if text is None:
        raise ValueError("empty response")
    text = re.sub(r"<(think|thought)>.*?</\1>", "", text, flags=re.S)
    decoder = json.JSONDecoder(strict=False)
    for candidate in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        for m in re.finditer(r"[{\[]", candidate):
            try:
                return decoder.raw_decode(candidate[m.start():])[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("no valid JSON found in response")


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None,
                 budget: Budget | None = None, api_key: str | None = None,
                 judge_model: str | None = None):
        load_env()
        provider = (provider or os.getenv("LLM_PROVIDER") or "groq").lower()
        if provider not in PROVIDERS:
            raise LLMError(f"unknown LLM_PROVIDER '{provider}'. Choose from {', '.join(PROVIDERS)}")
        base, key_var, default_model = PROVIDERS[provider]
        self.provider = provider
        self.base_url = (os.getenv("LLM_BASE_URL") or base or "").rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.judge_model = judge_model or os.getenv("JUDGE_MODEL") or self.model
        # an explicit key (e.g. typed into the web UI) is kept on this object only, never in os.environ
        self.api_key = api_key or os.getenv("LLM_API_KEY") or (os.getenv(key_var) if key_var else None)
        self.budget = budget or Budget()
        self.min_interval = float(os.getenv("LLM_MIN_INTERVAL", "0"))
        self._last_call = 0.0
        if not self.base_url or not self.model:
            raise LLMError("set LLM_BASE_URL and LLM_MODEL for the custom provider")
        if key_var and not self.api_key:
            raise LLMError(f"no API key: set {key_var} (or LLM_API_KEY) in the environment or .env")

    def chat(self, messages: list[dict], stage: str = "other", temperature: float = 0.0,
             max_tokens: int = 900, model: str | None = None) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": model or self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens, "seed": 7}
        if "gpt-oss" in payload["model"] and self.provider != "ollama":
            # reasoning tokens count against max_tokens: leave headroom or short replies come back empty
            payload.update(max_tokens=max_tokens + 1200, reasoning_effort="low")
        thinks = ("gemma" in payload["model"] and self.provider == "gemini") or                  ("nemotron" in payload["model"] and "bolt" not in payload["model"])
        if thinks:
            payload["max_tokens"] = max_tokens + 1200  # room in case the model thinks before answering
        last = ""
        for attempt in range(8):
            wait = self.min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            try:
                r = requests.post(f"{self.base_url}/chat/completions", headers=headers,
                                  json=payload, timeout=180)
            except requests.RequestException as e:
                last = f"network error: {type(e).__name__}"
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code == 200:
                data = r.json()
                try:
                    content = data["choices"][0]["message"].get("content") or ""
                except (KeyError, IndexError, TypeError):
                    last = f"malformed response: {str(data)[:200]}"
                    time.sleep(2)
                    continue
                used = (data.get("usage") or {}).get("total_tokens")
                if not used:
                    used = (sum(len(m["content"]) for m in messages) + len(content)) // 4
                self.budget.add(stage, used)
                return re.sub(r"<(think|thought)>.*?</\1>", "", content, flags=re.S).strip()
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code == 400 and "seed" in r.text and "seed" in payload:
                payload.pop("seed")
                continue
            if r.status_code == 400 and "reasoning_effort" in r.text and "reasoning_effort" in payload:
                payload.pop("reasoning_effort")
                continue
            rejects_system = re.search(r"(system|developer) (instruction|role)", r.text, re.I)
            if r.status_code == 400 and rejects_system and payload["messages"][0]["role"] == "system":
                # some hosted Gemma models reject a system role: fold it into the first user turn
                system, first, *rest = payload["messages"]
                merged = system["content"] + "\n\n" + first["content"]
                payload["messages"] = [{"role": "user", "content": merged}, *rest]
                continue
            if r.status_code == 429 or r.status_code >= 500:
                try:
                    delay = float(r.headers.get("retry-after", ""))
                except ValueError:
                    delay = min(2 ** attempt + 1, 60)
                if delay > 300:
                    raise LLMError(f"rate limit asks to wait {delay:.0f}s (daily quota?). {last}")
                time.sleep(delay + 0.5)
                continue
            break
        raise LLMError(f"LLM call failed: {last}")

    def json(self, system: str, user: str, stage: str, required: tuple[str, ...] = (),
             retries: int = 2, max_tokens: int = 900, temperature: float = 0.0,
             model: str | None = None) -> dict:
        messages = [{"role": "system", "content": system + "\nReply with ONE JSON object and nothing else."},
                    {"role": "user", "content": user}]
        error = ""
        for attempt in range(retries + 1):
            raw = self.chat(messages, stage=stage, max_tokens=max_tokens, model=model,
                            temperature=temperature if attempt == 0 else 0.2)
            try:
                obj = extract_json(raw)
                if not isinstance(obj, dict):
                    raise ValueError("top level must be a JSON object")
                missing = [k for k in required if k not in obj]
                if missing:
                    raise ValueError(f"missing keys: {', '.join(missing)}")
                return obj
            except ValueError as e:
                error = str(e)
                messages = messages[:2] + [
                    {"role": "assistant", "content": raw[:1500] or "(empty)"},
                    {"role": "user", "content": f"That reply was invalid ({error}). Send only the corrected JSON object."}]
        raise LLMError(f"model never produced valid JSON at stage '{stage}': {error}")
