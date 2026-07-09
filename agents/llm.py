"""LLM client — Groq API, local Ollama, or a deterministic mock fallback.

The whole agentic layer calls `get_llm().complete(system, user)`. Backend
selection (see `get_llm`): Groq (if GROQ_API_KEY is set) -> Ollama (if
reachable) -> MockLLM, which returns canned, structure-preserving text so the
pipeline always runs with no network, no GPU, no model download required.

Env:
  GROQ_API_KEY       if set, use Groq's hosted API (takes priority over Ollama)
  GROQ_MODEL         default "llama-3.3-70b-versatile"
  OLLAMA_MODEL       default "llama3.1:8b"
  OLLAMA_HOST        default "http://localhost:11434"
  AGENTS_FORCE_MOCK  "1" to force the mock even if Groq/Ollama are up

A `.env` file in the project root (see `.env.example`) is loaded automatically
if python-dotenv is installed.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_HOST = "https://api.groq.com/openai/v1"


class BaseLLM:
    name = "base"

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    def __init__(self, model: str = DEFAULT_MODEL, host: str = OLLAMA_HOST):
        self.model = model
        self.host = host
        self.name = f"ollama:{model}"

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        import requests  # local import so the module loads even without requests

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        }
        if json_mode:
            payload["format"] = "json"
        r = requests.post(f"{self.host}/api/chat", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


class GroqLLM(BaseLLM):
    def __init__(self, model: str = GROQ_MODEL, api_key: str | None = None):
        self.model = model
        self.api_key = api_key or os.environ["GROQ_API_KEY"]
        self.name = f"groq:{model}"

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        import requests  # local import so the module loads even without requests

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        r = requests.post(
            f"{GROQ_HOST}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


class MockLLM(BaseLLM):
    """Deterministic canned responses keyed by a marker in the system prompt.

    Real prompts embed a `[[ROLE:diagnosis]]` style tag so the mock can return a
    role-appropriate, JSON-shaped reply. Output mirrors the real schema so
    downstream parsing is exercised identically in both modes."""

    name = "mock"

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        role = "generic"
        for tag in ("diagnosis", "report", "verify_consistency", "qa", "judge"):
            if f"[[ROLE:{tag}]]" in system:
                role = tag
                break

        # Pull a few signals out of the user payload to make the mock reactive.
        cls = _find(user, "classification:")
        feedback = "REVISION" if "REVISION FEEDBACK" in user else ""
        clinician = _find(user, "REVISION FEEDBACK (clinician):")

        if role == "diagnosis":
            if cls == "Normal":
                body = {
                    "findings": "Clear, well-aerated lung fields bilaterally. No focal consolidation, effusion, or pneumothorax.",
                    "impression": "No radiographic evidence of pneumonia.",
                    "differential": "None warranted on imaging.",
                }
            elif cls == "Lung Opacity":
                zone = _find(user, "focus_region:") or "affected lung zone"
                if clinician:
                    extra = f" Re-examined per clinician note (\"{clinician}\"); findings adjusted accordingly."
                elif feedback:
                    extra = " Re-examined per reviewer feedback; opacity persists on second read."
                else:
                    extra = ""
                body = {
                    "findings": f"Focal increased opacity in the {zone}, consistent with consolidation.{extra}",
                    "impression": "Findings consistent with community-acquired pneumonia (CAP).",
                    "differential": "Atelectasis, aspiration, or early neoplasm less likely given the pattern.",
                }
            else:
                body = {
                    "findings": "Non-specific abnormality without a clear consolidative pattern.",
                    "impression": "Abnormal chest radiograph, not clearly pneumonia.",
                    "differential": "Consider nodule, scarring, or technical artifact.",
                }
            return json.dumps(body)

        if role == "report":
            return (
                "**Findings:** " + (_find(user, "findings:") or "See structured findings.") + "\n\n"
                "**Impression:** " + (_find(user, "impression:") or "See impression.") + "\n\n"
                "**Recommendation:** Per ATS/IDSA 2019 guidance, correlate clinically and follow "
                "severity-based management [1]. See cited evidence for details [2]."
            )

        if role == "verify_consistency":
            # Mock always agrees the draft matches the label (deterministic checks
            # in verifier.py do the real gating).
            return json.dumps({"consistent": True, "reason": "Draft impression matches the model classification."})

        if role == "qa":
            # No real generation available — return the passages verbatim (extractive)
            # so the RAG QA app still works end-to-end without Groq/Ollama.
            passages = re.findall(r"\[(\d+)\]\s*[^\n]*\n(.+?)(?=\n\[\d+\]|\Z)", user, re.S)
            if not passages:
                return "No answer could be generated (no LLM backend and no evidence retrieved)."
            lines = [f"{text.strip()} [{n}]" for n, text in passages]
            return ("(Mock LLM — no Groq/Ollama backend active, showing retrieved passages "
                    "verbatim instead of a synthesized answer.)\n\n" + " ".join(lines))

        if role == "judge":
            return json.dumps({
                "groundedness": 3, "relevance": 3,
                "reason": "Mock judge — no LLM backend active, this is a placeholder score.",
            })

        return "OK"


def _find(text: str, key: str) -> str:
    """Grab the value following `key` up to end-of-line, from a labeled prompt."""
    for line in text.splitlines():
        if key in line:
            return line.split(key, 1)[1].strip()
    return ""


def _ollama_up(host: str) -> bool:
    try:
        import requests
        requests.get(f"{host}/api/tags", timeout=1.5).raise_for_status()
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def get_llm() -> BaseLLM:
    """Return the active LLM, chosen once per process: Groq -> Ollama -> Mock."""
    if os.environ.get("AGENTS_FORCE_MOCK") == "1":
        return MockLLM()
    if os.environ.get("GROQ_API_KEY"):
        return GroqLLM()
    if _ollama_up(OLLAMA_HOST):
        return OllamaLLM()
    return MockLLM()
