"""LLM client — local Ollama with a deterministic mock fallback.

The whole agentic layer calls `get_llm().complete(system, user)`. If Ollama is
reachable and AGENTS_FORCE_MOCK is not set, real generation is used; otherwise a
MockLLM returns canned, structure-preserving text so the pipeline always runs
(no network, no GPU, no model download required).

Env:
  OLLAMA_MODEL       default "llama3.1:8b"
  OLLAMA_HOST        default "http://localhost:11434"
  AGENTS_FORCE_MOCK  "1" to force the mock even if Ollama is up
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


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


class MockLLM(BaseLLM):
    """Deterministic canned responses keyed by a marker in the system prompt.

    Real prompts embed a `[[ROLE:diagnosis]]` style tag so the mock can return a
    role-appropriate, JSON-shaped reply. Output mirrors the real schema so
    downstream parsing is exercised identically in both modes."""

    name = "mock"

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        role = "generic"
        for tag in ("diagnosis", "report", "verify_consistency"):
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
    """Return the active LLM, chosen once per process."""
    if os.environ.get("AGENTS_FORCE_MOCK") == "1":
        return MockLLM()
    if _ollama_up(OLLAMA_HOST):
        return OllamaLLM()
    return MockLLM()
