"""LLM client — local Ollama with a deterministic mock fallback.

The whole agentic layer calls `get_llm().complete(system, user)`. If Ollama is
reachable and AGENTS_FORCE_MOCK is not set, real generation is used; otherwise a
MockLLM returns canned, structure-preserving text so the pipeline always runs
(no network, no GPU, no model download required).

Env:
  OLLAMA_MODEL       preferred model; if unset or not pulled, the first
                     available model from PREFERRED_MODELS is used
  OLLAMA_HOST        default "http://localhost:11434"
  AGENTS_FORCE_MOCK  "1" to force the mock even if Ollama is up
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# Preference order used to auto-select a pulled chat model when OLLAMA_MODEL is
# unset or not installed. Strongest-that-fits-first; all sit well within 24 GB
# alongside the vision model. Embedding-only models (e.g. nomic-embed-text) are
# never chat models and are excluded by _pick_model.
PREFERRED_MODELS = (
    "llama3.1:8b",
    "qwen2.5:7b-instruct-q8_0",
    "qwen2.5:7b",
    "mistral:latest",
    "llama3.2:3b",
)
_EMBED_HINTS = ("embed", "nomic-embed", "bge-", "minilm")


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


def _available_models(host: str) -> list[str] | None:
    """Return the list of model tags Ollama has pulled, or None if unreachable."""
    try:
        import requests
        r = requests.get(f"{host}/api/tags", timeout=1.5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return None


def _pick_model(available: list[str]) -> str | None:
    """Choose a chat model from what Ollama has pulled.

    Honours OLLAMA_MODEL when it is set and installed; otherwise walks
    PREFERRED_MODELS; otherwise takes the first non-embedding model available.
    Returns None if nothing usable is installed (→ caller falls back to mock).
    """
    chat = [m for m in available if not any(h in m.lower() for h in _EMBED_HINTS)]
    if DEFAULT_MODEL and DEFAULT_MODEL in available:
        return DEFAULT_MODEL
    for pref in PREFERRED_MODELS:
        if pref in available:
            return pref
    return chat[0] if chat else None


@lru_cache(maxsize=1)
def get_llm() -> BaseLLM:
    """Return the active LLM, chosen once per process.

    Uses a real Ollama model only if the server is up AND a usable chat model is
    actually pulled — otherwise the deterministic MockLLM, so the pipeline never
    crashes on a missing model (e.g. the default not being installed)."""
    if os.environ.get("AGENTS_FORCE_MOCK") == "1":
        return MockLLM()
    available = _available_models(OLLAMA_HOST)
    if available is None:
        return MockLLM()          # server down
    model = _pick_model(available)
    if model is None:
        return MockLLM()          # server up but no chat model pulled
    if DEFAULT_MODEL and model != DEFAULT_MODEL:
        print(f"[llm] OLLAMA_MODEL='{DEFAULT_MODEL}' not installed; "
              f"using '{model}' instead.")
    return OllamaLLM(model)
