"""RAG Accuracy Tester — simple Q&A UI over the ATS/IDSA CAP guidelines RAG.

Ask a free-text clinical question -> retrieve passages from the FAISS index
(agents/rag.py) -> synthesize a grounded, cited answer (agents/llm.py) -> get
an automated LLM-judge groundedness/relevance score -> optionally record your
own accuracy verdict. Verdicts are logged to rag_eval_log.jsonl so accuracy
can be tracked across a session of test questions.

Run:  streamlit run rag_qa_app.py
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

from agents import rag
from agents.llm import get_llm

LOG_PATH = Path(__file__).resolve().parent / "rag_eval_log.jsonl"

EXAMPLE_QUESTIONS = [
    "How is community-acquired pneumonia diagnosed on chest imaging?",
    "What empiric antibiotics are recommended for outpatients with CAP?",
    "How should severity be assessed to decide on ICU admission?",
    "What should be done when the chest radiograph is negative but CAP is suspected?",
    "What is the treatment for lung opacity in an adult patient?",
]

st.set_page_config(page_title="RAG Accuracy Tester", page_icon="🔎", layout="wide")

st.markdown(
    """
    <style>
      .src-tag { color: #94A3B8; font-size: .8rem; }
      .score-good { color: #4ADE80; font-weight: 600; }
      .score-mid { color: #FBBF24; font-weight: 600; }
      .score-bad { color: #F87171; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# RAG + judge helpers
# ---------------------------------------------------------------------------

def answer_question(question: str, k: int) -> dict:
    passages = rag.retrieve(question, k=k)
    cited = "\n".join(f"[{i+1}] {p['text']}" for i, p in enumerate(passages))

    system = (
        "[[ROLE:qa]] You are a clinical evidence assistant. Answer the question using ONLY the "
        "numbered passages provided. Cite every claim inline as [1], [2], etc. If the passages "
        "do not contain the answer, say so explicitly instead of guessing. Be concise."
    )
    user = f"Question: {question}\n\nPassages:\n{cited}"

    try:
        text = get_llm().complete(system, user) if passages else \
            "No evidence was retrieved for this question, so no answer can be grounded."
        error = None
    except Exception as exc:  # noqa: BLE001 — surface any backend failure to the UI
        text = ""
        error = str(exc)

    return {"question": question, "answer": text, "passages": passages, "error": error}


def judge_answer(question: str, answer: str, passages: list[dict]) -> dict:
    if not answer or not passages:
        return {"groundedness": None, "relevance": None, "reason": "Skipped — no answer/evidence to judge."}

    cited = "\n".join(f"[{i+1}] {p['text']}" for i, p in enumerate(passages))
    system = (
        "[[ROLE:judge]] You are grading a RAG answer for a clinical guideline QA system. Reply ONLY "
        'with JSON: {"groundedness": 1-5, "relevance": 1-5, "reason": "..."}. groundedness = does '
        "every claim in the answer trace back to the passages (5 = fully supported, 1 = fabricated). "
        "relevance = does the answer actually address the question (5 = fully, 1 = not at all)."
    )
    user = f"Question: {question}\n\nPassages:\n{cited}\n\nAnswer to grade:\n{answer}"

    try:
        raw = get_llm().complete(system, user, json_mode=True)
        start, end = raw.find("{"), raw.rfind("}")
        data = json.loads(raw[start:end + 1]) if start >= 0 else {}
        return {
            "groundedness": data.get("groundedness"),
            "relevance": data.get("relevance"),
            "reason": data.get("reason", ""),
        }
    except Exception as exc:  # noqa: BLE001
        return {"groundedness": None, "relevance": None, "reason": f"Judge unavailable ({exc})"}


def llm_verdict(judge: dict) -> str:
    """Turn the judge's 1-5 scores into a pass/fail verdict, the same way a human
    would: both dimensions need to be strong for the answer to count as accurate."""
    g, r = judge.get("groundedness"), judge.get("relevance")
    if g is None or r is None:
        return "Unknown"
    if g >= 4 and r >= 4:
        return "Accurate"
    if g >= 3 and r >= 3:
        return "Partially accurate"
    return "Inaccurate"


def _score_class(score) -> str:
    if not isinstance(score, (int, float)):
        return ""
    if score >= 4:
        return "score-good"
    if score >= 3:
        return "score-mid"
    return "score-bad"


def load_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    rows = []
    for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def upsert_log(entry: dict) -> None:
    """Write `entry` (keyed by entry['id']), replacing any prior row with the same
    id. Used so an auto-logged question can later be updated with a human verdict."""
    rows = [r for r in load_log() if r.get("id") != entry["id"]]
    rows.append(entry)
    LOG_PATH.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Sidebar — backend status + running accuracy
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🔎 RAG Accuracy Tester")
    st.caption("ATS/IDSA CAP Guidelines — retrieval + answer QA harness")
    st.divider()

    llm_name = get_llm().name
    st.markdown(f"**LLM backend:** `{llm_name}`")
    st.markdown(f"**Retrieval backend:** `{rag.backend_name()}`")
    if llm_name == "mock":
        st.warning("No Groq API key / Ollama detected — answers are extractive "
                    "(raw passages), not LLM-synthesized. Add GROQ_API_KEY to `.env` for real generation.")

    k = st.slider("Passages to retrieve (k)", 1, 8, 4)

    st.divider()
    log_rows = load_log()
    judged = [r for r in log_rows if r.get("llm_verdict") in ("Accurate", "Partially accurate", "Inaccurate")]
    if judged:
        accurate = sum(1 for r in judged if r["llm_verdict"] == "Accurate")
        st.metric("LLM self-checked accuracy", f"{accurate / len(judged):.0%}", f"{accurate}/{len(judged)} questions")
        grounded_scores = [r["judge"]["groundedness"] for r in log_rows
                           if r.get("judge", {}).get("groundedness") is not None]
        relevance_scores = [r["judge"]["relevance"] for r in log_rows
                            if r.get("judge", {}).get("relevance") is not None]
        if grounded_scores:
            st.metric("Avg. groundedness", f"{sum(grounded_scores) / len(grounded_scores):.1f} / 5")
        if relevance_scores:
            st.metric("Avg. relevance", f"{sum(relevance_scores) / len(relevance_scores):.1f} / 5")
    else:
        st.caption("Ask a question below — every answer is auto-scored by an LLM judge, no manual rating needed.")

    rated = [r for r in log_rows if r.get("human_verdict")]
    if rated:
        h_accurate = sum(1 for r in rated if r["human_verdict"] == "Accurate")
        st.metric("Your human-rated accuracy", f"{h_accurate / len(rated):.0%}", f"{h_accurate}/{len(rated)} rated")

    if log_rows and st.button("🗑 Clear evaluation log"):
        LOG_PATH.unlink(missing_ok=True)
        st.rerun()


# ---------------------------------------------------------------------------
# Main — ask a question
# ---------------------------------------------------------------------------

st.title("Ask the guideline")
st.caption("Questions are answered from the ATS/IDSA 2019 CAP guideline PDF via the same retrieval "
           "path used by the diagnosis pipeline's Evidence Agent.")

pick = st.selectbox("Try an example question…", ["(type your own below)"] + EXAMPLE_QUESTIONS)
default_q = "" if pick == "(type your own below)" else pick
question = st.text_area("Your question", value=default_q, height=80,
                        placeholder="e.g. What empiric antibiotics are recommended for outpatients with CAP?")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving evidence and generating an answer…"):
        result = answer_question(question.strip(), k=k)
        result["judge"] = judge_answer(result["question"], result["answer"], result["passages"])
        result["llm_verdict"] = llm_verdict(result["judge"])
        result["id"] = str(uuid.uuid4())
        result["human_verdict"] = None
        result["notes"] = ""
    st.session_state.rag_result = result
    # Auto-log the LLM's self-check on every question — no manual rating required
    # for the accuracy metric to start populating.
    upsert_log({
        "id": result["id"],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": result["question"],
        "answer": result["answer"],
        "sources": [{"section": p["section"], "score": p.get("score")} for p in result["passages"]],
        "judge": result["judge"],
        "llm_verdict": result["llm_verdict"],
        "human_verdict": None,
        "notes": "",
        "llm_backend": get_llm().name,
        "rag_backend": rag.backend_name(),
    })

# ---------------------------------------------------------------------------
# Result display + evaluation
# ---------------------------------------------------------------------------

res = st.session_state.get("rag_result")
if res:
    st.divider()
    if res["error"]:
        st.error(f"LLM backend error: {res['error']}")
    else:
        st.markdown("### 🩺 Answer")
        st.markdown(res["answer"] or "_(no answer)_")

    j = res["judge"]
    verdict_icon = {"Accurate": "✅", "Partially accurate": "⚠️", "Inaccurate": "❌"}.get(res["llm_verdict"], "❔")
    st.markdown(f"### {verdict_icon} LLM self-check: **{res['llm_verdict']}**")
    c1, c2 = st.columns(2)
    with c1:
        cls = _score_class(j["groundedness"])
        val = f"{j['groundedness']}/5" if j["groundedness"] is not None else "n/a"
        st.markdown(f"**Groundedness:** <span class='{cls}'>{val}</span> "
                    f"<span class='src-tag'>(are the claims backed by the retrieved passages?)</span>",
                    unsafe_allow_html=True)
    with c2:
        cls = _score_class(j["relevance"])
        val = f"{j['relevance']}/5" if j["relevance"] is not None else "n/a"
        st.markdown(f"**Relevance:** <span class='{cls}'>{val}</span> "
                    f"<span class='src-tag'>(does it answer the question asked?)</span>", unsafe_allow_html=True)
    if j["reason"]:
        st.caption(f"Judge reasoning: {j['reason']}")

    with st.expander(f"📚 Retrieved evidence ({len(res['passages'])} passage(s))", expanded=False):
        if not res["passages"]:
            st.info("No passages retrieved for this question.")
        for i, p in enumerate(res["passages"], 1):
            st.markdown(f"**[{i}]** <span class='src-tag'>{p['source']} — {p['section']} · "
                        f"score {p.get('score', '?')}</span>", unsafe_allow_html=True)
            st.info(p["text"])

    st.markdown("### 🧑‍⚕️ Optional: your own verdict")
    st.caption("The LLM self-check above already logs an automatic accuracy verdict for every question. "
               "Add your own rating here if you want to spot-check the judge against your own read of the evidence.")
    verdict = st.radio("Is this answer accurate?", ["Accurate", "Partially accurate", "Inaccurate"],
                        horizontal=True, index=None, key=f"verdict_{res['id']}")
    notes = st.text_input("Notes (optional)", key=f"notes_{res['id']}")
    if st.button("Save your rating") and verdict:
        upsert_log({
            "id": res["id"],
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "question": res["question"],
            "answer": res["answer"],
            "sources": [{"section": p["section"], "score": p.get("score")} for p in res["passages"]],
            "judge": j,
            "llm_verdict": res["llm_verdict"],
            "human_verdict": verdict,
            "notes": notes,
            "llm_backend": llm_name,
            "rag_backend": rag.backend_name(),
        })
        st.success("Saved. See your rating vs. the LLM's self-check in the sidebar.")
        st.rerun()

# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------

log_rows = load_log()
if log_rows:
    st.divider()
    st.markdown("### 📈 Evaluation history")
    icons = {"Accurate": "✅", "Partially accurate": "⚠️", "Inaccurate": "❌", "Unknown": "❔"}
    for r in reversed(log_rows[-20:]):
        icon = icons.get(r.get("llm_verdict"), "•")
        g, rel = r.get("judge", {}).get("groundedness"), r.get("judge", {}).get("relevance")
        line = f"{icon} **{r['question']}** — LLM: {r.get('llm_verdict', '?')}"
        if g is not None:
            line += f" (grounded {g}/5, relevant {rel}/5)"
        if r.get("human_verdict"):
            line += f" · you rated: {r['human_verdict']}"
        if r.get("notes"):
            line += f" · _{r['notes']}_"
        st.markdown(line)
