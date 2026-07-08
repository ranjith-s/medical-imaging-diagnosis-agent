# Agentic Layer Design — PneumoScan AI

**Scope:** Nodes 3–7 of the architecture (Explainability, Patient Metadata, Multi-Agent Clinical Reasoning, Medical RAG, Clinical Verification) plus the Human-in-the-Loop handoff. Node 2 (Chest X-ray Analysis / CNN) is owned separately by the ML squad and is treated here as an upstream input.

This document is the contract the Agentic squad builds against. A runnable skeleton implementing everything below already lives in `agents/`, `pipeline.py`, and is wired into `app.py`. The LLM runs on **local Ollama** (Llama 3.1 8B by default) with a **mock fallback** so the whole thing runs before Ollama/GPU/models are available.

---

## 1. The big picture — how the layers connect

```
   ┌──────────────────────────────────────────────────────────┐
   │ vision JSON  ·  Node 2 (Chest X-ray Analysis, ML squad)  │
   │ {patient_id, classification, confidence, bounding_boxes} │
   └────────────────────────────┬─────────────────────────────┘
                                │
             ┌──────────────────┴──────────────────┐
             ▼                                     ▼
   ┌────────────────────┐                ┌────────────────────┐
   │ Node 3             │                │ Node 4             │
   │ Explainability     │                │ Patient Metadata   │
   │ Grad-CAM + IoU     │                │ risk rules         │
   │ (deterministic)    │                │ (deterministic)    │
   └─────────┬──────────┘                └─────────┬──────────┘
             │ explain                             │ patient_context
             └──────────────────┬──────────────────┘
                                ▼
   ┌──────────────────────────────────────────────────────────┐
   │ Node 5 · Multi-Agent Clinical Reasoning  (LangGraph)     │
   │                                                          │
   │ Diagnosis ─► Evidence ─► Verifier(N7) ─► Report ─► END   │
   │     ▲           │           │                            │
   │     │           ▼ calls     │  route:                    │
   │     │     ┌───────────┐     │  PASSED  → Report → END    │
   │     │     │ Node 6·RAG│     │  FLAGGED → back to         │
   │     │     │ FAISS +   │     │  Diagnosis (max 2)         │
   │     │     │ ATS/IDSA  │     │                            │
   │     │     └───────────┘     │                            │
   │     └◄───── loop back ──────┘                            │
   │                                                          │
   └──────────┬───────────────────────────────────────────────┘
              │  final_report + verification
              ▼
   ┌──────────────────────┐            ┌──────────────────────┐
   │ Node 9 · Human-in-   │   approve  │ Node 10 · Final      │
   │ the-Loop (Streamlit) │  ────────► │ Report (.md): class, │
   │ Approve / Revise     │            │ box, Grad-CAM, conf, │
   │                      │  ◄ revise  │ evidence, sign-off   │
   └──────────┬───────────┘            └──────────────────────┘
              └───────────────────► back into Diagnosis Agent
```

**One rule ties it together:** every node reads and writes a single shared object, `CaseState` (`agents/state.py`). Each node only adds its own sub-dict; nothing reaches back into another node's internals. That is what lets the five components be built and tested independently.

---

## 2. The shared state object (`CaseState`)

| Key | Written by | Shape | Purpose |
|---|---|---|---|
| `vision` | Node 2 (upstream) | `{patient_id, classification, confidence, bounding_boxes[]}` | Model output; read-only to the agentic layer |
| `metadata` | UI / DICOM | `{age, sex, view_position}` | Raw patient demographics |
| `explain` | Node 3 | `{gradcam_path, gradcam_box, focus_region, gradcam_detector_iou}` | Explainability artifacts |
| `patient_context` | Node 4 | `{metadata_valid, risk_factors[], context_note}` | Clinical context for prompts + checks |
| `draft_diagnosis` | Node 5 Diagnosis | `{findings, impression, differential}` | Structured draft |
| `evidence` | Node 5 Evidence | `[{source, section, text, score}]` | Retrieved guideline passages |
| `verification` | Node 7 | `{status, checks[], calibrated_confidence, feedback_for_revision}` | Gate + calibration |
| `final_report` | Node 5 Report | markdown string | The clinical report |
| `revision_count`, `human_feedback`, `trace` | control | ints / str / list | Loop control + debug log |

`new_state(vision, metadata, human_feedback)` seeds a fresh case; `log(state, msg)` appends to `trace` (the ordered list of nodes that ran — visible in the CLI and useful for the demo).

---

## 3. Node 3 — Explainability Agent

| | |
|---|---|
| **File** | `agents/explainability.py` |
| **LLM?** | No — pure computer vision / math |
| **Input** | `state.vision` (predicted class + detector box). *Real version also needs the trained CNN + preprocessed image tensor from the ML squad.* |
| **Process** | (1) Register forward/backward hooks on the CNN's last conv block; (2) backprop the predicted logit → weight activations → Grad-CAM heatmap; (3) save an overlay PNG; (4) threshold the heatmap at 0.5·max → largest connected component → derived bounding box; (5) compute `IoU(gradcam_box, detector_box)`. |
| **Tools** | `pytorch-grad-cam` (or manual hooks), OpenCV/NumPy, PIL |
| **Output** | `state.explain = {gradcam_path, gradcam_box, focus_region, gradcam_detector_iou}` |
| **Consumers** | Diagnosis Agent (uses `focus_region` in its prompt), Verifier (uses IoU as a check), UI (shows the heatmap) |
| **Skeleton note** | Ships the interface + a mock that derives `focus_region`/IoU from the detector box, so the graph runs before the CNN exists. Replace at the `# TODO(ML-5)` marker; keep the output shape identical. This is ML-5's workstream in TEAM_PLAN. |

**Why IoU matters:** it is the "explainability validation" brownie point — high IoU means the model's attention actually sits on the lesion it reported, not on an artifact.

---

## 4. Node 4 — Patient Metadata Agent

| | |
|---|---|
| **File** | `agents/metadata_agent.py` |
| **LLM?** | No — deterministic rule table |
| **Input** | `state.metadata = {age, sex, view_position}` (from the DICOM header or the UI form) |
| **Process** | Validate ranges (age 0–120, sex ∈ {M,F}, view ∈ {PA,AP}); derive risk modifiers via rules — age ≥ 65 = elevated CAP risk/severity; age < 5 = pediatric caution; AP view = reduced diagnostic quality; flag missing/invalid fields. Emit a one-paragraph `context_note`. |
| **Output** | `state.patient_context = {metadata_valid, risk_factors[], context_note}` |
| **Consumers** | Diagnosis Agent (injects `context_note` into its prompt), Verifier (metadata-consistency check) |

Keeping this deterministic (not an LLM) means metadata reasoning is auditable and never hallucinated.

---

## 5. Node 5 — Multi-Agent Clinical Reasoning (the LangGraph core)

**File:** `agents/reasoning.py`. A LangGraph `StateGraph` over `CaseState` with four nodes and a revision loop. If LangGraph isn't installed, `build_graph()` returns a plain-Python runner with identical semantics.

| Agent | LLM role tag | Input | Output | What it does |
|---|---|---|---|---|
| **Diagnosis Agent** | `[[ROLE:diagnosis]]` | vision + explain.focus_region + patient_context + any revision feedback | `draft_diagnosis` (JSON: findings/impression/differential) | Drafts structured findings; hedges when confidence is low; must not invent findings beyond the provided evidence |
| **Evidence Agent** | (no LLM; builds queries) | `draft_diagnosis.impression` + classification | `evidence[]` | Builds 1–3 retrieval queries, calls the RAG tool (Node 6), de-dupes, attaches top passages with citations |
| **Verifier Agent** | `[[ROLE:verify_consistency]]` (optional) | everything upstream | `verification` | Node 7 — see §7. Runs as a graph node and decides routing |
| **Report Agent** | `[[ROLE:report]]` | draft + evidence + verification | `final_report` | Writes Findings / Impression / Recommendation with `[n]` citations; appends a warning block if the case was FLAGGED |

**Routing (`_route`)**
- Verifier `PASSED` → Report → END.
- Verifier `FLAGGED` and `revision_count < 2` → back to Diagnosis Agent, carrying `verification.feedback_for_revision`.
- Verifier `FLAGGED` and revisions exhausted → Report anyway, stamped "needs careful human review".

The revision counter is incremented **inside** `diagnosis_agent` (a real node), not inside the router — LangGraph does not persist state mutations made by conditional-edge functions, so putting it in the router causes an infinite loop. (This was a real bug found and fixed during the build.)

**Human revision:** when the clinician clicks *Revise* in the UI, `pipeline.run_case(..., human_feedback=...)` starts a fresh run with `human_feedback` set; it is kept for the whole run so it survives internal revision loops and steers every diagnosis pass.

---

## 6. Node 6 — Medical RAG Agent

**File:** `agents/rag.py`. Called only by the Evidence Agent.

**Offline ingestion** (`build_index(pdf)` — run once):
`ATS/IDSA 2019 CAP guidelines PDF → pypdf text extraction → sentence-aware ~500-token chunks (sentence-level overlap), tagged with the nearest section heading + page → sentence-transformers embeddings (local, biomedical PubMedBERT by default) → FAISS IndexFlatIP → persist knowledge/index.faiss + chunks.json + meta.json.`
Command: `python -m agents.rag build ajrccm_200_7_e45.pdf`
Default encoder = `pritamdeka/S-PubMedBert-MS-MARCO` (biomedical, retrieval-tuned). Indexing is a one-time offline step, so it runs on **GPU when available** for accuracy; runtime query embedding runs on **CPU** (`RAG_QUERY_DEVICE`, default `cpu`) so the encoder never touches the 24 GB budget while the vision model + LLM are loaded. Swap the model via `RAG_EMBED_MODEL` (e.g. `all-MiniLM-L6-v2` for a tiny/fast build, or `BAAI/bge-large-en-v1.5` with `RAG_QUERY_PREFIX`); `meta.json` records which model/prefixes built the index and a load-time warning fires on mismatch.

**Runtime** (`retrieve(query, k=4)`):
Embed the query → cosine top-k → return `[{source, section, text, score}]`, dropping anything below score 0.35 to avoid junk citations — but the single best passage is always kept, so retrieval never returns empty (an empty result would spuriously trip the Verifier's evidence check).

**Retrieval quality check** (Day-1 milestone): `python -m agents.rag query "lung opacity adult treatment"` or `python -m agents.rag test` (canned clinical queries) prints top passages, scores, and the live backend.

**Graceful degradation:** if FAISS / sentence-transformers / a built index aren't present, retrieval falls back to keyword-overlap scoring over `knowledge/fallback_snippets.json` (six curated ATS/IDSA recommendations, already in the repo). `backend_name()` reports which path is live (`faiss` vs `fallback-snippets`). This is why the pipeline returns real citations today, before anyone has installed FAISS or downloaded the PDF.

**Optional bonus:** a Semantic Scholar API tool (online-only, off by default) can be added as a second retrieval source.

**Data sources & where they come from:**
| Source | Status | Where |
|---|---|---|
| ATS/IDSA CAP Guidelines 2019 (PDF) | primary evidence | AG-1 downloads into `knowledge/` |
| `fallback_snippets.json` | always-on safety net | in repo |
| Semantic Scholar API | optional | live API, needs internet |

---

## 7. Node 7 — Clinical Verification Agent

**File:** `agents/verifier.py`. Deterministic gate + optional LLM consistency check + confidence calibration. This is the component that makes the system *agentic* rather than "a model with a wrapper" — it can reject the pipeline's own draft and force a revision.

**Inputs:** `vision`, `explain`, `patient_context`, `draft_diagnosis`, `evidence`.

**Checks (all must pass for `PASSED`):**
1. **Calibrated confidence ≥ 0.70.** Applies temperature scaling first (see below).
2. **Grad-CAM / detector IoU ≥ 0.50** (only when a finding with boxes exists) — attention must match the reported lesion.
3. **Metadata consistency** — metadata valid; AP-view / age flags surfaced when relevant.
4. **Evidence supports impression** — non-empty retrieval with at least one passage scoring ≥ 0.35.
5. **Draft matches classification** — rule check (with negation handling, so "no evidence of pneumonia" is *not* read as a positive finding), escalated to an LLM double-check for finding cases.

**Confidence calibration:** `calibrated = sigmoid(logit(prob) / T)` where `T` comes from `knowledge/calibration.json` produced by the ML squad's temperature-scaling step (identity `T=1.0` if the file is absent). This directly targets the ECE metric.

**Output:** `state.verification = {status: PASSED|FLAGGED, checks[], calibrated_confidence, feedback_for_revision}`. The `checks[]` list is what the UI renders in the Verifier Log tab; `feedback_for_revision` is the text fed back to the Diagnosis Agent on a loop.

---

## 8. Human-in-the-Loop (Nodes 9 → 10)

Handled by the Streamlit UI (`app.py`), not the graph:
- **Approve** → stamps an approval timestamp and enables the downloadable final report (Node 10) containing classification, boxes, Grad-CAM, calibrated confidence, evidence citations, verifier status, and approval status.
- **Revise** → re-runs `pipeline.run_ui_case(..., human_feedback=<clinician text>)`, which re-enters the reasoning graph at the Diagnosis Agent; the revised report replaces the previous one.

---

## 9. Data & dependency summary (what each layer needs, and from where)

| Layer | Needs | From |
|---|---|---|
| Node 3 Explainability | trained CNN, image tensor, predicted class | ML squad (Node 2) |
| Node 4 Metadata | age/sex/view | UI form or DICOM header (ML squad's converter) |
| Node 5 Diagnosis | vision + explain + patient_context | Nodes 2/3/4 |
| Node 5 Evidence | draft impression | Node 5 Diagnosis; calls Node 6 |
| Node 6 RAG | guidelines PDF (or fallback snippets) | AG-1 download / repo |
| Node 7 Verifier | all upstream + `calibration.json` | Nodes 2–6 + ML squad calibration |
| Node 5 Report | draft + evidence + verification | Nodes 5/6/7 |
| Node 9 HITL | final_report + verification + images | Node 5 + Node 3 |

---

## 10. Runtime & VRAM budget (24 GB target)

| Component | Footprint | Notes |
|---|---|---|
| CNN (DenseNet/ResNet) inference | ~1–2 GB | ML squad |
| Ollama LLM (Llama 3.1 8B, 4-bit) | ~5–6 GB | reasoning + report |
| Embeddings (PubMedBERT, query-time) | ~0.4 GB | runs on CPU (`RAG_QUERY_DEVICE=cpu`) — off the GPU budget; indexing uses GPU one-time |
| FAISS index | tens of MB | CPU |
| **Total** | **well under 24 GB** | supports the "full local, offline" brownie point |

Fallback ladder if VRAM/latency is tight: Llama 3.2 3B / Qwen2.5 3B (quantized), shorter prompts, capped report length.

---

## 11. How to run & verify

```bash
# Smoke-test the agentic layer on a mock vision case (no Ollama, no FAISS needed):
python -m pipeline --case borderline      # FLAGGED, loops through 2 revisions
python -m pipeline --case normal          # PASSED, 0 revisions
python -m pipeline --case pneumonia       # PASSED, 0 revisions

# Force the mock LLM even if Ollama is up (deterministic demo):
AGENTS_FORCE_MOCK=1 python -m pipeline --case borderline

# Real LLM: start Ollama, pull a model, then run — report text will differ:
ollama pull llama3.1:8b
python -m pipeline --case pneumonia

# Build the real FAISS index from the guideline PDF (needs faiss-cpu, sentence-transformers, pypdf):
python -m agents.rag build ajrccm_200_7_e45.pdf
python -m agents.rag test          # sanity-check retrieval quality

# Full UI:
streamlit run app.py
```

**Verified during the build (mock LLM + fallback RAG):** all three cases route correctly; the borderline case FLAGS on low calibrated confidence and loops twice; the Streamlit Verifier Log shows the live check results; the Revise button re-enters the graph and the report visibly incorporates the clinician's typed feedback; Approve produces a downloadable report.

---

## 12. File map

| File | Role |
|---|---|
| `agents/state.py` | `CaseState` schema + helpers |
| `agents/llm.py` | Ollama client + deterministic MockLLM fallback |
| `agents/explainability.py` | Node 3 (interface + mock) |
| `agents/metadata_agent.py` | Node 4 (rules) |
| `agents/rag.py` | Node 6 (`build_index` + `retrieve` + fallback) |
| `agents/verifier.py` | Node 7 (checks + temperature scaling) |
| `agents/reasoning.py` | Node 5 (LangGraph graph + sequential fallback) |
| `pipeline.py` | Orchestration entry point (`run_case`, `run_ui_case`, CLI) |
| `app.py` | Streamlit UI + Human-in-the-Loop |
| `knowledge/fallback_snippets.json` | Always-on RAG safety net |
| `knowledge/calibration.json` | (ML squad) temperature-scaling factor — optional |
