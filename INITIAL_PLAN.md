# Team Plan — Autonomous Medical Imaging Diagnosis & Clinical Decision Agent

**Hackathon Problem Statement #05 · 2 days · Team of 10 (5 AI/ML + 5 Agentic AI) · Hardware: 1× NVIDIA 24 GB GPU**

---

## 1. What we're building, in plain English

Imagine a hospital workflow, where every role is played by software:

| Hospital role | Our system | Who builds it |
|---|---|---|
| Radiologist's eyes | A deep learning model that looks at a chest X-ray and says "pneumonia-like opacity here" with a bounding box + confidence score | AI/ML squad |
| "Show your work" | Grad-CAM heatmap showing *where* the model looked (so we know it focused on lungs, not artifacts) | AI/ML squad |
| Medical librarian | RAG: official pneumonia guidelines (ATS/IDSA 2019) stored in a FAISS vector database; relevant passages retrieved to back the diagnosis with real evidence | Agentic squad |
| Panel of doctors conferring | LangGraph multi-agent pipeline: Diagnosis Agent → Evidence Agent → Verifier Agent → Report Agent | Agentic squad |
| Attending physician signs off | Streamlit UI showing image, heatmap, box, report, confidence — with **Approve / Revise** buttons (Human-in-the-Loop) | Agentic squad |

### The one rule that lets 10 people work in parallel

The two halves connect through **a single JSON contract**. The ML squad's *only* job is to turn an image into this JSON. The Agentic squad's *only* job is to turn this JSON + patient metadata into a verified, evidence-backed, human-approved report.

**Agree on this JSON in hour 1. Nobody waits for anybody.**

```json
{
  "patient_id": "abc-123",
  "classification": "Lung Opacity",          // Normal | Lung Opacity | Other Abnormality
  "confidence": 0.87,                         // calibrated probability, 0-1
  "bounding_boxes": [
    {"x": 210, "y": 340, "width": 180, "height": 150, "score": 0.82}
  ],
  "gradcam_path": "outputs/abc-123_gradcam.png",
  "original_image_path": "outputs/abc-123.png",
  "metadata": {"age": 54, "sex": "M", "view_position": "PA"}
}
```

The Agentic squad builds everything against a **hardcoded mock of this JSON** starting hour 2. Swap in real model output on Day 1 evening.

---

## 2. Architecture (matches the required diagram)

```
X-ray + Metadata
      │
      ▼
[1] Preprocessing ──▶ [2] CNN/ViT Classifier + Detector ──▶ [3] Grad-CAM
      (ML squad)              (ML squad)                       (ML squad)
                                   │
                                   ▼  JSON contract
[4] Metadata Agent ──▶ [5] LangGraph Multi-Agent Reasoning
                          Diagnosis → Evidence → Verifier → Report
                              │           │
                              │     [6] Medical RAG (FAISS + ATS/IDSA
                              │         guidelines, Semantic Scholar)
                              ▼
[7] Clinical Verification (confidence calibration, consistency checks)
                              │
                              ▼
[9] Human-in-the-Loop (Streamlit: Approve / Revise)
                              │
                              ▼
[10] Final Diagnostic Report (classification, box, heatmap,
     confidence, evidence-based recommendation, approval status)
```

---

## 3. Team split — every person has a named workstream

### AI/ML squad (vision pipeline)

**ML-1 & ML-2 — Dataset owners**
- Download RSNA Pneumonia Detection Challenge from Kaggle (~3.7 GB — **start the download in the first 30 minutes**).
- DICOM → PNG conversion using `pydicom`; extract metadata (Age, Sex, View Position) from DICOM headers.
- **Mandatory split (per rules): 70/15/15 Train/Val/Test, sorted by patientId, random_state=42.** Everyone's metrics use this split — no exceptions.
- Class balance analysis (the dataset is imbalanced; the model squad needs to know).

**ML-3 & ML-4 — Model owners**
- Fine-tune a pretrained classifier (DenseNet-121 or ResNet-50, both proven on chest X-rays) for 3 classes: **Normal / Lung Opacity / Other Abnormality** (the "No Lung Opacity / Not Normal" class in RSNA = "Other Abnormality").
- Bounding boxes — two options, in order of preference under time pressure:
  1. *Shortcut (acceptable)*: threshold the Grad-CAM heatmap into a bounding box.
  2. *Full (if time allows)*: YOLOv8 or Faster R-CNN trained on the RSNA boxes.
- Metrics on the test split: **Accuracy, Precision, Recall, F1, IoU, ECE**.
  - **Prioritize Recall** — the judges explicitly call out minimizing false negatives (missing pneumonia is the worst failure). Tune the decision threshold for high recall.
  - ECE (Expected Calibration Error) = "when the model says 87%, is it right 87% of the time?" Apply temperature scaling on the validation set to fix calibration — it's ~20 lines of code and directly hits a listed metric.

**ML-5 — Explainability owner**
- Grad-CAM on the classifier's last conv layer; generate overlay PNGs.
- **Brownie point:** compute IoU between the thresholded Grad-CAM region and ground-truth boxes on the test set. Report the average — this is "Explainability Validation" and few teams will do it.

### Agentic AI squad (reasoning pipeline)

**AG-1 — RAG owner**
- Download the ATS/IDSA 2019 Community-Acquired Pneumonia guidelines PDF.
- Chunk it (~500 tokens per chunk with overlap), embed with a local sentence-transformers model (e.g. `all-MiniLM-L6-v2` — small, fast, offline), index in FAISS.
- Expose one function: `retrieve_evidence(query: str) -> list[chunk]`.
- Optional bonus: a Semantic Scholar API tool for related-literature retrieval (skip if offline demo is the goal).

**AG-2 & AG-3 — LangGraph owners (the heart of the "agentic" score)**
- LLM: **Llama 3.1 8B or Qwen2.5 7B, 4-bit quantized, served via Ollama** — uses ~5–6 GB VRAM, fits alongside the vision model within the 24 GB budget, fully offline (brownie point).
- Build a LangGraph state graph with four nodes:
  - **Diagnosis Agent** — takes the JSON + metadata, drafts findings in clinical language.
  - **Evidence Agent** — queries RAG, attaches cited guideline passages.
  - **Verifier Agent** — the judges' favorite. Checks: Is confidence above threshold? Do the Grad-CAM region and bounding box agree? Does the diagnosis contradict metadata or evidence? If a check fails → route back to Diagnosis Agent with feedback (a real revision loop), or flag "low confidence — needs careful human review."
  - **Report Agent** — assembles the final structured clinical report (findings, evidence citations, confidence, recommendation).
- Keep prompts short and structured — a 7B model follows clear bullet-point instructions far better than long prose.

**AG-4 — UI owner (Streamlit)**
- Page flow: upload X-ray + enter Age/Sex/View → show side-by-side original / Grad-CAM overlay / bounding box → show the generated report + confidence + retrieved evidence → **Approve / Revise buttons** → on Approve, export final report (markdown or PDF) stamped with approval status and timestamp.
- On Revise: a text box for clinician feedback that re-enters the LangGraph loop.

**AG-5 — Integration & demo owner**
- Owns the JSON contract file and the mock generator (fake JSONs for one clear pneumonia, one normal, one borderline case).
- Wires real ML outputs into the graph on Day 1 evening.
- Prepares the demo script and slides; picks 3–4 demo cases. **The borderline case where the Verifier Agent kicks in and demands revision is the money shot** — it's what makes judges see "agentic system," not "model with a wrapper."

---

## 4. Day-by-day schedule

### Day 1 — Morning (hours 0–4)
- [ ] All: kickoff, agree the JSON contract (30 min, then it's frozen).
- [ ] ML-1/2: start Kaggle download immediately; begin DICOM conversion.
- [ ] ML-3/4: set up training environment, pull pretrained weights.
- [ ] AG-1: download guidelines PDF, build FAISS index.
- [ ] AG-2/3: install Ollama, pull the quantized LLM, "hello world" LangGraph.
- [ ] AG-4: Streamlit skeleton with placeholder images.
- [ ] AG-5: write the mock JSON generator, distribute to squad.

### Day 1 — Afternoon (hours 4–8)
- [ ] ML-1/2: split done, data loaders ready.
- [ ] ML-3/4: **v1 classifier training** — a mediocre model that produces real JSON beats no model.
- [ ] ML-5: Grad-CAM working on the pretrained/v1 model.
- [ ] AG-2/3: full 4-agent graph running end-to-end **on mock JSON**.
- [ ] AG-1: retrieval quality check — do queries like "lung opacity adult treatment" return sensible guideline passages?

### Day 1 — Evening (hours 8–12)
- [ ] **Milestone: first end-to-end run with REAL model output.** X-ray in → approved report out.
- [ ] Fix the integration breakage this always reveals. Go home only after one clean run.

### Day 2 — Morning (hours 12–18)
- [ ] ML-3/4: improve model (augmentation, threshold tuning for recall, temperature scaling for ECE, detector if time).
- [ ] ML-5: Grad-CAM/ground-truth IoU analysis (brownie point).
- [ ] AG-2/3: harden Verifier logic; make the revision loop demoable.
- [ ] AG-4: UI polish, PDF export, approval stamping.
- [ ] AG-5: draft slides + demo script.

### Day 2 — Afternoon (final hours)
- [ ] **Code freeze mid-afternoon.** No new features after this.
- [ ] Run final metrics on the test split; put the numbers table in the slides.
- [ ] Rehearse the demo **twice**, timed. Demo order: normal case → clear pneumonia → borderline case (Verifier triggers) → human approves → final report.
- [ ] Backup plan: screen-record a clean run in case the live demo fails.

---

## 5. Risk fallbacks

| Risk | Fallback |
|---|---|
| Training too slow | Lower input resolution (224×224), subsample the training set. A working end-to-end demo beats a 2%-better model. |
| Local LLM too slow | Drop to Llama 3.2 3B / Qwen2.5 3B quantized; shorten prompts; cap report length. |
| Detector too hard | Grad-CAM-thresholded bounding boxes are an accepted shortcut. |
| Integration crunch | Mock-JSON discipline means the agentic demo runs even if the final model isn't ready. |
| Kaggle download issues | One person downloads and shares via drive/LAN; don't have 5 people downloading 3.7 GB each. |

---

## 6. Scoring checklist (map to the problem statement)

**Required outputs — all covered:**
- [x] Pneumonia classification (Normal / Lung Opacity / Other Abnormality) — ML-3/4
- [x] Lesion bounding box — ML-3/4
- [x] Grad-CAM heatmap — ML-5
- [x] AI-generated clinical diagnostic report — AG-2/3
- [x] Confidence score (calibrated) — ML-3/4
- [x] Human approval report — AG-4

**Brownie points — all targeted:**
- [x] Explainability validation (Grad-CAM vs ground-truth IoU) — ML-5
- [x] Evidence-grounded diagnosis (RAG + ATS/IDSA guidelines) — AG-1
- [x] Full local deployment within 24 GB (Ollama quantized LLM + local embeddings + local vision model) — everyone

**Rules compliance:**
- [x] RSNA dataset as fixed benchmark
- [x] 70/15/15 split, sorted by patientId, random_state=42
- [x] Guidelines/Semantic Scholar used for retrieval only, never for evaluation
- [x] Report synthesized from analysis + metadata + evidence + verifier (not copied from any input report)
