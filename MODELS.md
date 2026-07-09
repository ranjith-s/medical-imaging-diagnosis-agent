# Vision Models & Integration Guide (Node 2)

How the trained vision models plug into the agentic pipeline, and how to **update
or swap them** without touching the agentic layer. This is the contract between
the AI/ML squad (who own the models) and the Agentic squad (who own everything
downstream).

> **TL;DR for a model update:** drop the new weights into `models/`, keep the
> output shape in [§3](#3-the-output-contract-the-only-thing-downstream-cares-about)
> identical, run the checks in [§7](#7-update-checklist), done. If you changed the
> classifier *architecture* or *class order*, you must also edit `vision.py`
> ([§5](#5-when-you-must-touch-visionpy)).

---

## 1. The seam: where models meet the agents

```
 chest X-ray (.dcm/.png)
        │
        ▼
 ┌─────────────────────────────────────────────┐
 │ vision.py — Node 2 (AI/ML squad owns this)   │
 │   classifier.pt  → class + confidence + CAM  │
 │   detector.pt    → bounding boxes            │
 │   DICOM header   → age / sex / view          │
 └───────────────────────┬─────────────────────┘
                         │  vision dict + metadata dict + Grad-CAM image
                         ▼
 ┌─────────────────────────────────────────────┐
 │ pipeline.run_ui_case(vision, metadata)       │
 │   Nodes 3–7: explainability → metadata →     │
 │   diagnosis → evidence(RAG) → verify → report│
 └───────────────────────┬─────────────────────┘
                         ▼
                app.py (Streamlit UI + human sign-off)
```

`vision.py` is the **only** file that loads the model weights. Everything
downstream consumes the dict it returns and never imports torch/ultralytics. That
is what lets the two squads move independently: as long as the dict shape holds,
the agentic layer doesn't care what model produced it.

---

## 2. Files in `models/`

| File | Size | Produced by | Consumed by |
|---|---|---|---|
| `models/classifier.pt` | ~28 MB | DenseNet121, 3-class RSNA head | class + confidence, and the Grad-CAM source |
| `models/detector.pt` | ~18 MB | YOLO11 opacity detector | lesion bounding boxes + scores |
| `models/README.md` | — | AI/ML squad | provenance + training-repo paths |

Both checkpoints are **self-contained**: `classifier.pt` holds the full network
(backbone + head) as a `{"model": state_dict, "epoch": N}` dict; `vision.py` reads
it with `ck.get("model", ck)`, so a bare `state_dict` also loads. `detector.pt` is
a standard Ultralytics YOLO checkpoint.

> These are binary weight files (~46 MB total). They are committed to the repo for
> the hackathon. For anything longer-lived, prefer Git LFS or an external artifact
> store and keep only a pointer here.

---

## 3. The output contract (the only thing downstream cares about)

`vision.analyze(path)` and `vision.analyze_ui(path)` both return
`(vision_dict, metadata_dict, gradcam_image)`. **`vision_dict` must always have
this shape** — the agentic layer, verifier, and UI are all built against it:

```python
vision_dict = {
    "patient_id": "opacity_1",              # str
    "classification": "Lung Opacity",       # exactly one of the three CLASSES below
    "confidence": 0.59,                      # float, softmax prob of the chosen class (0–1)
    "bounding_boxes": [                      # list; MAY be empty (no lesion found)
        {"x": 272, "y": 232, "width": 138, "height": 138, "score": 0.31},
    ],
    "image_width": 1024, "image_height": 1024,   # ints, source-image pixels
    # Grad-CAM artifacts (real, computed by vision.py):
    "gradcam_path": "outputs/gradcam/opacity_1_gradcam.png",
    "gradcam_box": {"x": 619, "y": 352, "width": 404, "height": 671},  # or None
    "gradcam_detector_iou": 0.17,           # float, or None if either box is missing
}

metadata_dict = {"age": 32, "sex": "F", "view_position": "AP"}   # from DICOM header
```

**Class vocabulary (order matters — it is the trained index order):**

```python
CLASSES = ("Normal", "Lung Opacity", "Other Abnormality")   # vision.py:26
```

`"Other Abnormality"` is RSNA's "No Lung Opacity / Not Normal" class. Keep these
three strings byte-for-byte identical to `pipeline.CLASS_KEYS` and the verifier's
label checks — the agents match on the exact string.

**Contract rules that keep downstream happy:**
- `classification` ∈ `CLASSES`, always one of the three.
- `bounding_boxes` may be empty; downstream handles "no box" (skips the IoU check).
- Box coordinates are **pixels in the source image's own resolution** (not 224×224).
- `confidence` is the calibrated-free softmax prob; the verifier applies temperature
  scaling itself ([§6](#6-optional-confidence-calibration-json)).

---

## 4. Runtime knobs (env vars & constants)

| Where | Name | Default | Effect |
|---|---|---|---|
| `vision.py:28` | `CONF_THRESHOLD` | `0.10` | Detector score cutoff. The detector is under-confident; `0.25` misses ~78% of lesions, so `0.10` is the operating point. Lower → higher recall, more boxes. |
| `vision.py:29` | `DET_IMGSZ` | `640` | Detector inference size. Set `768` **only** if `detector.pt` is the lite2 variant. |
| `vision.py:27` | `DEVICE` | auto | `cuda` if available else `cpu`. |
| `agents/llm.py` | `OLLAMA_MODEL` | *(auto)* | Preferred Ollama chat model. If unset or not pulled, the first available model in `PREFERRED_MODELS` is used; if none, the deterministic MockLLM. |
| `agents/llm.py` | `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint. |
| `agents/llm.py` | `AGENTS_FORCE_MOCK` | — | `1` forces the MockLLM even if Ollama is up (deterministic demo). |
| `agents/rag.py` | `RAG_EMBED_MODEL` | `pritamdeka/S-PubMedBert-MS-MARCO` | Encoder used to build/query the FAISS index. |
| `agents/rag.py` | `RAG_QUERY_DEVICE` | `cpu` | Keeps query embedding off the 24 GB budget at runtime. |

---

## 5. When you must touch `vision.py`

The dict shape is stable, but these model changes require a matching code edit:

| You changed… | Edit in `vision.py` |
|---|---|
| Classifier **architecture** (not DenseNet121, or a different head) | `_Backbone` / `_Head` / `_Classifier` so `load_state_dict` keys match |
| Number or **order** of classes | `CLASSES` tuple (line 26) — and keep it synced with `pipeline.CLASS_KEYS` |
| Classifier **input size / normalization** | `_preprocess_224` (currently 224×224, ImageNet mean/std) |
| Grad-CAM target layer | `_gradcam` (currently the classifier's last `nn.Conv2d`) |
| Detector to a 768px variant | set `DET_IMGSZ = 768` |
| Checkpoint wrapping (e.g. no `"model"` key) | `_models()` loader line (`ck.get("model", ck)`) |

After any of these, run the [§7 checklist](#7-update-checklist). If the state-dict
keys don't line up you'll get a `load_state_dict` error immediately — that's the
signal the architecture in code drifted from the checkpoint.

---

## 6. Optional: confidence calibration JSON

The Clinical Verifier applies temperature scaling before its confidence gate:
`calibrated = sigmoid(logit(prob) / T)`, where `T` is read from
`knowledge/calibration.json`. **The file is currently absent, so `T = 1.0`
(identity)** — which is fine because the classifier already reports ECE ≈ 0.015
(well-calibrated). If a future model needs it, drop:

```json
{"temperature": 1.37}
```

into `knowledge/calibration.json`. No code change needed.

---

## 7. Update checklist

Run these after dropping in new weights. All should pass before a demo.

```bash
# 1. Vision layer alone — loads weights, produces the contract dict:
python3 vision.py demo_cases/opacity_1.dcm
#    → expect a JSON dict with classification ∈ CLASSES, and a gradcam path.

# 2. Full pipeline over a real DICOM (vision → agents → report):
python3 -c "import vision, pipeline; \
  v,m,_ = vision.analyze_ui('demo_cases/opacity_1.dcm'); \
  r = pipeline.run_ui_case(v, m); \
  print(r['classification'], r['confidence'], r['verifier_status'])"

# 3. Agentic layer alone on mocks (no models needed — sanity that agents still run):
python3 -m pipeline --case normal
python3 -m pipeline --case borderline     # exercises the verifier revision loop

# 4. UI boots:
streamlit run app.py                       # then open http://localhost:8501
```

**Green means:** weights load, `classification` is one of the three classes,
`confidence` is 0–1, a Grad-CAM PNG lands in `outputs/gradcam/`, and the verifier
returns `PASSED`/`FLAGGED` (not an exception).

---

## 8. Current model performance (be honest with users & judges)

Held-out RSNA test split (from `models/README.md`):

| Model | Metric | Value |
|---|---|---|
| Classifier (3-class) | accuracy / macro-F1 / ECE | **0.685 / 0.679 / 0.015** (well-calibrated) |
| Detector (opacity) | AP@0.5 @ conf 0.10 | 0.286 |
| Detector | recall @ conf 0.10 / 0.25 | 0.45 / 0.18 |
| Detector | mean IoU (when it fires) | ~0.72 |

**Design decision — confidence vs. localization (important):**
The two model outputs play distinct roles and must not be conflated:
- **Confidence comes from the classifier only** (softmax probability). It is the
  single quantitative gate in the Verifier (`Calibrated confidence >= 0.70`).
- **Boxes are localization only** — they mark *where* the region driving the
  classification sits, and already overlap ground truth well. The detector's own
  box *scores* are miscalibrated-low (~0.05 on a true opacity), so localization is
  **not** gated on them: for a predicted "Lung Opacity", `_detect(..., rescue_top=
  True)` surfaces the best-localized box even below `CONF_THRESHOLD`, so the region
  is always shown. It never injects boxes on non-opacity cases.
- The **Grad-CAM ∩ detector-box IoU is INFORMATIONAL** in the Verifier
  (`verifier.py`, marked `informational: True`) — reported as an explainability
  signal but it **never flags the case**. A broad Grad-CAM (low IoU) does not mean
  a wrong diagnosis when the box localizes correctly.

This means a case is FLAGGED only when the *classifier* is genuinely uncertain
(confidence < 0.70) or evidence/metadata/consistency checks fail — never because of
a bounding box. When a detector with calibrated scores ships, nothing here needs to
change: it will simply clear `CONF_THRESHOLD` on its own.

**Known behaviours to expect in the demo (not bugs):**
- The detector is **under-confident** and often returns **no box** even on true
  opacities (`bounding_boxes: []`); that's why `CONF_THRESHOLD` is `0.10` and why
  the localization policy above surfaces a best box for predicted opacities.
- Low-confidence *classifications* (e.g. a true opacity predicted at 0.59) are
  **FLAGGED for human review** — the system behaving correctly, not a failure. This
  is exactly what the Human-in-the-Loop (Node 9) is for.
- This is a **recall-limited screening aid, not a standalone diagnostic.**

**Stronger detector option:** a 768px lite2 variant exists in the training repo
(`rsna_detection_lite2/.../best.pt`) — marginally better recall, ~2.5× slower. To
use it: copy it over `models/detector.pt` and set `DET_IMGSZ = 768` in `vision.py`.

---

## 9. Where the weights come from (provenance)

Training project:
`Medical_Image_Diagnosis/Medical Imaging Folder for Vision/medical-imaging-agent/`

| Deploy file | Source in training repo |
|---|---|
| `models/classifier.pt` | `outputs/rsna_classification_25/checkpoints/best.pt` |
| `models/detector.pt` | `runs/detect/outputs/rsna_detection_25/rsna_finetune/weights/best.pt` |

See `models/README.md` for the copy commands and training details.
