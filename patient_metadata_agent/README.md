# Patient Metadata Agent

**Node #4** in the multi-agent chest X-ray clinical decision pipeline.

## What it does

Takes raw DICOM-style patient metadata (age, sex, view position) and produces:

1. **Cleaned metadata** — parsed and validated fields.
2. **Clinical flags** — deterministic rules (e.g. `age_over_65`, `view_AP_reduced_quality`).
3. **Context note** — a single-paragraph clinical framing built from fixed sentence templates.

Downstream agents (Diagnosis Agent, Verifier) consume both the structured flags and the prose note.

## Why deterministic (no LLM)

This agent processes exactly three fields. Every output must be auditable and reproducible:

- **No hallucination risk.** The context note is assembled from a fixed sentence map — it can only contain sentences we wrote.
- **Fully testable.** Same input always produces the same output, no temperature or prompt variance.
- **Fast and free.** No API calls, no model loading, no latency.

If the metadata reasoning ever needs to be more nuanced (e.g. incorporating comorbidities), an LLM layer can be added on top without changing the deterministic base.

## I/O contract

**Input** (any field may be missing/null/malformed):

```json
{
  "case_id": "rsna_00123",
  "metadata": {
    "age": "072Y",
    "sex": "M",
    "view_position": "AP"
  }
}
```

**Output:**

```json
{
  "case_id": "rsna_00123",
  "patient_context": {
    "metadata": { "age": 72, "sex": "M", "view_position": "AP" },
    "metadata_valid": true,
    "flags": ["age_over_65", "view_AP_reduced_quality"],
    "context_note": "72-year-old male, AP projection. Older adult — consider higher-risk framing for community-acquired pneumonia. AP film carries reduced diagnostic quality versus PA, so interpret opacities with appropriate caution."
  }
}
```

## Usage

```python
from agents.metadata_agent import run

result = run({
    "case_id": "rsna_00123",
    "metadata": {"age": "072Y", "sex": "M", "view_position": "AP"}
})
```

## Running tests

```bash
python -m pytest tests/test_metadata_agent.py -v
```

## Scope limit

RSNA metadata is thin: age, sex, view only. This agent does NOT attempt severity stratification (CURB-65 requires vitals/labs), symptom inference, or any clinical reasoning beyond what the three input fields support.
