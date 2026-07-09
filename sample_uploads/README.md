# Sample uploads — unseen, unlabeled chest X-rays

Five DICOMs from the RSNA **`stage_2_test_images`** set (the competition's hidden
test split). They are here to demo the pipeline on **truly unseen images via the
sidebar → "Upload" path** — the model has not been trained or evaluated on them.

> ⚠️ **No ground truth.** RSNA never released labels for `stage_2_test_images`, so
> these images have no true class or lesion boxes. The "pred" notes below are the
> **model's own predictions**, provided only so you can pick a case to show — they
> are *not* a correctness reference. For labeled/verifiable cases, use `demo_cases/`
> instead (those carry RSNA ground-truth labels).

| File | Model prediction (not ground truth) | Metadata | Why it's here |
|---|---|---|---|
| `unseen_01.dcm` | Lung Opacity (0.87), 3 detector boxes | 62y F, AP | Strong opacity + lesion boxes fire naturally |
| `unseen_02.dcm` | Lung Opacity (0.81), 2 detector boxes | 58y M, PA | Opacity on a PA view |
| `unseen_03.dcm` | Normal (0.94) | 27y M, PA | Clean normal — Verifier PASSES |
| `unseen_04.dcm` | Normal (0.60) | 66y M, PA | Elderly → metadata risk modifier; borderline confidence |
| `unseen_05.dcm` | Other Abnormality (0.81) | 36y F, PA | Non-opacity abnormality |

**Provenance:** `.../rsna-pneumonia-detection-challenge/stage_2_test_images/`.
Original patient IDs are recorded in `_manifest.json`.

**How to use:** run the app (`streamlit run app.py`) → sidebar → **Upload** →
choose one of these files → the DICOM header prefills age/sex/view → **Run Full
Analysis**.
