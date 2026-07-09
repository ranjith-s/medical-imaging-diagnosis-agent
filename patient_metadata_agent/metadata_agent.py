"""Patient Metadata Agent — deterministic, no-LLM metadata processor.

Parses, validates, and clinically frames raw DICOM-style patient metadata
(age, sex, view position) into structured flags and a templated context note.
Stateless, side-effect-free, fully auditable.
"""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field


# ── Constants ────────────────────────────────────────────────────────────────

AGE_MIN = 0
AGE_MAX = 120

VALID_SEX = {"M", "F"}
VALID_VIEW = {"AP", "PA"}

FLAG_SENTENCES: dict[str, str] = {
    "age_infant": "Infant — highest pediatric caution warranted.",
    "age_young_child": (
        "Young child — pediatric caution; viral etiologies are common "
        "in this age group."
    ),
    "age_older_child": (
        "Older child/adolescent — pediatric context, but with milder "
        "risk framing than younger children."
    ),
    "age_over_65": (
        "Older adult — consider higher-risk framing for "
        "community-acquired pneumonia."
    ),
    "view_AP_reduced_quality": (
        "AP film carries reduced diagnostic quality versus PA, "
        "so interpret opacities with appropriate caution."
    ),
    "age_missing": "Age was not available, which limits risk framing.",
    "sex_unknown": "Sex was not recorded.",
    "view_unknown": "View position was not recorded.",
}

# Age bands (in years): <1 infant, 1-4 young child, 5-17 older child/adolescent,
# 18-64 adult (standard, no flag), >=65 older adult.
AGE_BAND_INFANT_MAX = 1
AGE_BAND_YOUNG_CHILD_MAX = 5
AGE_BAND_OLDER_CHILD_MAX = 18
AGE_BAND_OLDER_ADULT_MIN = 65

# Ordered so the note reads naturally: age flags, view flag, missing-data flags.
FLAG_ORDER = [
    "age_infant",
    "age_young_child",
    "age_older_child",
    "age_over_65",
    "view_AP_reduced_quality",
    "age_missing",
    "sex_unknown",
    "view_unknown",
]

# ── Pydantic contracts ───────────────────────────────────────────────────────


class MetadataRaw(BaseModel):
    age: Optional[str | int] = None
    sex: Optional[str] = None
    view_position: Optional[str] = None


class MetadataAgentInput(BaseModel):
    case_id: str
    metadata: MetadataRaw = Field(default_factory=MetadataRaw)


class MetadataClean(BaseModel):
    age: Optional[int] = None
    sex: str  # "M" | "F" | "unknown"
    view_position: str  # "AP" | "PA" | "unknown"


class PatientContext(BaseModel):
    metadata: MetadataClean
    metadata_valid: bool
    flags: list[str]
    context_note: str


class MetadataAgentOutput(BaseModel):
    case_id: str
    patient_context: PatientContext


# ── Parsing ──────────────────────────────────────────────────────────────────

_DICOM_AGE_RE = re.compile(r"^0*(\d+)Y?$", re.IGNORECASE)


def parse_age(raw: str | int | None) -> Optional[int]:
    """Parse a DICOM age string (e.g. '072Y', '072') or int to an integer."""
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw) if raw == int(raw) else None
    raw = str(raw).strip()
    if not raw:
        return None
    m = _DICOM_AGE_RE.match(raw)
    if m:
        return int(m.group(1))
    try:
        return int(raw)
    except (ValueError, TypeError):
        return None


def parse_sex(raw: str | None) -> str:
    """Normalise sex to 'M', 'F', or 'unknown'."""
    if raw is None:
        return "unknown"
    val = str(raw).strip().upper()
    return val if val in VALID_SEX else "unknown"


def parse_view(raw: str | None) -> str:
    """Normalise view position to 'AP', 'PA', or 'unknown'."""
    if raw is None:
        return "unknown"
    val = str(raw).strip().upper()
    return val if val in VALID_VIEW else "unknown"


# ── Validation ───────────────────────────────────────────────────────────────


def validate_age(age: Optional[int]) -> tuple[Optional[int], bool]:
    """Return (validated_age, is_valid). Out-of-range ages become None."""
    if age is None:
        return None, True  # missing is not invalid, just absent
    if AGE_MIN <= age <= AGE_MAX:
        return age, True
    return None, False


# ── Flag derivation ──────────────────────────────────────────────────────────


def derive_flags(
    age: Optional[int], sex: str, view: str
) -> list[str]:
    """Derive clinical flags from validated metadata fields."""
    flags: list[str] = []
    if age is not None:
        if age < AGE_BAND_INFANT_MAX:
            flags.append("age_infant")
        elif age < AGE_BAND_YOUNG_CHILD_MAX:
            flags.append("age_young_child")
        elif age < AGE_BAND_OLDER_CHILD_MAX:
            flags.append("age_older_child")
        elif age >= AGE_BAND_OLDER_ADULT_MIN:
            flags.append("age_over_65")
        # 18-64 falls through with no flag — standard adult framing.
    else:
        flags.append("age_missing")

    if view == "AP":
        flags.append("view_AP_reduced_quality")
    if view == "unknown":
        flags.append("view_unknown")

    if sex == "unknown":
        flags.append("sex_unknown")

    # Sort by canonical order for deterministic output.
    return sorted(flags, key=lambda f: FLAG_ORDER.index(f) if f in FLAG_ORDER else len(FLAG_ORDER))


# ── Context note (string templating only) ────────────────────────────────────


def build_context_note(
    age: Optional[int], sex: str, view: str, flags: list[str]
) -> str:
    """Assemble a single-paragraph clinical context note from fixed templates."""
    age_str = f"{age}-year-old" if age is not None else "age not recorded"
    sex_str = {"M": "male", "F": "female"}.get(sex, "sex not recorded")
    view_str = f"{view} projection" if view != "unknown" else "view not recorded"

    sentences = [f"{age_str} {sex_str}, {view_str}."]

    for flag in flags:
        if flag in FLAG_SENTENCES:
            sentences.append(FLAG_SENTENCES[flag])

    return " ".join(sentences)


# ── Agent entry point ────────────────────────────────────────────────────────


def run(input_json: dict) -> dict:
    """Process raw patient metadata and return structured clinical context.

    Args:
        input_json: Dict matching the MetadataAgentInput schema.

    Returns:
        Dict matching the MetadataAgentOutput schema.
    """
    inp = MetadataAgentInput.model_validate(input_json)

    # Parse
    raw_age = parse_age(inp.metadata.age)
    sex = parse_sex(inp.metadata.sex)
    view = parse_view(inp.metadata.view_position)

    # Validate
    age, age_valid = validate_age(raw_age)
    metadata_valid = age_valid  # sex/view degrade to "unknown", never hard-fail

    # Derive
    flags = derive_flags(age, sex, view)
    note = build_context_note(age, sex, view, flags)

    output = MetadataAgentOutput(
        case_id=inp.case_id,
        patient_context=PatientContext(
            metadata=MetadataClean(age=age, sex=sex, view_position=view),
            metadata_valid=metadata_valid,
            flags=flags,
            context_note=note,
        ),
    )
    return output.model_dump()
