"""Tests for the Patient Metadata Agent."""

import pytest

from metadata_agent import (
    AGE_MAX,
    AGE_MIN,
    FLAG_SENTENCES,
    build_context_note,
    derive_flags,
    parse_age,
    parse_sex,
    parse_view,
    run,
    validate_age,
)


# ── parse_age ────────────────────────────────────────────────────────────────


class TestParseAge:
    def test_dicom_string(self):
        assert parse_age("072Y") == 72

    def test_dicom_no_suffix(self):
        assert parse_age("072") == 72

    def test_plain_int(self):
        assert parse_age(45) == 45

    def test_string_int(self):
        assert parse_age("5") == 5

    def test_none(self):
        assert parse_age(None) is None

    def test_empty_string(self):
        assert parse_age("") is None

    def test_malformed(self):
        assert parse_age("abc") is None

    def test_leading_zeros(self):
        assert parse_age("005Y") == 5

    def test_zero(self):
        assert parse_age("000Y") == 0

    def test_lowercase_y(self):
        assert parse_age("072y") == 72


# ── parse_sex ────────────────────────────────────────────────────────────────


class TestParseSex:
    def test_male(self):
        assert parse_sex("M") == "M"

    def test_female(self):
        assert parse_sex("F") == "F"

    def test_lowercase(self):
        assert parse_sex("m") == "M"

    def test_none(self):
        assert parse_sex(None) == "unknown"

    def test_malformed(self):
        assert parse_sex("X") == "unknown"

    def test_empty(self):
        assert parse_sex("") == "unknown"


# ── parse_view ───────────────────────────────────────────────────────────────


class TestParseView:
    def test_ap(self):
        assert parse_view("AP") == "AP"

    def test_pa(self):
        assert parse_view("PA") == "PA"

    def test_lowercase(self):
        assert parse_view("ap") == "AP"

    def test_none(self):
        assert parse_view(None) == "unknown"

    def test_malformed(self):
        assert parse_view("lateral") == "unknown"


# ── validate_age ─────────────────────────────────────────────────────────────


class TestValidateAge:
    def test_valid(self):
        assert validate_age(72) == (72, True)

    def test_zero(self):
        assert validate_age(0) == (0, True)

    def test_max(self):
        assert validate_age(AGE_MAX) == (AGE_MAX, True)

    def test_over_max(self):
        assert validate_age(200) == (None, False)

    def test_negative(self):
        assert validate_age(-1) == (None, False)

    def test_none(self):
        assert validate_age(None) == (None, True)


# ── derive_flags ─────────────────────────────────────────────────────────────


class TestDeriveFlags:
    def test_age_over_65(self):
        flags = derive_flags(72, "M", "PA")
        assert "age_over_65" in flags

    def test_age_exactly_65(self):
        flags = derive_flags(65, "M", "PA")
        assert "age_over_65" in flags

    def test_age_infant(self):
        flags = derive_flags(0, "F", "PA")
        assert "age_infant" in flags

    def test_age_young_child(self):
        flags = derive_flags(3, "F", "PA")
        assert "age_young_child" in flags

    def test_age_young_child_exactly_1(self):
        flags = derive_flags(1, "F", "PA")
        assert "age_young_child" in flags

    def test_age_older_child(self):
        flags = derive_flags(10, "F", "PA")
        assert "age_older_child" in flags

    def test_age_older_child_exactly_5(self):
        flags = derive_flags(5, "F", "PA")
        assert "age_older_child" in flags

    def test_age_adult_no_flag(self):
        flags = derive_flags(30, "M", "PA")
        assert not any(f.startswith("age_") for f in flags if f != "age_missing")

    def test_age_exactly_18_is_adult(self):
        flags = derive_flags(18, "M", "PA")
        assert "age_older_child" not in flags
        assert "age_over_65" not in flags

    def test_ap_flag(self):
        flags = derive_flags(40, "M", "AP")
        assert "view_AP_reduced_quality" in flags

    def test_age_missing(self):
        flags = derive_flags(None, "M", "PA")
        assert "age_missing" in flags

    def test_sex_unknown(self):
        flags = derive_flags(40, "unknown", "PA")
        assert "sex_unknown" in flags

    def test_view_unknown(self):
        flags = derive_flags(40, "M", "unknown")
        assert "view_unknown" in flags

    def test_no_flags(self):
        flags = derive_flags(40, "M", "PA")
        assert flags == []


# ── build_context_note ───────────────────────────────────────────────────────


class TestBuildContextNote:
    def test_full_fields(self):
        note = build_context_note(72, "M", "AP", ["age_over_65", "view_AP_reduced_quality"])
        assert note.startswith("72-year-old male, AP projection.")
        assert FLAG_SENTENCES["age_over_65"] in note
        assert FLAG_SENTENCES["view_AP_reduced_quality"] in note

    def test_missing_age(self):
        note = build_context_note(None, "F", "PA", ["age_missing"])
        assert "age not recorded" in note
        assert FLAG_SENTENCES["age_missing"] in note

    def test_unknown_sex(self):
        note = build_context_note(40, "unknown", "PA", ["sex_unknown"])
        assert "sex not recorded" in note

    def test_unknown_view(self):
        note = build_context_note(40, "M", "unknown", ["view_unknown"])
        assert "view not recorded" in note

    def test_single_paragraph(self):
        note = build_context_note(72, "M", "AP", ["age_over_65", "view_AP_reduced_quality"])
        assert "\n" not in note

    def test_only_template_sentences(self):
        """The note must contain ONLY the opening sentence + flag sentences."""
        flags = ["age_over_65", "view_AP_reduced_quality"]
        note = build_context_note(72, "M", "AP", flags)
        expected_parts = [
            "72-year-old male, AP projection.",
            FLAG_SENTENCES["age_over_65"],
            FLAG_SENTENCES["view_AP_reduced_quality"],
        ]
        assert note == " ".join(expected_parts)


# ── run (end-to-end) ────────────────────────────────────────────────────────


class TestRunEndToEnd:
    def test_normal_case(self):
        result = run({
            "case_id": "rsna_00123",
            "metadata": {"age": "072Y", "sex": "M", "view_position": "AP"},
        })
        ctx = result["patient_context"]
        assert result["case_id"] == "rsna_00123"
        assert ctx["metadata"]["age"] == 72
        assert ctx["metadata"]["sex"] == "M"
        assert ctx["metadata"]["view_position"] == "AP"
        assert ctx["metadata_valid"] is True
        assert "age_over_65" in ctx["flags"]
        assert "view_AP_reduced_quality" in ctx["flags"]
        assert "72-year-old male, AP projection." in ctx["context_note"]

    def test_missing_all_metadata(self):
        result = run({"case_id": "empty", "metadata": {}})
        ctx = result["patient_context"]
        assert ctx["metadata"]["age"] is None
        assert ctx["metadata"]["sex"] == "unknown"
        assert ctx["metadata"]["view_position"] == "unknown"
        assert ctx["metadata_valid"] is True  # missing != invalid
        assert "age_missing" in ctx["flags"]
        assert "sex_unknown" in ctx["flags"]
        assert "view_unknown" in ctx["flags"]

    def test_out_of_range_age(self):
        result = run({
            "case_id": "bad_age",
            "metadata": {"age": 200, "sex": "F", "view_position": "PA"},
        })
        ctx = result["patient_context"]
        assert ctx["metadata"]["age"] is None
        assert ctx["metadata_valid"] is False
        assert "age_missing" in ctx["flags"]

    def test_malformed_sex_never_guessed(self):
        result = run({
            "case_id": "bad_sex",
            "metadata": {"age": 30, "sex": "Other", "view_position": "PA"},
        })
        ctx = result["patient_context"]
        assert ctx["metadata"]["sex"] == "unknown"
        assert "sex_unknown" in ctx["flags"]

    def test_no_metadata_key(self):
        result = run({"case_id": "minimal"})
        ctx = result["patient_context"]
        assert ctx["metadata"]["age"] is None
        assert ctx["metadata"]["sex"] == "unknown"
        assert ctx["metadata"]["view_position"] == "unknown"

    def test_pediatric(self):
        result = run({
            "case_id": "peds",
            "metadata": {"age": 3, "sex": "F", "view_position": "AP"},
        })
        ctx = result["patient_context"]
        assert "age_young_child" in ctx["flags"]
        assert "view_AP_reduced_quality" in ctx["flags"]
        assert FLAG_SENTENCES["age_young_child"] in ctx["context_note"]

    def test_infant(self):
        result = run({
            "case_id": "infant",
            "metadata": {"age": 0, "sex": "M", "view_position": "PA"},
        })
        ctx = result["patient_context"]
        assert "age_infant" in ctx["flags"]
        assert FLAG_SENTENCES["age_infant"] in ctx["context_note"]

    def test_older_child(self):
        result = run({
            "case_id": "adolescent",
            "metadata": {"age": 12, "sex": "F", "view_position": "PA"},
        })
        ctx = result["patient_context"]
        assert "age_older_child" in ctx["flags"]
        assert FLAG_SENTENCES["age_older_child"] in ctx["context_note"]
