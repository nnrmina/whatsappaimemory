import pytest
from pydantic import ValidationError

from app.schemas.analysis import AnalysisInput, LLMDateRef, normalize_iso_date


def test_normalize_iso_date_valid():
    assert normalize_iso_date("2026-11-18") == "2026-11-18"
    assert normalize_iso_date("2026-11-18T15:00:00Z") == "2026-11-18"
    assert normalize_iso_date("2026-11-18T14:30:00+04:00") == "2026-11-18"
    assert normalize_iso_date(None) is None
    assert normalize_iso_date("   ") is None


@pytest.mark.parametrize("bad", ["sabah", "next week", "2026-02-30", "18-11-2026"])
def test_normalize_iso_date_rejects_non_iso(bad):
    with pytest.raises(ValueError):
        normalize_iso_date(bad)


def test_date_ref_validator():
    d = LLMDateRef(text="sabah", iso="2026-11-18T10:00:00", evidence="sabah")
    assert d.iso == "2026-11-18"


def test_analysis_input_rejects_blank():
    with pytest.raises(ValidationError):
        AnalysisInput(text="   ")
