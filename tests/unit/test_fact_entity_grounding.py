"""Fact subjects require every name token to be grounded in their evidence."""
import pytest

from app.services.analysis_service import is_fact_entity_grounded


@pytest.mark.parametrize(("name", "evidence", "expected"), [
    ("Kamera layihəsi", "Kamera layihəsinin büdcəsi 20 min manatdır", True),
    ("WhatsApp layihəsi", "Kamera layihəsinin büdcəsi 20 min manatdır", False),
    ("Kamera layihəsi", "Kameralar layihəsinin büdcəsi 20 min manatdır", False),
    ("ACME project", "The ACME project budget is 20 dollars", True),
    ("ACME project", "ACME and another project agreed", False),
    ("", "any evidence", False),
])
def test_fact_entity_requires_contiguous_grounding(name: str, evidence: str, expected: bool) -> None:
    assert is_fact_entity_grounded(name, evidence) is expected
