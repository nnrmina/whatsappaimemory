"""Regression tests for temporal fact identity.

These tests document the required behavior for Memory Extraction v2.
They do not connect to PostgreSQL or Qdrant.
"""

from app.database.repositories.memory_repository import parse_fact_structure


def test_different_projects_must_have_distinct_fact_identity():
    camera = parse_fact_structure(
        "Kamera layihəsinin büdcəsi 20 min manatdır.",
        entities=[],
    )

    whatsapp = parse_fact_structure(
        "WhatsApp layihəsinin büdcəsi 35 min manatdır.",
        entities=[],
    )

    camera_identity = (camera[0], camera[1])
    whatsapp_identity = (whatsapp[0], whatsapp[1])

    assert camera_identity != whatsapp_identity, (
        "CRITICAL: Different projects share the same fact identity. "
        "This can cause incorrect temporal supersession."
    )


def test_same_project_budget_update_preserves_identity():
    original = parse_fact_structure(
        "Kamera layihəsinin büdcəsi 20 min manatdır.",
        entities=[],
    )

    updated = parse_fact_structure(
        "Kamera layihəsinin büdcəsi 25 min manata dəyişdirildi.",
        entities=[],
    )

    assert (original[0], original[1]) == (updated[0], updated[1])


def test_uncertain_budget_not_classified_as_certain():
    fact = parse_fact_structure(
        "Layihənin büdcəsi 20 min manat ola bilər.",
        entities=[],
    )

    assert fact[4] == "unconfirmed"


def test_deyesen_budget_not_classified_as_certain():
    fact = parse_fact_structure(
        "Deyəsən, layihənin büdcəsi 20 min manatdır.",
        entities=[],
    )

    assert fact[4] == "unconfirmed"
