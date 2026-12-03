"""The ORM and the existing migration must agree on the entity foreign key."""
import importlib
from sqlalchemy.schema import CreateTable
from sqlalchemy.dialects import postgresql
from app.database.models.memory import FactRecord


def test_fact_entity_foreign_key_matches_migration():
    fk = next(fk for fk in FactRecord.__table__.foreign_key_constraints
              if {col.name for col in fk.columns} == {"subject_entity_id"})
    assert fk.name == "fk_facts_subject_entity"
    ddl = str(CreateTable(FactRecord.__table__).compile(dialect=postgresql.dialect()))
    assert "CONSTRAINT fk_facts_subject_entity FOREIGN KEY(subject_entity_id)" in ddl
    revision = importlib.import_module("migrations.versions.0e4a18f14f01_entity_facts")
    assert revision.down_revision == "38652143029b"
