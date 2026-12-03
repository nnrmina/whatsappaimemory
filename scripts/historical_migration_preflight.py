"""Read-only backup and integrity checks for the Historical Import v1 migration."""
import argparse
import asyncio
import hashlib
import json
import os
import stat
from pathlib import Path

from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import get_settings

_BASE = "c02fa123d9ab"
_TARGET = "90ea1ab42861"
_JOURNAL = {"historical_import_batches", "historical_import_items"}
_NEW_INDEXES = {"ix_source_external_id", "ix_memory_audit_provider_id"}


def _guard(settings, isolated: bool) -> None:
    expected = ("whatsapp_memory_test", "wam_test") if isolated else ("whatsapp_memory", "wam")
    ports = {55432, 55433} if isolated else {5432}
    if ((settings.postgres_db, settings.postgres_user) != expected
            or settings.postgres_host not in {"localhost", "127.0.0.1"}
            or settings.postgres_port not in ports):
        raise ValueError("database_configuration_mismatch")


async def _capture(connection, settings, directory: Path) -> dict:
    if stat.S_IMODE(directory.stat().st_mode) != 0o700:
        raise ValueError("backup_directory_must_be_private")
    archive = directory / "snapshot.dump"
    partial = directory / "snapshot.dump.partial"
    if archive.exists() or partial.exists():
        raise ValueError("archive_already_exists")
    snapshot = (await connection.execute(text("SELECT pg_export_snapshot()"))).scalar_one()
    env = {
        **os.environ, "PGPASSWORD": settings.postgres_password,
        "PGOPTIONS": "-c default_transaction_read_only=on -c timezone=UTC",
    }
    args = [
        "pg_dump", "--no-password", "--host", settings.postgres_host, "--port", str(settings.postgres_port),
        "--username", settings.postgres_user, "--dbname", settings.postgres_db, "--format=custom",
        "--lock-wait-timeout=5s", "--snapshot", snapshot, "--file", str(partial),
    ]
    fd = os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    command = await asyncio.create_subprocess_exec(*args, env=env, stdout=asyncio.subprocess.DEVNULL,
                                                  stderr=asyncio.subprocess.DEVNULL)
    if await command.wait():
        raise RuntimeError("dump_failed")
    command = await asyncio.create_subprocess_exec(
        "pg_restore", "--list", str(partial), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    if await command.wait():
        raise RuntimeError("archive_catalog_unreadable")
    with partial.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        os.fsync(stream.fileno())
    partial.rename(archive)
    (directory / "snapshot.sha256").write_text(f"{checksum}  snapshot.dump\n", encoding="ascii")
    return {"archive_bytes": archive.stat().st_size, "archive_sha256": checksum}


async def _inventory(connection, database_engine) -> dict:
    tables = (await connection.execute(text("""
        SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY tablename
    """))).scalars().all()
    counts, signatures = {}, {}
    for table in tables:
        if table == "alembic_version":
            continue
        quoted = database_engine.dialect.identifier_preparer.quote(table)
        # Hash complete rows in the database. No application contents cross this connection.
        sql = text(f"""SELECT encode(sha256(convert_to(to_jsonb(t)::text,'UTF8')),'hex') AS digest
                       FROM public.{quoted} t ORDER BY digest""")
        aggregate = hashlib.sha256()
        count = 0
        async with connection.stream_scalars(sql) as rows:
            async for row_digest in rows:
                aggregate.update(bytes.fromhex(row_digest))
                count += 1
        counts[table] = count
        signatures[table] = aggregate.hexdigest()
    return {
        "row_counts": counts,
        "data_fingerprints": signatures,
        "columns": [dict(row) for row in (await connection.execute(text("""
            SELECT table_name, column_name, data_type, is_nullable, character_maximum_length, column_default
            FROM information_schema.columns WHERE table_schema='public' ORDER BY table_name, ordinal_position
        """))).mappings()],
        "indexes": [dict(row) for row in (await connection.execute(text("""
            SELECT t.relname AS table_name, i.relname AS index_name, ix.indisvalid AS valid,
                   pg_get_indexdef(i.oid) AS definition
              FROM pg_index ix JOIN pg_class i ON i.oid=ix.indexrelid
              JOIN pg_class t ON t.oid=ix.indrelid JOIN pg_namespace ns ON ns.oid=t.relnamespace
             WHERE ns.nspname='public' ORDER BY table_name,index_name
        """))).mappings()],
        "constraints": [dict(row) for row in (await connection.execute(text("""
            SELECT t.relname AS table_name, c.conname AS constraint_name, c.convalidated AS valid,
                   pg_get_constraintdef(c.oid) AS definition
              FROM pg_constraint c JOIN pg_class t ON t.oid=c.conrelid
              JOIN pg_namespace ns ON ns.oid=t.relnamespace WHERE ns.nspname='public'
             ORDER BY table_name,constraint_name
        """))).mappings()],
    }


async def inspect(args) -> dict:
    s = get_settings()
    isolated = args.command == "inspect-isolated"
    _guard(s, isolated)
    revision = args.revision if hasattr(args, "revision") else _BASE
    engine = create_async_engine(s.database_url, isolation_level="REPEATABLE READ", hide_parameters=True,
        connect_args={"server_settings": {"default_transaction_read_only": "on", "timezone": "UTC"}})
    try:
        async with engine.connect() as conn:
            identity = (await conn.execute(text(
                "SELECT current_database(),current_user,current_setting('transaction_read_only')"
            ))).one()
            if tuple(identity) != (s.postgres_db, s.postgres_user, "on"):
                raise RuntimeError("database_identity_or_read_only_mismatch")
            revisions = (await conn.execute(text("SELECT version_num FROM public.alembic_version"))).scalars().all()
            if revisions != [revision]:
                raise RuntimeError("unexpected_alembic_revision")
            if getattr(args, "quiesced", False):
                other_sessions = await conn.scalar(text("""
                    SELECT count(*) FROM pg_stat_activity WHERE datname=current_database()
                     AND backend_type='client backend' AND pid<>pg_backend_pid()
                """))
                if other_sessions:
                    raise RuntimeError("database_has_other_client_sessions")
            inventory = await _inventory(conn, engine)
            journal_tables = set(inventory["row_counts"]) & _JOURNAL
            indexes = {index["index_name"] for index in inventory["indexes"]}
            if revision == _TARGET:
                if journal_tables != _JOURNAL or not _NEW_INDEXES <= indexes:
                    raise RuntimeError("target_schema_incomplete")
            elif journal_tables or _NEW_INDEXES & indexes:
                raise RuntimeError("baseline_has_target_objects")
            inventory["revision"] = revision
            if args.command == "capture":
                details = await _capture(conn, s, args.directory)
                (args.directory / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
                return {"database_identity_verified": True, "revision": revision,
                        "row_counts": inventory["row_counts"], **details}
            return inventory
    finally:
        await engine.dispose()


def verify_upgrade(before: dict, after: dict) -> dict:
    """Require identical legacy state and exactly the expected additive changes."""
    if before["revision"] != _BASE or after["revision"] != _TARGET:
        raise ValueError("unexpected_inventory_revisions")
    for field in ("row_counts", "data_fingerprints"):
        legacy = {table: value for table, value in after[field].items() if table not in _JOURNAL}
        if legacy != before[field]:
            raise ValueError("legacy_data_changed")
    if not all(after["row_counts"].get(table) == 0 for table in _JOURNAL):
        raise ValueError("journal_missing_or_not_empty")
    for field in ("columns", "constraints"):
        if [entry for entry in after[field] if entry["table_name"] not in _JOURNAL] != before[field]:
            raise ValueError("legacy_schema_changed")
    expected_indexes = {
        "ix_source_external_id": ("source_messages", "(external_message_id)"),
        "ix_memory_audit_provider_id": ("memory_audit_logs", "(details ->> 'external_message_id'::text)"),
        "historical_import_batches_pkey": ("historical_import_batches", "(tenant_id, user_id, batch_id)"),
        "historical_import_items_pkey": ("historical_import_items", "(tenant_id, user_id, batch_id, message_id)"),
    }
    legacy_indexes = [entry for entry in after["indexes"] if entry["index_name"] not in expected_indexes]
    if legacy_indexes != before["indexes"]:
        raise ValueError("legacy_indexes_changed")
    actual_indexes = {entry["index_name"]: entry for entry in after["indexes"] if entry["index_name"] in expected_indexes}
    if set(actual_indexes) != set(expected_indexes) or not all(
        entry["valid"] and entry["table_name"] == table and expression in entry["definition"]
        for name, (table, expression) in expected_indexes.items() for entry in (actual_indexes[name],)
    ):
        raise ValueError("new_indexes_invalid")
    columns_by_table = {
        "historical_import_batches": {"approval_digest", "selected_count", "created_at"},
        "historical_import_items": {"message_id", "result", "attempts", "updated_at"},
    }
    for table, additional in columns_by_table.items():
        columns = {row["column_name"]: row for row in after["columns"] if row["table_name"] == table}
        if (set(columns) != {"tenant_id", "user_id", "batch_id", *additional}
                or columns["batch_id"]["data_type"] != "uuid"
                or any(col["is_nullable"] != "NO" for col in columns.values())):
            raise ValueError("journal_columns_invalid")
    constraints = [entry for entry in after["constraints"] if entry["table_name"] in _JOURNAL]
    expected_constraints = {
        ("historical_import_batches", "PRIMARY KEY (tenant_id, user_id, batch_id)"),
        ("historical_import_items", "PRIMARY KEY (tenant_id, user_id, batch_id, message_id)"),
        ("historical_import_items", "FOREIGN KEY (tenant_id, user_id, batch_id) REFERENCES "
         "historical_import_batches(tenant_id, user_id, batch_id) ON DELETE CASCADE"),
    }
    actual_constraints = {(entry["table_name"], entry["definition"]) for entry in constraints if entry["valid"]}
    if len(constraints) != len(expected_constraints) or actual_constraints != expected_constraints:
        raise ValueError("journal_constraints_invalid")
    return {"unchanged_legacy_data_tables": len(before["row_counts"]), "new_empty_tables": len(_JOURNAL),
            "new_valid_indexes": len(actual_indexes), "new_valid_constraints": len(constraints)}


async def drain_check(*, allow_queued_summaries: bool = False) -> dict:
    """Read the durable queue and the configured broker without sending Celery control tasks."""
    s = get_settings()
    _guard(s, isolated=False)
    engine = create_async_engine(
        s.database_url, hide_parameters=True, connect_args={"server_settings": {"default_transaction_read_only": "on"}},
    )
    try:
        async with engine.connect() as conn:
            identity = (await conn.execute(text(
                "SELECT current_database(),current_user,current_setting('transaction_read_only')"
            ))).one()
            if tuple(identity) != (s.postgres_db, s.postgres_user, "on"):
                raise RuntimeError("database_identity_or_read_only_mismatch")
            counts = dict((await conn.execute(text("""
                SELECT
                (SELECT count(*) FROM webhook_events WHERE dispatch_payload IS NOT NULL OR status IN
                    ('queued','processing','failed')) AS pending_webhooks,
                (SELECT count(*) FROM vector_outbox WHERE status <> 'synced') AS pending_vectors,
                (SELECT count(*) FROM pg_stat_activity WHERE datname=current_database()
                   AND backend_type='client backend' AND pid<>pg_backend_pid()) AS other_db_sessions
            """))).mappings().one())
    finally:
        await engine.dispose()
    broker = Redis.from_url(s.redis_url, socket_timeout=3, socket_connect_timeout=3)
    try:
        await broker.ping()
        queues = {b"celery"}
        queues.update(b"celery\x06\x16" + str(priority).encode() for priority in (0, 3, 6, 9))
        counts["broker_ready"] = sum([await broker.llen(queue) for queue in queues])
        counts["broker_unacked"] = await broker.hlen("unacked")
        counts["broker_unacked_index"] = await broker.zcard("unacked_index")
        held_summaries = 0
        if allow_queued_summaries and 0 < counts["broker_ready"] <= 100:
            envelopes = [entry for queue in queues for entry in await broker.lrange(queue, 0, 99)]
            if len(envelopes) == counts["broker_ready"] and all(
                json.loads(entry).get("headers", {}).get("task") == "dashboard.generate_summary"
                for entry in envelopes
            ):
                held_summaries = len(envelopes)
    finally:
        await broker.aclose()
    counts["drained"] = sum(counts.values()) == held_summaries
    counts["held_summary_jobs"] = held_summaries
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("directory", type=Path)
    capture.add_argument("--quiesced", action="store_true")
    verify = commands.add_parser("verify-upgrade")
    verify.add_argument("before", type=Path)
    verify.add_argument("after", type=Path)
    drain = commands.add_parser("drain-check")
    drain.add_argument("--allow-queued-summaries", action="store_true")
    for command in ("inspect-production", "inspect-isolated"):
        commands.add_parser(command).add_argument("--revision", choices=[_BASE, _TARGET], required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.command == "verify-upgrade":
            result = verify_upgrade(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
        elif args.command == "drain-check":
            result = asyncio.run(drain_check(allow_queued_summaries=args.allow_queued_summaries))
        else:
            result = asyncio.run(inspect(args))
        print(json.dumps(result, indent=2))
        return int(result.get("drained", True) is False)
    except (ValueError, RuntimeError) as exc:
        # Keep settings, query arguments and connection details out of terminal output.
        code = str(exc)
        print(code if code.isascii() and code.replace("_", "").isalnum() else type(exc).__name__)
        return 1
    except Exception as exc:
        print(type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
