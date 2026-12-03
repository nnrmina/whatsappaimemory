"""Preview, apply, resume or verify a reviewed Evolution history batch."""
import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from uuid import UUID

import httpx
from pydantic import ValidationError

from app.core.config import get_settings
from app.database.postgres import get_engine, get_sessionmaker
from app.schemas.historical_import import HistoryItem, HistorySelection
from app.services.evolution_history_source import EvolutionHistorySource
from app.services.historical_import import HistoricalImporter


def _progress(index: int, total: int, item: HistoryItem) -> None:
    print(json.dumps({"checked": index, "selected": total, "status": item.status,
                      "reason": item.reason}), file=sys.stderr, flush=True)


async def _main(args: argparse.Namespace) -> int:
    settings = get_settings()
    sessions = get_sessionmaker()
    try:
        async with httpx.AsyncClient(follow_redirects=False) as client:
            async def fetch(message_id: str) -> list[dict] | None:
                return await EvolutionHistorySource(settings, client).variants(message_id)

            importer = HistoricalImporter(settings, sessions, fetch)
            if args.command == "status":
                report = await importer.status(args.batch_id)
            else:
                selection = HistorySelection.model_validate_json(args.selection.read_bytes())
                if args.command == "apply":
                    report = await importer.apply(selection, args.approve, _progress)
                else:
                    report = await importer.preview(selection)
            print(report.model_dump_json(indent=2))
            return int(bool(report.counts["failed"] or report.counts["vector_pending"])) * 2
    finally:
        await get_engine().dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("dry-run", help="Inspect selected source IDs in a read-only transaction").add_argument(
        "selection", type=Path,
    )
    apply = commands.add_parser("apply", help="Apply or resume a previously reviewed selection")
    apply.add_argument("selection", type=Path)
    apply.add_argument("--approve", required=True, help="Approval digest from dry-run")
    commands.add_parser("status", help="Verify saved progress and source UUIDs").add_argument("batch_id", type=UUID)
    # HTTP client logs include URLs and database exception strings may contain input.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        return asyncio.run(_main(parser.parse_args()))
    except KeyboardInterrupt:
        return 130
    except (ValidationError, httpx.HTTPError, OSError) as exc:
        print(f"Historical import stopped ({type(exc).__name__})", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError) as exc:
        reasons = {"batch_not_found", "selection_not_granted", "preview_digest_mismatch", "batch_selection_changed",
                   "historical_batch_busy", "history_ownership_not_configured", "evolution_api_key_missing"}
        reason = str(exc) if str(exc) in reasons else type(exc).__name__
        print(f"Historical import stopped ({reason})", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Historical import stopped ({type(exc).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
