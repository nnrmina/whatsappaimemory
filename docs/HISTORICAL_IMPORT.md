# Historical Import v1

Run from the repository root. Historical import is an operator CLI with a maximum of
100 explicitly reviewed provider IDs per batch. The production pilot should use one
conversation and up to five IDs. Dates are timezone-aware and the end is exclusive.

See the [production cutover and rollback plan](HISTORICAL_IMPORT_CUTOVER.md) before deploying the schema.

## Ownership and read access

`EVOLUTION_INSTANCE_NAME` identifies the Evolution instance. The operator pins its
WhatsApp account identity in `EVOLUTION_HISTORY_ACCOUNT.owner_jid` and provides exact
raw conversation JIDs in `conversations`. Selected JIDs must also be in the import
process's explicit `EVOLUTION_ALLOWED_CHATS` list. Provide only independently
verified LID-to-phone mappings in `aliases`. A group is a separate conversation.
Its participant is the sender of an incoming message when verified. An unresolved
group sender remains unresolved in source metadata. Unmapped conversation LIDs and
contradictory alternate identities are quarantined.

New imported rows use the existing `DASHBOARD_TENANT_ID` and `DASHBOARD_USER_ID`.
The dashboard token already binds requests to these values server-side. Dashboard
conversations, messages, sources, summaries and AI Search/RAG read the same scope
from PostgreSQL and Qdrant. Import grants authorize creation in that scope.
Persisted source ownership governs subsequent dashboard access, so editing a grant
does not retroactively revoke access to records already imported. Existing contacts,
sources and owners are preserved. Live webhook routing keeps existing contact scopes and
can use the same independently verified aliases for the configured instance.
The account's JID is attribution for outgoing messages and is independent of both
the authenticated user ID and the contact's JID.

## Set up a private Cinara selection

Set these shell variables from the reviewed audit and instance configuration before
running the commands below. Keep the existing application connection settings in
the repository's normal environment.

- `WHATSAPP_ACCOUNT_JID` is the verified phone JID of the connected account.
- `CINARA_CHATS_JSON` is a JSON array of exact, authorized raw JIDs for this one conversation.
- `CINARA_ALIASES_JSON` is a JSON object of verified LID-to-phone mappings, or `{}`.
- `CINARA_IDS_JSON` is a JSON array containing one to five explicitly selected provider message IDs from the audit.
- `CINARA_SINCE` and `CINARA_UNTIL` are the pilot's ISO 8601 timestamps including offsets.

```bash
cd "$HOME/Desktop/whatsapp-ai-memory"
umask 077
pilot_dir=$(mktemp -d /tmp/cinara-history.XXXXXX)
export EVOLUTION_HISTORY_ACCOUNT=$(
  jq -cn --arg owner "$WHATSAPP_ACCOUNT_JID" \
    --argjson chats "$CINARA_CHATS_JSON" --argjson aliases "$CINARA_ALIASES_JSON" \
    '{owner_jid: $owner, conversations: $chats, aliases: $aliases}'
)
# Apply the reviewed exact allowlist to this shell process only.
export EVOLUTION_ALLOWED_CHATS=$(jq -er 'join(",")' <<<"$CINARA_CHATS_JSON")
batch_id=$(.venv/bin/python -c 'import uuid; print(uuid.uuid4())')
jq -en --arg batch "$batch_id" --argjson chats "$CINARA_CHATS_JSON" \
  --argjson ids "$CINARA_IDS_JSON" --arg since "$CINARA_SINCE" --arg until "$CINARA_UNTIL" \
  'select(($ids | length) >= 1 and ($ids | length) <= 5) |
   {batch_id:$batch, conversations:$chats, message_ids:$ids, since:$since, until:$until}' \
  > "$pilot_dir/selection.json"

.venv/bin/python -m scripts.import_evolution_history dry-run "$pilot_dir/selection.json" \
  > "$pilot_dir/preview.json"
jq '{batch_id, approval_digest, counts, items: [.items[] | {message_id, status, reason, media_status}]}' \
  "$pilot_dir/preview.json"
```

Dry-run uses Evolution's read-only `findMessages` operation and a PostgreSQL
read-only transaction. It neither creates a batch nor contacts the model, vector
store or WhatsApp. The report contains message identifiers and must stay private.

## Apply only after separate approval

Review the exact owner, instance, scope, JIDs, IDs, timestamps, unresolved identities
and dry-run counts. Confirm Alembic revision `90ea1ab42861` and the matching app
and worker code are deployed through the normal production change process. Then
run these commands in the same shell. Repeating the same apply command resumes a
batch. If the source snapshot or selection changes, use a new batch UUID and a
fresh review.

```bash
approval_digest=$(jq -er '.approval_digest' "$pilot_dir/preview.json")
.venv/bin/python -m scripts.import_evolution_history apply "$pilot_dir/selection.json" \
  --approve "$approval_digest" > "$pilot_dir/result.json"
.venv/bin/python -m scripts.import_evolution_history status "$batch_id" \
  > "$pilot_dir/status.json"
jq '{counts, sources:[.items[] | select(.source_id != null) | {message_id, source_id, message_timestamp}]}' \
  "$pilot_dir/status.json"
```

Progress goes to stderr without message bodies. `status` checks source UUIDs
against active, scoped PostgreSQL rows and reports recorded Qdrant outbox status.
Use the returned source UUIDs in the authorized dashboard to check messages and
citations. A killed worker may leave a lease in progress for up to five minutes.
After that lease expires, retry the same batch. If vectors are pending, resume or
let the existing outbox recovery service retry them. A batch can finish with
quarantined IDs or unavailable media. Quarantined records need a corrected,
reviewed selection in a new batch.

## Provider and deletion limits

The importer requests each ID across the whole instance, including variants from
outside the selected conversation. Incomplete results, conflicting records,
unproven aliases, foreign reservations and known deletions stay out of memory.
Old create/delete audit pairs and webhook source pointers protect deleted IDs.
An unmatched legacy deletion in a known account scope blocks new imports until
the audit can identify the deleted record. A deletion for which all records were
purged outside the application requires reconciliation against an operator-held
deletion inventory before the affected history is eligible for a pilot.

Historical audio must include actual bytes in the stored Evolution row. The dry-run
checks that the bytes decode within size limits and marks missing audio. During
apply, the existing Whisper pipeline validates and transcribes accessible audio;
no speech yields no transcript or memory row. The CLI does not call Evolution's
media download endpoint because its Baileys implementation can request a re-upload.
Production Cinara audio availability remains unverified until a reviewed dry-run.
