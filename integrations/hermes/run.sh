#!/usr/bin/env bash
# Use a private, temporary Hermes home so archive sessions are not retained on disk.
set -euo pipefail
umask 077

config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/whatsapp-hermes"
runtime_root="${XDG_RUNTIME_DIR:-/dev/shm}"
chat_dir="$(mktemp -d "$runtime_root/whatsapp-hermes.XXXXXX")"
trap 'rm -rf -- "$chat_dir"' EXIT
cp -- "$config_dir/config.yaml" "$config_dir/SOUL.md" "$chat_dir/"
cd "$chat_dir"
export HERMES_HOME="$chat_dir"

toolsets=whatsapp_memory,mcp-whatsapp_memory
prepared_python="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["mcp_servers"]["whatsapp_memory"]["command"])' "$chat_dir/config.yaml")"
prepared_hermes="$(dirname -- "$prepared_python")/hermes"
if [[ "${1:-}" == --summary ]]; then
    if (( $# != 3 )); then
        echo 'İstifadə: whatsapp-hermes --summary "Kontakt adı" YYYY-MM-DD' >&2
        exit 2
    fi
    bridge="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["mcp_servers"]["whatsapp_memory"]["args"][0])' "$chat_dir/config.yaml")"
    WAM_HERMES_TOKEN_FILE="$config_dir/dashboard.token" \
        "$prepared_python" "$bridge" --prepare-summary "$2" "$3" > "$chat_dir/digest-query.txt"
    "$prepared_python" "$(dirname -- "$bridge")/summary_review.py" "$chat_dir/digest-query.txt"
elif (( $# == 0 )); then
    "$prepared_hermes" chat --cli --toolsets "$toolsets"
else
    "$prepared_hermes" chat --cli --toolsets "$toolsets" --oneshot --query "$*"
fi
