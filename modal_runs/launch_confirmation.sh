#!/bin/sh
# Default to validation only. Pass --full to continue after exact parity.
set -eu
cd "$(dirname "$0")/.."
: "${MODAL_PROFILE:?}" "${MODAL_ENVIRONMENT:?}"
exec modal run --detach modal_runs/modal_confirmation.py "$@"
