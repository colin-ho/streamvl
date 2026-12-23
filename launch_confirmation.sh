#!/bin/sh
# Default to validation only. Pass --full to continue after exact parity.
set -eu
cd "$(dirname "$0")"
export MODAL_PROFILE=eventual MODAL_ENVIRONMENT=dev-colin
exec modal run --detach --env dev-colin modal_confirmation.py "$@"
