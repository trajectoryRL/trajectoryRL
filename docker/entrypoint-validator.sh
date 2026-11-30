#!/usr/bin/env bash
# TrajectoryRL validator v1.0.0 entrypoint: runs the SN11 follower validator (trajrl-validator).
# The operator's existing variables are mapped onto the follower's, so a watchtower upgrade needs no change:
#   WALLET_NAME -> TRAJRL_WALLET, WALLET_HOTKEY -> TRAJRL_HOTKEY, NETUID -> TRAJRL_NETUID, NETWORK -> TRAJRL_NETWORK
# A TRAJRL_* variable set by the operator wins.
set -euo pipefail

log() { echo "$(date -u '+%Y-%m-%dT%H:%M:%S%z') [entrypoint] $*"; }

export TRAJRL_WALLET="${TRAJRL_WALLET:-${WALLET_NAME:-validator}}"
export TRAJRL_HOTKEY="${TRAJRL_HOTKEY:-${WALLET_HOTKEY:-default}}"
export TRAJRL_NETUID="${TRAJRL_NETUID:-${NETUID:-11}}"
# NETWORK may carry an inline comment from .env files ("finney          # finney, test, or local").
net="${NETWORK:-finney}"
net="${net%%#*}"
net="$(echo "$net" | xargs)"
export TRAJRL_NETWORK="${TRAJRL_NETWORK:-${net:-finney}}"

# The release version is reported in heartbeats and the provider's validator roster (one number: this image's).
export TRAJRL_VALIDATOR_VERSION="${TRAJRL_VALIDATOR_VERSION:-$(cat /app/VERSION)}"
mkdir -p "$(dirname "$TRAJRL_STATE_FILE")"
log "TrajectoryRL validator $(cat /app/VERSION) (SN11 follower: trajrl-validator)"
log "wallet=${TRAJRL_WALLET}/${TRAJRL_HOTKEY} netuid=${TRAJRL_NETUID} network=${TRAJRL_NETWORK} api=${TRAJRL_API}"
exec trajrl-validator "$@"
