#!/usr/bin/env bash
# shellcheck disable=SC2034,SC2016  # globals are shared between the sourced files
# cp-agent runtime: environment, logging, background jobs, host access. Sourced by bin/cp-agent.

FC_LOG_TAG=cp-agent
FC_HS_DIR="${FC_HS_DIR:-/var/lib/headscale}"
FC_K3S_DIR="${FC_K3S_DIR:-/var/lib/rancher/k3s}"
FC_K3S_BIN="${FC_K3S_BIN:-/opt/bin/k3s}"
FC_LEGO_DIR="${FC_LEGO_DIR:-/var/lib/frankenscube/lego}"

# Lease timing (PLAN 2.5). A renewal is tried every LEASE_RENEW_SECONDS; a failed or slow attempt
# is cut off after LEASE_ATTEMPT_SECONDS and retried at once, so one stalled S3 call does not cost
# the lease (the aws CLI start takes 1-2 s of each attempt). The holder fences only when no attempt
# succeeded for LEASE_FENCE_SECONDS. A takeover needs TTL + SKEW seconds after the last renewal
# started, and the skew exists for clock offset between the nodes, so a node whose clock runs
# SKEW fast can take over that much earlier. The stop margin is what remains for stopping:
#   renew 10 < retry budget 15 (= fence - renew: two 7 s attempts, a third capped by the fence)
#     < fence 25 < TTL 40
#   fence 25 + stop margin 10 + max clock offset (= skew 10) <= TTL 40 + skew 10 (takeover >= 50 s)
# The stop margin covers: the integer flooring of /proc/uptime (the age reads up to 1 s low), the
# watchdog period (1 s), and `docker rm -f` (a SIGKILL, a few seconds at most).
LEASE_RENEW_SECONDS=10
LEASE_ATTEMPT_SECONDS=7
LEASE_TTL_SECONDS=40
LEASE_FENCE_SECONDS=25
LEASE_SKEW_SECONDS=10
LEASE_STOP_MARGIN_SECONDS=10
GENERATION_DELAY_SECONDS=240

# Refuses to start with timings that break the fencing rule (see above).
lease_timing_check() {
  local budget=$((LEASE_FENCE_SECONDS - LEASE_RENEW_SECONDS))
  local max_clock_offset=$LEASE_SKEW_SECONDS
  if [ "$LEASE_RENEW_SECONDS" -lt "$budget" ] && [ "$budget" -ge $((2 * LEASE_ATTEMPT_SECONDS)) ] \
    && [ "$LEASE_FENCE_SECONDS" -lt "$LEASE_TTL_SECONDS" ] \
    && [ $((LEASE_FENCE_SECONDS + LEASE_STOP_MARGIN_SECONDS + max_clock_offset)) -le $((LEASE_TTL_SECONDS + LEASE_SKEW_SECONDS)) ]; then
    return 0
  fi
  fc_log "invalid lease timing: renew ${LEASE_RENEW_SECONDS}, attempt ${LEASE_ATTEMPT_SECONDS}, fence ${LEASE_FENCE_SECONDS}, ttl ${LEASE_TTL_SECONDS}, skew ${LEASE_SKEW_SECONDS}, stop margin ${LEASE_STOP_MARGIN_SECONDS}"
  return 1
}

agent_init() {
  lease_timing_check || exit 1
  FC_NODE_ENV="${FC_NODE_ENV:-/etc/frankenscube/node.env}"
  if [ -r "$FC_NODE_ENV" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$FC_NODE_ENV"
    set +a
  fi
  # PEERS=a,b (docker --env-file keeps quotes literally, so none are used); space separated inside
  PEERS="${PEERS:-}"
  PEERS="${PEERS//\"/}"
  PEERS="${PEERS//,/ }"
  NODE_IP_MODE="${NODE_IP_MODE:-sdn}"
  : "${NODE_NAME:?NODE_NAME missing}"
  : "${CLUSTER:?CLUSTER missing}"
  : "${CONTROL_BUCKET:?CONTROL_BUCKET missing}"
  : "${PREFIX:?PREFIX missing}"
  AWS_REGION="${AWS_REGION:-us-east-1}"
  NODE_IP="${NODE_IP:-}"
  GENERATION="${GENERATION:-1}"
  HS_NAME="${HS_NAME:-}"
  DISABLE_AGENT="${DISABLE_AGENT:-false}"
  export PEERS
  umask 077
  AGENT_RUN="$FC_RUN_DIR/agent"
  HS_DB="$FC_HS_DIR/db.sqlite"
  mkdir -p "$AGENT_RUN/bg" "$FC_RUN_DIR/marker-requests" "$FC_RUN_DIR/secrets" "$FC_STATE_DIR" "$FC_HS_DIR"
  chmod 0700 "$FC_RUN_DIR/secrets" 2>/dev/null || true
  if [ ! -s "$FC_STATE_DIR/instance-uuid" ]; then
    cat /proc/sys/kernel/random/uuid >"$FC_STATE_DIR/instance-uuid"
  fi
  INSTANCE_UUID=$(head -n1 "$FC_STATE_DIR/instance-uuid")
}

# Monotonic seconds. Every fencing decision uses this clock, never the wall clock (NTP steps must
# not stretch the fence time). FC_NOW_FILE (tests) stands in for it.
fc_mono_epoch() {
  if [ -n "${FC_NOW_FILE:-}" ] && [ -r "$FC_NOW_FILE" ]; then
    cat "$FC_NOW_FILE"
  else
    awk '{print int($1)}' /proc/uptime
  fi
}

# Host actions (systemctl, tailscale, k3s) run in the host namespaces.
host_exec() {
  nsenter -t 1 -m -u -i -n -- "$@"
}

# Step wrapper: a failing step is logged and never stops the loop (fail-static).
step() {
  local name=$1 rc=0
  shift
  "$@" || rc=$?
  if [ "$rc" -ne 0 ]; then
    fc_log "step $name failed (rc=$rc)"
  fi
  return 0
}

# --- background jobs (slow work must never block the lease renewal) --------------------------

bg_dir() { printf '%s/bg' "$AGENT_RUN"; }

# bg_start <name> <function> [args...]: runs the function in a subshell; writes <name>.rc at the end.
bg_start() {
  local name=$1 d
  shift
  d=$(bg_dir)
  rm -f "$d/$name.rc"
  (
    rc=0
    "$@" >>"$d/$name.log" || rc=$?
    echo "$rc" >"$d/$name.rc.tmp"
    mv -f "$d/$name.rc.tmp" "$d/$name.rc"
  ) &
  echo $! >"$d/$name.pid"
  disown "$!" 2>/dev/null || true
}

# prints running | done | none
bg_state() {
  local name=$1 d pid
  d=$(bg_dir)
  if [ -r "$d/$name.rc" ]; then
    echo "done"
    return 0
  fi
  if [ -r "$d/$name.pid" ]; then
    pid=$(cat "$d/$name.pid")
    if kill -0 "$pid" 2>/dev/null; then
      echo running
      return 0
    fi
  fi
  echo none
}

bg_rc() { cat "$(bg_dir)/$1.rc"; }

bg_clear() {
  local d
  d=$(bg_dir)
  rm -f "$d/$1.rc" "$d/$1.pid"
}

bg_kill() {
  local d pid
  d=$(bg_dir)
  if [ -r "$d/$1.pid" ]; then
    pid=$(cat "$d/$1.pid")
    pkill -P "$pid" 2>/dev/null || true
    kill "$pid" 2>/dev/null || true
  fi
  bg_clear "$1"
}
