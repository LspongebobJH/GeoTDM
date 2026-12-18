#!/usr/bin/env bash
# Keep every GPU busy. Checks hourly; if a GPU has no compute process, starts the
# placeholder job on it. If a real job later appears on that GPU, kills the
# placeholder so the real job gets the whole card.
#
# Polling: while no placeholder of ours is running, check every IDLE_INTERVAL
# (default 3600s). While we hold at least one placeholder, check continuously every
# BUSY_INTERVAL (default 5s) so a real job gets its GPU back within seconds.
#
# Each placeholder allocates only GPU_ALLOC_GB (1 GB) of VRAM, so a real job can
# start on the same card without running out of memory before we release it.
#
# Usage: gpu_watchdog.sh [idle_interval_seconds] [busy_interval_seconds]
# Log:   logs/gpu_watchdog.log
# Stop:  kill $(cat logs/gpu_watchdog.pid)
#
# The placeholder (/mnt/shared-storage-gpfs2/lijiahang1/.local/train.sh) ends with
# `sleep inf`, so it never exits on its own and must be killed. We track each
# placeholder by its own process group so we can kill it and its children exactly,
# without touching real experiments.
set -u
IDLE_INTERVAL=${1:-3600}
BUSY_INTERVAL=${2:-5}
ALLOC_GB=${GPU_ALLOC_GB:-1}
cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/GeoTDM
LOG=logs/gpu_watchdog.log
PLACEHOLDER=/mnt/shared-storage-gpfs2/lijiahang1/.local/train.sh

log() { echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') $*" >> "$LOG"; }

echo $$ > logs/gpu_watchdog.pid
log "watchdog started (pid $$, idle ${IDLE_INTERVAL}s / busy ${BUSY_INTERVAL}s, ${ALLOC_GB}GB per placeholder)"

# GPU index -> pgid of the placeholder we started there ("" if none)
declare -A MINE

# Adopt placeholders left by a previous watchdog (pgid files still pointing at a
# live process group), so a restart does not start duplicates or orphan them.
for f in logs/.watchdog_pgid_gpu*; do
  [ -s "$f" ] || continue
  g=${f##*gpu}; pg=$(tr -d ' \n' < "$f")
  if kill -0 -- "-$pg" 2>/dev/null; then MINE[$g]=$pg; log "GPU $g: adopted placeholder (pgid $pg)"; fi
done

cleanup() {
  kill $(jobs -p) 2>/dev/null
  for g in "${!MINE[@]}"; do
    [ -n "${MINE[$g]}" ] && { kill -- "-${MINE[$g]}" 2>/dev/null; log "GPU $g: placeholder killed (watchdog exiting)"; }
  done
  log "watchdog stopped"
  exit 0
}
trap cleanup TERM INT

while true; do
  for IDX in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
    UUID=$(nvidia-smi -i "$IDX" --query-gpu=uuid --format=csv,noheader)
    # PIDs of compute processes on this GPU
    PIDS=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader \
           | awk -F', ' -v u="$UUID" '$2==u {print $1}')
    MY_PGID=${MINE[$IDX]:-}

    # Is our placeholder still alive?
    if [ -n "$MY_PGID" ] && ! kill -0 -- "-$MY_PGID" 2>/dev/null; then
      log "GPU $IDX: placeholder (pgid $MY_PGID) is gone"
      MINE[$IDX]=""; MY_PGID=""
    fi

    # Does a process that is NOT our placeholder occupy this GPU?
    # nvidia-smi reports host-namespace PIDs, which this container cannot see in
    # /proc, so PIDs cannot be matched to our process group. Count instead: our
    # placeholder holds exactly one compute process per GPU, so any extra one is a
    # real job.
    NPIDS=$(printf '%s\n' $PIDS | grep -c .)
    REAL=0
    if [ -n "$MY_PGID" ]; then
      [ "$NPIDS" -gt 1 ] && REAL=1
    else
      [ "$NPIDS" -gt 0 ] && REAL=1
    fi

    if [ "$REAL" = 1 ] && [ -n "$MY_PGID" ]; then
      kill -- "-$MY_PGID" 2>/dev/null
      log "GPU $IDX: real job detected, placeholder (pgid $MY_PGID) killed"
      MINE[$IDX]=""
      continue
    fi

    if [ -z "$PIDS" ] && [ -z "$MY_PGID" ]; then
      # setsid puts the child in a brand-new session, so $! cannot tell us the new
      # process-group id. Have the child report its own pgid into a file instead.
      PGF="logs/.watchdog_pgid_gpu${IDX}"; : > "$PGF"
      CUDA_VISIBLE_DEVICES=$IDX GPU_ALLOC_GB=$ALLOC_GB setsid nohup bash -c \
        "echo \$\$ > '$PGF'; exec bash '$PLACEHOLDER' --nproc_per_node 1" \
        >> "logs/gpu_watchdog_gpu${IDX}.out" 2>&1 < /dev/null &
      for _ in 1 2 3 4 5; do sleep 1; [ -s "$PGF" ] && break; done
      NEWPG=$(tr -d ' \n' < "$PGF" 2>/dev/null)
      if [ -n "$NEWPG" ]; then
        MINE[$IDX]=$NEWPG
        log "GPU $IDX: idle, placeholder started (pgid $NEWPG)"
      else
        log "GPU $IDX: ERROR placeholder started but pgid unknown; not tracked"
      fi
    fi
  done
  # Holding a placeholder means a real job could appear at any moment, so poll
  # fast. Holding none means there is nothing to release, so poll hourly.
  HOLDING=0
  for g in "${!MINE[@]}"; do [ -n "${MINE[$g]}" ] && HOLDING=1; done
  if [ "$HOLDING" = 1 ]; then S=$BUSY_INTERVAL; else S=$IDLE_INTERVAL; fi
  # Sleep in the background and `wait` on it: bash defers traps until a
  # foreground command ends, so a plain `sleep 3600` would ignore `kill` for an hour.
  sleep "$S" & wait $!
done
