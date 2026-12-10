#!/usr/bin/env bash
# Run on the LAPTOP. Copies a pod's run directories (+ queue/setup logs) to DEST every 10 minutes,
# so finished runs are safe even if the pod stops (no network volume = container disk is wiped).
# Stops after the queue log contains ALL_DONE (final copy + file-count check) or after MAX_HOURS.
#
#   bash experiments/sync_from_pod.sh <ip> <port> <dest_dir> [queue_log_name] [max_hours]
#   e.g. nohup caffeinate -is bash experiments/sync_from_pod.sh <pod-ip> <ssh-port> \
#          results_local/runpod_2026-12-05 queue2.log 24 >> results_local/runpod_2026-12-05/sync.log 2>&1 &
# caffeinate keeps the Mac from idle-sleeping; a closed lid still sleeps it.
IP=$1; PORT=$2; DEST=$3; QLOG=${4:-queue.log}; MAX_HOURS=${5:-24}
[ -n "$IP" ] && [ -n "$PORT" ] && [ -n "$DEST" ] || { echo "usage: $0 <ip> <port> <dest_dir> [queue_log] [max_hours]"; exit 2; }
mkdir -p "$DEST/runs"; DEST="$(cd "$DEST" && pwd)"
E="ssh -o BatchMode=yes -o ConnectTimeout=20 -i $HOME/.ssh/id_ed25519 -p $PORT"; H=root@$IP
END=$(( $(date +%s) + MAX_HOURS * 3600 ))
# QLOG is relative to /workspace (e.g. 599j/queue_lane0.log); the eval folder is copied too when present.
QBASE=$(basename "$QLOG")
sync_once() {
  rsync -a -e "$E" "$H:/workspace/599j/runs/" "$DEST/runs/" || return 1
  rsync -a -e "$E" "$H:/workspace/$QLOG" "$DEST/" 2>/dev/null
  rsync -a -e "$E" "$H:/workspace/599j/eval/" "$DEST/eval/" 2>/dev/null
  return 0
}
while true; do
  if sync_once; then echo "$(date -u +%m-%d\ %H:%MZ) synced: $(find "$DEST/runs" -type f | wc -l | tr -d ' ') files"
  else echo "$(date -u +%m-%d\ %H:%MZ) sync failed (pod unreachable?)"; fi
  if grep -qx ALL_DONE "$DEST/$QBASE" 2>/dev/null; then
    sync_once
    remote=$($E $H 'find /workspace/599j/runs -type f | wc -l' | tr -d ' '); local_n=$(find "$DEST/runs" -type f | wc -l | tr -d ' ')
    echo "FINAL: remote $remote files, local $local_n files"; grep -E "RESULT|SKIP" "$DEST/$QBASE" | grep -v smoke
    [ "$remote" = "$local_n" ] && echo "COPY COMPLETE: safe to stop the pod" || echo "COUNT MISMATCH: run again"
    exit 0
  fi
  [ "$(date +%s)" -ge "$END" ] && { echo "MAX_HOURS reached without ALL_DONE"; exit 1; }
  sleep 600
done
