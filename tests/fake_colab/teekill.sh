#!/usr/bin/env bash
# teekill.sh: waits for "progress 3" in work/w-teekill, kills that job's logger (its tee) with KILL, then sends TERM to
# the job 2 s later. The job must still stop the machine and finish job.log.
W=$(cd "$(dirname "$0")" && pwd)/work/w-teekill
for i in $(seq 1 240); do
  pid=$(cat "$W/pid" 2>/dev/null)
  if [ -n "$pid" ] && grep -q "progress 3" "$W/console.txt" 2>/dev/null; then
    tp=$(ps -ef 2>/dev/null | awk -v p="$pid" '$3 == p && /tee -p/ { print $2 }')  # ps -ef works in Git Bash too
    [ -n "$tp" ] || { echo "teekill.sh: no tee found" >&2; exit 1; }
    kill -KILL $tp && echo "killed tee $tp"
    /usr/bin/sleep 2
    kill -TERM "$pid"
    exit 0
  fi
  /usr/bin/sleep 0.5
done
echo "teekill.sh: progress 3 not seen" >&2
exit 1
