#!/usr/bin/env bash
# signal_when.sh NAME TEXT SIGNAL DELAY: waits until work/w-NAME/console.txt contains TEXT, sleeps DELAY seconds, then
# sends SIGNAL to that scenario's job script
W=$(cd "$(dirname "$0")" && pwd)/work/w-$1
for i in $(seq 1 240); do
  pid=$(cat "$W/pid" 2>/dev/null)
  if [ -n "$pid" ] && grep -q "$2" "$W/console.txt" 2>/dev/null; then
    /usr/bin/sleep "$4"
    kill -"$3" "$pid" && echo "sent $3 to $1"
    exit 0
  fi
  /usr/bin/sleep 0.5
done
echo "signal_when.sh: \"$2\" not seen in $1" >&2
exit 1
