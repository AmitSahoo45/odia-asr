#!/usr/bin/env bash
# Runs one Colab training job: scripts/colab_train.py on a GPU machine. Run it in WSL Ubuntu as the normal user:
#   bash -l scripts/colab_train_job.sh BUNDLE CONFIG GPUS SESSION [MAX_MINUTES]
#   bash -l scripts/colab_train_job.sh train-a1 configs/train-a1.json G4,A100,L4 odia-train
#   ODIA_TEST_SELF_RELEASE=1 bash -l scripts/colab_train_job.sh train-trial configs/train-trial-t4.json T4 odia-trial 25
# BUNDLE is a folder made by scripts/make_train_set.py: data/subsets/BUNDLE/upload.tar goes up in 16 MiB parts with a
# sha256 check. GPUS lists the GPU types to try, in order (T4, L4, G4, A100), each with at most ODIA_TRIES (default 2)
# colab new attempts; the machines are named SESSION-1, SESSION-2, ... CONFIG's out_dir must be /content/odia/out/RUN:
# the outputs go to results/RUN/, and everything this script prints also goes to results/RUN/job.log. Files of an
# earlier failed run of the same RUN are first moved to results/RUN/earlier-DATE-TIME/.
#
# Time limit, counted from the moment the machine is assigned: 6 h on a G4 or an A100, 10 h on an L4, 30 min on a T4,
# unless CONFIG's "limit_minutes" sets others (whole minutes from 5 to 960 per GPU type, e.g. {"G4": 480, "L4": 960}).
# MAX_MINUTES (5 to 960) can only shorten it, and so can the balance (below). Three things enforce it:
#  - colab_train.py plans its run to end 15 minutes before the limit (7 on a T4 with the self-release test, else 5),
#    the time the downloads need, or CONFIG's "reserve_minutes" (5 to 120) before it; it shortens training if it must,
#    and ends its own process 2 minutes after that;
#  - on the laptop, a timer ends this script 90 s before the limit, and the EXIT trap stops the machine;
#  - on the machine, a watchdog process that the first cell starts releases the machine 30 s before the limit with the
#    request google.colab.runtime.unassign() sends (POST http://$TBE_RUNTIME_ADDR/unassign), even if the laptop is
#    asleep or offline. With ODIA_TEST_SELF_RELEASE=1 the job ends by testing it: after the downloads it moves the
#    watchdog's time to now and watches colab sessions until the machine is gone.
# Balance: a GPU type is tried only if the balance covers ODIA_MIN_BALANCE (default 50) plus the GPU's hourly rate
# (rate_of below) for the time limit and 1 minute per upload part, plus the account's current usage rate for the time
# limit. Once the machine runs, the limit is moved earlier if the rate colab usage shows would take the balance below
# the floor. The balance is checked about every 3 minutes for the first 20 minutes of colab_train.py, then about every
# 10 to 12 minutes (a snapshot copy delays a check), and below the floor the job ends and stops the machine.
# While colab_train.py runs, each new snapshot it lists in out_dir/snapshot.sha256 is copied to results/RUN/snapshot/
# (sha256 checked). At the end: log.txt, run_info.json, predictions.csv and every file listed in out_dir/outputs.sha256
# (sha256 checked), and, if the run did not finish, its last snapshot.
# Exit code: 0 done; 1 failed (the files downloaded are kept, predictions.csv as predictions.partial.csv); 2 bad
# arguments; 124 colab_train.py did not finish in time; 128+N ended by signal N; 3 a machine from this job may still be
# running, or there are more machines than before the job: run colab sessions now. If job.log does not end with
# "exit code N", this script was killed before it could stop the machine: run colab sessions (the watchdog releases the
# machine at the time limit).
set -uo pipefail
trap '' PIPE  # a closed console must not kill the job: the EXIT trap has to stop the machine

usage() { awk 'NR > 1 && /^#/ { print; next } NR > 1 { exit }' "$0" >&2; exit 2; }
[ $# -ge 4 ] && [ $# -le 5 ] || usage
BUNDLE=$1
CONFIG=$2
GPUS=$3
SBASE=$4
MAX_MINUTES=${5:-}
rate_of() {  # compute units per hour: T4 and L4 from measured colab usage (Dec 2026), A100 and G4 from third-party
  case $1 in   # measurements; the job log records each machine's live rate.
    T4) echo 1.4 ;;
    L4) echo 2.73 ;;
    G4) echo 10.0 ;;
    A100) echo 6.7 ;;
    *) return 1 ;;
  esac
}
LIMITS=''  # the config's limit_minutes as "GPU=MINUTES ...", read below
limit_of() {  # minutes from the assignment of the machine
  local kv
  for kv in $LIMITS; do
    if [ "${kv%%=*}" = "$1" ]; then echo "${kv#*=}"; return 0; fi
  done
  case $1 in
    T4) echo 30 ;;
    L4) echo 600 ;;
    G4 | A100) echo 360 ;;
    *) return 1 ;;
  esac
}
[[ $BUNDLE =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "BUNDLE must be a folder name, not $BUNDLE" >&2; exit 2; }
if ! [[ $SBASE =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,35}$ ]]; then
  echo "SESSION must be at most 36 letters, digits, - and _, not $SBASE" >&2
  exit 2
fi
IFS=, read -r -a GPU_LIST <<<"$GPUS"
[ "${#GPU_LIST[@]}" -ge 1 ] || { echo "GPUS must be a comma-separated list of T4, L4, G4 and A100, not $GPUS" >&2; exit 2; }
for g in "${GPU_LIST[@]}"; do
  rate_of "$g" >/dev/null || { echo "GPUS must be a comma-separated list of T4, L4, G4 and A100, not $GPUS" >&2; exit 2; }
done
if [ -n "$MAX_MINUTES" ] && { ! [[ $MAX_MINUTES =~ ^[1-9][0-9]{0,3}$ ]] || [ "$MAX_MINUTES" -lt 5 ] ||
  [ "$MAX_MINUTES" -gt 1200 ]; }; then
  echo "MAX_MINUTES must be a whole number from 5 to 1200, not $MAX_MINUTES" >&2
  exit 2
fi
TRIES=${ODIA_TRIES:-2}
[[ $TRIES =~ ^[1-5]$ ]] || { echo "ODIA_TRIES must be a whole number from 1 to 5, not $TRIES" >&2; exit 2; }
FLOOR=${ODIA_MIN_BALANCE:-50}  # the balance, in compute units, that a job must never take the account below
if ! [[ $FLOOR =~ ^[0-9]{1,4}([.][0-9]{1,2})?$ ]]; then
  echo "ODIA_MIN_BALANCE must be a number of compute units such as 50 or 20.5, not $FLOOR" >&2
  exit 2
fi
SELF_RELEASE=${ODIA_TEST_SELF_RELEASE:-0}
[[ $SELF_RELEASE =~ ^[01]$ ]] || { echo "ODIA_TEST_SELF_RELEASE must be 0 or 1, not $SELF_RELEASE" >&2; exit 2; }

cd "$(dirname "$0")/.." || exit 1
# REQUEST_TIMEOUT is read by the CLI's kernel client (workaround for issue #285); COLAB_CLI_* are set for colab new below
export PATH="$HOME/.local/bin:$PATH" UV_PROJECT_ENVIRONMENT="$HOME/.venvs/odia-asr" PYTHONUNBUFFERED=1 REQUEST_TIMEOUT=60

TAR="data/subsets/$BUNDLE/upload.tar"
PARTS="data/subsets/$BUNDLE/upload.tar.part"
[ -s "$TAR" ] || { echo "missing $TAR: run scripts/make_train_set.py first" >&2; exit 1; }
[ -f "$CONFIG" ] || { echo "missing $CONFIG" >&2; exit 1; }
size=$(stat -c %s "$TAR") || exit 1
[ "$size" -le $((1024 * 1024 * 1024)) ] || { echo "$TAR is over 1 GiB: fetch such data on the machine" >&2; exit 1; }
parts=$(((size + 16777215) / 16777216))  # 16 MiB parts; the balance checks allow 1 minute for each
CFG_OUT=$(uv run python -c '
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
if "models" in cfg:
    sys.exit("this is an inference config: run it with scripts/colab_infer_job.sh")
if cfg.get("upload_tar") != "/content/odia/upload.tar":
    sys.exit("upload_tar must be /content/odia/upload.tar")
limits = cfg.get("limit_minutes", {})
if not isinstance(limits, dict) or any(
        k not in ("T4", "L4", "G4", "A100") or type(v) is not int or not 5 <= v <= 1200 for k, v in limits.items()):
    sys.exit("limit_minutes must map T4, L4, G4 or A100 to whole minutes from 5 to 1200")
reserve = cfg.get("reserve_minutes")
if reserve is not None and (type(reserve) is not int or not 5 <= reserve <= 120):
    sys.exit("reserve_minutes must be whole minutes from 5 to 120")
keep_snaps = cfg.get("keep_snapshots", 1)
if type(keep_snaps) is not int or not 1 <= keep_snaps <= 10:
    sys.exit("keep_snapshots must be a whole number from 1 to 10")
print(cfg["out_dir"])
print(" ".join("%s=%d" % kv for kv in sorted(limits.items())))
print("" if reserve is None else reserve)
print(keep_snaps)
print(1 if cfg.get("kathbath_train") else 0)
' "$CONFIG") || { echo "cannot use $CONFIG (see above)" >&2; exit 1; }
OUT=$(printf '%s\n' "$CFG_OUT" | sed -n 1p)
LIMITS=$(printf '%s\n' "$CFG_OUT" | sed -n 2p)
CFG_RESERVE=$(printf '%s\n' "$CFG_OUT" | sed -n 3p)
KEEP_SNAPS=$(printf '%s\n' "$CFG_OUT" | sed -n 4p)
HAS_KATHBATH=$(printf '%s\n' "$CFG_OUT" | sed -n 5p)
RUN=${OUT#/content/odia/out/}
if [ "$RUN" = "$OUT" ] || ! [[ $RUN =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "out_dir in $CONFIG must be /content/odia/out/RUN, RUN a folder name, not $OUT" >&2
  exit 1
fi
R="results/$RUN"
DL="$R/.download"
[ ! -e "$R/predictions.csv" ] || { echo "$R/predictions.csv exists: give this run its own out_dir" >&2; exit 1; }
mkdir -p "$R" "$HOME/.cache" || exit 1
exec 9>"$HOME/.cache/odia-asr-colab-job.lock" || exit 1
flock -n 9 || { echo "another colab_infer_job.sh or colab_train_job.sh is running: wait until it ends" >&2; exit 1; }
# Files of an earlier failed run of this out_dir are kept, but moved out of the way (.download becomes download).
earlier="$R/earlier-$(date +%Y%m%d-%H%M%S)"
while IFS= read -r -d '' f; do
  name=${f##*/}
  { mkdir -p "$earlier" && mv "$f" "$earlier/${name#.}"; } || exit 1
done < <(find "$R" -mindepth 1 -maxdepth 1 ! -name job.log ! -name 'earlier-*' -print0)

LOG="$R/job.log"
# Small files, in RAM where possible: with the disk full, the stop at the end must still work
TMPD=$(mktemp -d -p /dev/shm 2>/dev/null || mktemp -d) || exit 1
MAIN_PID=$$
phase=pre   # pre: no machine asked for; new: colab new started; up: colab new succeeded
asked=0     # 1 once colab new has run
S=''        # the session name of this try
GPU=''
RATE=''
LIMIT=''
HARD=''     # the time limit, in seconds since 1970 (also in $TMPD/hard for the timer)
T_ASSIGN=''
EP=''       # this job's machine (endpoint), once known
CHILD=''
balance_start=''
assigned_before=''
rate_before=0
bal=''
urate=''
TEE_PID=''
COPIER_PID=''
REAPER_PID=''
WATCHDOG=0  # 1 once the first cell reports the watchdog running on the machine

alive() { [ -n "$TEE_PID" ] && kill -0 "$TEE_PID" 2>/dev/null; }
say() {  # a status line, on the console and in the log (straight into the log if tee is gone)
  local line
  line="$(date +%H:%M:%S) $*"
  if alive; then printf '%s\n' "$line"; else printf '%s\n' "$line" >>"$LOG"; fi
}
show() { if alive; then cat "$1"; else cat "$1" >>"$LOG"; fi; }
hm() { date -d "@$1" +%H:%M:%S; }
# bg OUT COMMAND...: runs COMMAND in the background and waits for it, so that a signal is handled at once. OUT is - for
# the console, FILE to write its output to FILE, or +FILE to add it to FILE. The redirection goes on the background
# command only: a redirected function call would leave the EXIT trap writing into that file and would keep a copy of
# the console pipe open, so tee would never end.
bg() {
  local out=$1
  shift
  case $out in
    -) "$@" </dev/null & ;;
    +*) "$@" </dev/null >>"${out#+}" 2>&1 & ;;
    *) "$@" </dev/null >"$out" 2>&1 & ;;
  esac
  CHILD=$!
  wait "$CHILD"
  local rc=$?
  CHILD=''
  return "$rc"
}
on_signal() {
  trap '' HUP INT TERM
  say "signal $1: ending the job"
  if [ -n "$CHILD" ]; then  # timeout passes the signal on to colab
    kill -TERM "$CHILD" 2>/dev/null
    wait "$CHILD" 2>/dev/null
  fi
  exit $((128 + $1))
}
child_exit() {  # TERM in a helper process (timer, copier): end its colab call too, then the helper
  trap '' TERM
  [ -z "$CHILD" ] || kill -TERM "$CHILD" 2>/dev/null
  exit 0
}
usage_value() { sed -n "s/^$1: \\([0-9.][0-9.]*\\).*/\\1/p" "$2" 2>/dev/null | tail -n 1; }
usage_now() {  # usage_now FILE: colab usage into FILE; sets bal and urate (units/h, all machines); 1 if it failed
  bg "$1" timeout -k 30 300 colab usage || return 1
  bal=$(usage_value 'Current balance' "$1")
  urate=$(usage_value 'Usage rate' "$1")
  [ -n "$urate" ] || urate=0
  [ -n "$bal" ]
}
set_hard() {  # set_hard TIME: the time limit; the timer reads it from $TMPD/hard
  HARD=$1
  printf '%s\n' "$HARD" >"$TMPD/hard.tmp" && mv -f "$TMPD/hard.tmp" "$TMPD/hard"
}

# Endpoints in the session list $1 that belong to this job: EP once known. Without EP: after a successful colab new,
# only the session listed as [S]; after a failed or cut-short colab new, sessions with this try's GPU that were not
# listed before it. Lines look like "[name] endpoint | Hardware: T4 | Shape: ... | Variant: ...".
job_sessions() {
  if [ -n "$EP" ]; then
    awk -v e="$EP" '/ \| Hardware: / && $2 == e { print $2 }' "$1"
  elif [ "$phase" = up ]; then  # never pick by GPU here: a runtime opened in the browser meanwhile would match
    awk -v n="[$S]" '/ \| Hardware: / && $1 == n { print $2 }' "$1"
  else
    awk -v g="$GPU" 'FILENAME == ARGV[1] { old[$1] = 1; next }
      / \| Hardware: / && $5 == g && !($2 in old) { print $2 }' "$TMPD/before.endpoints" "$1"
  fi
}

# Sets EP from the colab CLI's own list of sessions, ~/.config/colab-cli/sessions.json (no network call). S stays in
# that list until colab stop -s S succeeds. Python from the project environment, not uv run: no sync, no lock.
read_ep() {
  local try
  for try in 1 2 3; do  # the CLI rewrites the file in place, so a read can catch it half written
    bg "$TMPD/ep.out" timeout -k 10 60 "$UV_PROJECT_ENVIRONMENT/bin/python" -c '
import json, os, sys
with open(os.path.expanduser("~/.config/colab-cli/sessions.json"), encoding="utf-8") as f:
    print("endpoint", json.load(f)[sys.argv[1]]["endpoint"])
' "$S"
    EP=$(sed -n 's/^endpoint \([A-Za-z0-9][A-Za-z0-9._-]*\)$/\1/p' "$TMPD/ep.out" | tail -n 1)
    [ -z "$EP" ] || return 0
    [ "$try" -eq 3 ] || bg - sleep 1
  done
  return 1
}

stop_machine() {  # returns 0 once the session list shows no machine of this job
  local try tries targets t polls=1 quiet=0 found=0
  if [ "$phase" = up ]; then
    [ -n "$EP" ] || read_ep  # for example after a signal cut the first read short
    say "stopping $S (${EP:-endpoint unknown})"
    bg "$TMPD/stop.out" timeout -k 30 400 colab stop -s "$S"
    show "$TMPD/stop.out"
  elif ! grep -qE 'Backend rejected accelerator|Allocation refused' "$TMPD/new.out" 2>/dev/null; then
    polls=10  # a machine from a failed or cut-short colab new can show up minutes later, as [?] (issue #263)
    say "colab new did not finish: watching the session list for a new $GPU session for about 5 minutes"
  fi
  tries=$((polls + 6))
  for try in $(seq 1 "$tries"); do
    if bg "$TMPD/sessions.end" timeout -k 30 300 colab sessions; then
      targets=$(job_sessions "$TMPD/sessions.end")
      if [ -z "$targets" ]; then
        if [ "$phase" = up ] || [ "$found" -eq 1 ]; then return 0; fi
        quiet=$((quiet + 1))
        [ "$quiet" -lt "$polls" ] || return 0
      else
        found=1
        for t in $targets; do
          say "stopping $t"
          bg "$TMPD/stop.out" timeout -k 30 400 colab stop -s "$t"
          show "$TMPD/stop.out"
        done
      fi
    else
      cat "$TMPD/sessions.end" >>"$LOG"
    fi
    [ "$try" -eq "$tries" ] || bg - sleep 30
  done
  return 1
}

report_usage() {  # returns 1 if more machines are assigned than before the job
  local try after='' balance_end
  for try in 1 2; do
    if ! bg "$TMPD/usage.end" timeout -k 30 300 colab usage; then
      say "colab usage failed after the job"
      [ -n "$after" ] || return 0
      say "WARNING: colab usage showed $after machines assigned after the job, $assigned_before before it"
      return 1
    fi
    after=$(sed -n 's/^Active assignments: \([0-9][0-9]*\).*/\1/p' "$TMPD/usage.end")
    { [ -n "$after" ] && [ -n "$assigned_before" ] && [ "$after" -gt "$assigned_before" ]; } || break
    bg - sleep 30
  done
  show "$TMPD/usage.end"
  balance_end=$(usage_value 'Current balance' "$TMPD/usage.end")
  if [ -n "$balance_end" ] && [ -n "$balance_start" ]; then
    say "balance $balance_start before the job, $balance_end after: $(awk -v a="$balance_start" -v b="$balance_end" \
      'BEGIN { printf "%.2f", a - b }') units used (account-wide)"
    if awk -v b="$balance_end" -v f="$FLOOR" 'BEGIN { exit !(b + 0 < f + 0) }'; then
      say "WARNING: the balance is below $FLOOR units"
    fi
  fi
  if [ -n "$after" ] && [ -n "$assigned_before" ] && [ "$after" -gt "$assigned_before" ]; then
    say "WARNING: $after machines assigned now, $assigned_before before the job"
    return 1
  fi
  return 0
}

stop_helper() {  # stop_helper PID: ends the timer or the copier (each ends its own colab call first)
  local i
  [ -n "$1" ] || return 0
  kill -TERM "$1" 2>/dev/null
  for i in $(seq 1 90); do
    kill -0 "$1" 2>/dev/null || return 0
    sleep 0.5
  done
}

finish() {
  local status=$?
  trap '' HUP INT TERM
  stop_helper "$COPIER_PID"
  stop_helper "$REAPER_PID"
  rm -f "$PARTS"[0-9]*  # first, to free the disk space the job used before the stop needs any
  if [ "$phase" != pre ]; then
    if stop_machine; then
      say "no machine from this job is left"
    else
      say "WARNING: a machine from this job may still be running: run colab sessions and stop any session" \
        "that was not listed before the job"
      status=3
    fi
  fi
  [ "$asked" -eq 0 ] || report_usage || status=3
  if [ ! -d "$R/snapshot" ] && [ -d "$R/.snapshot-tmp/old" ]; then mv "$R/.snapshot-tmp/old" "$R/snapshot"; fi
  rm -rf "$R/.snapshot-tmp" "$TMPD"
  [ ! -d "$DL" ] || rmdir "$DL" 2>/dev/null || say "downloaded files kept in $DL"
  say "exit code $status"
  exec >&- 2>&-
  local i  # give tee up to 5 s to write the last lines; never wait for it without a limit
  for i in 1 2 3 4 5 6 7 8 9 10; do
    alive || break
    sleep 0.5
  done
  exit "$status"
}
trap finish EXIT
trap 'on_signal 1' HUP
trap 'on_signal 2' INT
trap 'on_signal 15' TERM

# The laptop's side of the time limit: 90 s before it, ends this script, whose EXIT trap stops the machine.
reaper() {
  trap child_exit TERM
  trap '' HUP INT
  local hard left
  while :; do
    hard=$(cat "$TMPD/hard" 2>/dev/null)
    [[ $hard =~ ^[0-9]+$ ]] || hard=$HARD
    left=$((hard - 90 - $(date +%s)))
    [ "$left" -gt 0 ] || break
    bg - sleep $((left < 30 ? left : 30))
  done
  say "time limit: ending the job $((($(date +%s) - T_ASSIGN) / 60)) min after the machine was assigned"
  kill -TERM "$MAIN_PID" 2>/dev/null
  bg - sleep 150
  if kill -0 "$MAIN_PID" 2>/dev/null; then
    say "the job has not ended: stopping $S from the timer"
    bg +"$LOG" timeout -k 30 400 colab stop -s "$S"
  fi
}

# copy_live_logs DIR DEST: copies training log, dev predictions and run_info alongside each snapshot (best-effort).
copy_live_logs() {
  local ct=$1 dest=$2 f
  mkdir -p "$dest" "$R/live" || return 0
  for f in train_log.csv dev_predictions.csv run_info.json log.txt; do
    rm -f "$ct/$f.tmp"
    if bg "$ct/logdl.out" timeout -k 30 120 colab download -s "$S" "$OUT/$f" "$ct/$f.tmp" && [ -s "$ct/$f.tmp" ]; then
      cp -f "$ct/$f.tmp" "$dest/$f"
      mv -f "$ct/$f.tmp" "$R/live/$f"
    else
      rm -f "$ct/$f.tmp"
    fi
  done
}

# copy_snapshot DIR: copies the snapshot that $OUT/snapshot.sha256 lists (sha256 checked), unless it is the one copied
# last (DIR/have). When KEEP_SNAPS == 1, replaces $R/snapshot; when KEEP_SNAPS > 1, stores each step in its own folder
# $R/snapshots/step-N, copies training logs and dev scores with it, and removes older folders only after the new one
# passes its checksum. Returns 1 if the list or a part could not be copied.
copy_snapshot() {
  local ct=$1 step sha name ok target old_dir count
  rm -f "$ct/list"
  bg "$ct/dl.out" timeout -k 30 300 colab download -s "$S" "$OUT/snapshot.sha256" "$ct/list" || return 1
  { [ -s "$ct/list" ] && ! cmp -s "$ct/list" "$ct/have"; } || return 0
  if grep -qvE '^[0-9a-f]{64}  snapshot-[0-9]{6}\.tar\.part[0-9]{3}$' "$ct/list"; then
    say "snapshot.sha256 has a line that is not a snapshot part: not copying that snapshot"
    cp -f "$ct/list" "$ct/have"
    return 1
  fi
  step=$(sed -n '1s/^.* snapshot-0*\([0-9][0-9]*\)\.tar\.part[0-9]*$/\1/p' "$ct/list")
  { rm -rf "$R/.snapshot-tmp/new" && mkdir -p "$R/.snapshot-tmp/new"; } || return 1
  ok=1
  while read -r sha name; do
    if ! bg "$ct/dl.out" timeout -k 30 600 colab download -s "$S" "$OUT/$name" "$R/.snapshot-tmp/new/$name" ||
      [ "$(sha256sum <"$R/.snapshot-tmp/new/$name" | cut -c 1-64)" != "$sha" ]; then
      ok=0
      break
    fi
  done <"$ct/list"
  if [ "$ok" -eq 0 ]; then
    show "$ct/dl.out"
    say "copying the snapshot of step $step failed"
    return 1
  fi
  cp -f "$ct/list" "$R/.snapshot-tmp/new/snapshot.sha256" || return 1
  if ! (cd "$R/.snapshot-tmp/new" && sha256sum -c --quiet snapshot.sha256); then
    say "snapshot of step $step failed final sha256sum -c: not keeping"
    return 1
  fi
  if [ "$KEEP_SNAPS" -gt 1 ]; then
    mkdir -p "$R/snapshots" || return 1
    target="$R/snapshots/step-$step"
    rm -rf "$target" || return 1
    mv "$R/.snapshot-tmp/new" "$target" || return 1
    copy_live_logs "$ct" "$target"
    # Delete older snapshot folders ONLY AFTER this new one has passed checksum and moved into place.
    mapfile -t snap_dirs < <(find "$R/snapshots" -mindepth 1 -maxdepth 1 -type d -name 'step-*' -printf '%f\n' | sort -t- -k2,2n)
    count=${#snap_dirs[@]}
    if [ "$count" -gt "$KEEP_SNAPS" ]; then
      for old_dir in "${snap_dirs[@]:0:$((count - KEEP_SNAPS))}"; do
        rm -rf "$R/snapshots/$old_dir"
        say "pruned older snapshot $old_dir (keeping $KEEP_SNAPS most recent)"
      done
    fi
    cp -f "$ct/list" "$ct/have"
    say "copied the snapshot of step $step ($(wc -l <"$ct/list") parts, sha256 checked) + logs to $target"
  else
    if ! { rm -rf "$R/.snapshot-tmp/old" &&
      { [ ! -d "$R/snapshot" ] || mv "$R/snapshot" "$R/.snapshot-tmp/old"; } &&
      mv "$R/.snapshot-tmp/new" "$R/snapshot" && rm -rf "$R/.snapshot-tmp/old"; }; then
      say "could not put the snapshot of step $step in $R/snapshot"
      return 1
    fi
    cp -f "$ct/list" "$ct/have"
    say "copied the snapshot of step $step ($(wc -l <"$ct/list") parts, sha256 checked) to $R/snapshot"
  fi
}

# While colab_train.py runs: copy_snapshot every 30 s for the first 20 minutes, then every 2 minutes, and the balance
# every fifth time.
copier() {
  trap child_exit TERM
  trap '' HUP INT
  local ct="$TMPD/copier" polls=0 t0
  t0=$(date +%s)
  while :; do
    if [ $(($(date +%s) - t0)) -lt 1200 ]; then bg - sleep 30; else bg - sleep 120; fi
    polls=$((polls + 1))
    if [ $((polls % 5)) -eq 0 ] && usage_now "$ct/usage"; then
      say "balance $bal units; usage rate $urate units/h for all machines of the account ($rate_before before this job)"
      if awk -v b="$bal" -v f="$FLOOR" 'BEGIN { exit !(b + 0 < f + 0) }'; then
        say "the balance is below $FLOOR units: ending the job"
        kill -TERM "$MAIN_PID" 2>/dev/null
        return
      fi
    fi
    copy_snapshot "$ct"
  done
}

# From here on everything goes to the console and to the log; tee survives a closed console and ignores signals.
exec > >(trap '' HUP INT TERM; exec tee -p -a "$LOG") 2>&1
TEE_PID=$!
say "job: bundle $BUNDLE ($parts upload parts), config $CONFIG, GPUs $GPUS (at most $TRIES tries each)," \
  "sessions $SBASE-N, outputs in $R$([ "$SELF_RELEASE" -eq 0 ] || echo ', then the self-release test')"
SHA=$(sha256sum "$TAR" | cut -d ' ' -f 1) || { say "sha256sum failed"; exit 1; }

# 1. A machine: the GPU types in order, at most TRIES colab new each. colab new sends one assignment request: if a retry
# were refused, colab new would report a refusal, and a machine from the first, timed-out request would show up later
# without being watched for.
attempt=0
for GPU in "${GPU_LIST[@]}"; do
  RATE=$(rate_of "$GPU")
  LIMIT=$(limit_of "$GPU")
  if [ -n "$MAX_MINUTES" ] && [ "$MAX_MINUTES" -lt "$LIMIT" ]; then LIMIT=$MAX_MINUTES; fi
  for try in $(seq 1 "$TRIES"); do
    attempt=$((attempt + 1))
    S="$SBASE-$attempt"
    EP=''
    usage_now "$TMPD/usage.before" || { show "$TMPD/usage.before"; say "colab usage failed: check the sign-in"; exit 1; }
    show "$TMPD/usage.before"
    if [ -z "$balance_start" ]; then
      balance_start=$bal
      assigned_before=$(sed -n 's/^Active assignments: \([0-9][0-9]*\).*/\1/p' "$TMPD/usage.before")
      [ -n "$assigned_before" ] || { say "cannot read the active assignments from colab usage"; exit 1; }
    fi
    rate_before=$urate
    need=$(awk -v f="$FLOOR" -v r="$RATE" -v m="$LIMIT" -v p="$parts" -v o="$rate_before" \
      'BEGIN { printf "%.2f", f + (r * (m + p) + o * m) / 60 }')
    if ! awk -v b="$bal" -v n="$need" 'BEGIN { exit !(b + 0 >= n + 0) }'; then
      say "balance $bal is below $need ($FLOOR + $RATE units/h for $LIMIT + $parts min + the $rate_before units/h" \
        "already in use for $LIMIT min): not trying $GPU"
      continue 2
    fi
    bg "$TMPD/sessions.before" timeout -k 30 300 colab sessions
    rc=$?
    show "$TMPD/sessions.before"
    [ "$rc" -eq 0 ] || { say "colab sessions failed"; exit 1; }
    awk '/ \| Hardware: / { print $2 }' "$TMPD/sessions.before" >"$TMPD/before.endpoints"
    if awk -v n="[$S]" '$1 == n { f = 1 } END { exit !f }' "$TMPD/sessions.before"; then
      say "a session named $S exists: stop it first or use another SESSION"
      exit 1
    fi
    named=$(awk '/ \| Hardware: / && $1 != "[?]" { printf " %s", $1 }' "$TMPD/sessions.before")
    [ -z "$named" ] || say "note: sessions made with colab new are running:$named. A killed job can leave one" \
      "behind: stop it if it is not in use"
    phase=new
    asked=1
    say "starting a $GPU machine named $S (try $try of $TRIES for $GPU; time limit $LIMIT min from its assignment)"
    bg "$TMPD/new.out" timeout -k 30 1500 env COLAB_CLI_REQUEST_TIMEOUT=300 COLAB_CLI_ASSIGN_RETRIES=0 \
      colab new -s "$S" --gpu "$GPU"
    rc=$?
    show "$TMPD/new.out"
    if [ "$rc" -eq 0 ]; then
      phase=up
      break 2
    fi
    say "colab new failed for $GPU (exit code $rc)"
    if ! stop_machine; then
      say "WARNING: a machine from this try may still be running: run colab sessions"
      exit 3
    fi
    phase=pre
    [ "$try" -eq "$TRIES" ] || bg - sleep 60
  done
done
[ "$phase" = up ] || { say "no machine: no GPU type in $GPUS could be had within the balance"; exit 1; }
T_ASSIGN=$(date +%s)
set_hard $((T_ASSIGN + LIMIT * 60))
reaper &
REAPER_PID=$!
if ! read_ep; then
  show "$TMPD/ep.out"
  say "cannot read the endpoint of $S from ~/.config/colab-cli/sessions.json"
  exit 1
fi
say "machine $S is $EP ($GPU); time limit $(hm "$HARD")"

# shorten_for_balance: moves the time limit earlier if the balance would go below the floor before it, at the rate
# colab usage shows for all machines (at least the rate before the job plus this GPU's table rate).
shorten_for_balance() {
  local burn allowed now
  now=$(date +%s)
  burn=$(awk -v u="$urate" -v b="$rate_before" -v t="$RATE" 'BEGIN { m = b + t; printf "%.2f", (u + 0 > m) ? u : m }')
  allowed=$(awk -v x="$bal" -v f="$FLOOR" -v r="$burn" 'BEGIN { printf "%d", (x - f) * 3600 / r - 300 }')
  if [ $((now + allowed)) -lt "$HARD" ]; then
    set_hard $((now + allowed))
    say "at $burn units/h, the balance of $bal stays above $FLOOR for $((allowed / 60)) more minutes: time limit" \
      "moved to $(hm "$HARD")"
  fi
}
machine_rate() { awk -v u="$urate" -v b="$rate_before" 'BEGIN { printf "%.2f", u - b }'; }
if usage_now "$TMPD/usage.new"; then
  show "$TMPD/usage.new"
  say "usage rate $urate units/h for all machines of the account, $rate_before before this job: this $GPU machine" \
    "about $(machine_rate) units/h (table $RATE)"
  shorten_for_balance
fi

# 2. First cell: folders, and the watchdog that releases the machine at the time limit. Then the uploads: the tar in
# 16 MiB parts (issues #272 and #297), joined and hashed on the machine, and the config.
cat >"$TMPD/ready.py" <<'EOF'
import os, subprocess, sys, time

WATCHDOG = r'''
import os, sys, time, urllib.request

base, addr, at = sys.argv[1], sys.argv[2], float(sys.argv[3])


def log(message):
    with open(os.path.join(base, "log.txt"), "a") as f:
        f.write(time.strftime("%H:%M:%S UTC ", time.gmtime()) + message + "\n")


def deadline(last):
    try:
        with open(os.path.join(base, "deadline")) as f:
            return float(f.read().strip())
    except (OSError, ValueError):
        return last


log("watchdog %d started" % os.getpid())
shown = None
while True:
    at = deadline(at)
    if at != shown:
        log("releases the machine at " + time.strftime("%H:%M:%S UTC", time.gmtime(at)))
        shown = at
    left = at - time.time()
    if left <= 0:
        break
    time.sleep(min(20.0, left))
for attempt in range(1, 21):  # what google.colab.runtime.unassign() sends, without its browser part
    try:
        request = urllib.request.Request("http://%s/unassign" % addr, data=b"", method="POST")
        with urllib.request.urlopen(request, timeout=30) as response:
            log("unassign request %d: HTTP %d" % (attempt, response.status))
            if response.status == 200:
                break
    except Exception as e:
        log("unassign request %d failed: %r" % (attempt, e))
    time.sleep(15)
'''

base = "/content/odia/watchdog"
os.makedirs("/content/odia/parts", exist_ok=True)
os.makedirs("/content/odia/prefetch", exist_ok=True)
os.makedirs(base, exist_ok=True)
release_at = time.time() + float(os.environ["ODIA_RELEASE_IN_S"])
with open(base + "/deadline.tmp", "w") as f:
    f.write("%d\n" % release_at)
os.replace(base + "/deadline.tmp", base + "/deadline")
addr = os.environ.get("TBE_RUNTIME_ADDR", "")


def watchdog_pid(pid):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            return pid if b"watchdog.py" in f.read() else None
    except OSError:
        return None


pid = None
try:
    with open(base + "/pid") as f:
        pid = watchdog_pid(int(f.read()))
except (OSError, ValueError):
    pass
if pid is None and addr:
    with open(base + "/watchdog.py", "w") as f:
        f.write(WATCHDOG)
    with open(base + "/out.txt", "ab") as out:
        child = subprocess.Popen([sys.executable, "-I", base + "/watchdog.py", base, addr, "%d" % release_at],
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
    with open(base + "/pid", "w") as f:
        f.write("%d\n" % child.pid)
    time.sleep(2)
    pid = watchdog_pid(child.pid) if child.poll() is None else None
print("odia-job-ready")
print("watchdog %s; it releases the machine at %s" % (pid or "NOT RUNNING",
                                                      time.strftime("%H:%M:%S UTC", time.gmtime(release_at))))
print("TBE_RUNTIME_ADDR is %s" % ("set" if addr else "NOT SET"))
print("cpus %d, usable %d" % (os.cpu_count() or 0, len(os.sched_getaffinity(0))))
EOF
cat >"$TMPD/join.py" <<'EOF'
import glob, hashlib, os
parts = sorted(glob.glob("/content/odia/parts/upload.tar.part*"))
digest = hashlib.sha256()
with open("/content/odia/upload.tar", "wb") as out:
    for p in parts:
        with open(p, "rb") as f:
            data = f.read()
        out.write(data)
        digest.update(data)
        os.remove(p)
print("parts", len(parts))
print("sha256", digest.hexdigest())
EOF
cat >"$TMPD/release.py" <<'EOF'
import os, time
base = "/content/odia/watchdog"
with open(base + "/deadline.tmp", "w") as f:
    f.write("%d\n" % time.time())
os.replace(base + "/deadline.tmp", base + "/deadline")
try:
    with open(base + "/log.txt") as f:
        print(f.read().rstrip())
except OSError as e:
    print("no watchdog log:", e)
print("odia-release-requested")
EOF
cat >"$TMPD/prefetch.py" <<'EOF2'
import os, subprocess, sys, time

FETCHER = r'''
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

base = Path(sys.argv[1])
sys.path.insert(0, str(base))
import colab_infer as ci


def log(message):
    with open(base / "log.txt", "a") as f:
        f.write(time.strftime("%H:%M:%S UTC ", time.gmtime()) + message + "\n")


def get(f):
    name = f["url"].rsplit("/", 1)[-1]
    t0 = time.time()
    try:
        ci.download(f["url"], base / (name + ".tmp"), int(f["size"]), f["sha256"])
        os.replace(base / (name + ".tmp"), base / name)
        (base / (name + ".ok.tmp")).write_text(f["sha256"] + "\n")
        os.replace(base / (name + ".ok.tmp"), base / (name + ".ok"))
        log("%s: %d bytes, sha256 checked, in %.0f s" % (name, int(f["size"]), time.time() - t0))
    except BaseException as e:  # also SystemExit (a wrong sha256): colab_train.py then fetches the file itself
        log("%s: FAILED after %.0f s: %r" % (name, time.time() - t0, e))


spec = json.loads((base / "spring.json").read_text(encoding="utf-8"))
log("fetcher %d started" % os.getpid())
with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(get, spec["train"] + spec["validation"]))
log("fetcher done")
'''

base = "/content/odia/prefetch"
with open(base + "/fetch_spring.py", "w") as f:
    f.write(FETCHER)
with open(base + "/out.txt", "ab") as out:
    child = subprocess.Popen([sys.executable, "-I", base + "/fetch_spring.py", base], stdin=subprocess.DEVNULL,
                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
with open(base + "/pid", "w") as f:
    f.write("%d\n" % child.pid)
time.sleep(2)
print("odia-prefetch %d" % child.pid if child.poll() is None else "odia-prefetch ended at once")
EOF2
printf 'print("odia-job-idle")\n' >"$TMPD/idle.py"
cell() {  # cell FILE SECONDS [NAME=VALUE...]: runs FILE in the machine's kernel; its output is also in $TMPD/cell.out
  local file=$1 secs=$2 e envs=()
  shift 2
  for e in "$@"; do envs+=(--env "$e"); done
  bg "$TMPD/cell.out" timeout -k 30 "$secs" colab exec -s "$S" --timeout 0 "${envs[@]}" -f "$file"
  local rc=$?
  show "$TMPD/cell.out"
  return "$rc"
}
put() { bg - timeout -k 30 600 colab upload -s "$S" "$1" "$2" || bg - timeout -k 30 600 colab upload -s "$S" "$1" "$2"; }
# the first exec on a new machine can lose its connection and hang (issue #285): try twice. A second run of the cell
# finds the watchdog of the first one and only moves its time.
ready() { cell "$TMPD/ready.py" 180 "ODIA_RELEASE_IN_S=$((HARD - 30 - $(date +%s)))"; }
{ ready || ready; } && grep -q '^odia-job-ready' "$TMPD/cell.out" || { say "the machine does not answer"; exit 1; }
if grep -q '^watchdog [0-9]' "$TMPD/cell.out"; then
  WATCHDOG=1
  say "the watchdog on the machine releases it at $(hm $((HARD - 30))) if nothing else has by then"
else
  say "WARNING: no watchdog on the machine (see above): only this script's timer and colab_train.py's own limit" \
    "keep to the time limit"
fi
# The SPRING-INX parquet files come from Hugging Face to the machine: a process there starts fetching them now, while
# the bundle goes up, and colab_train.py takes the files it has checked (and fetches any other itself).
if tar -xOf "$TAR" spring.json >"$TMPD/spring.json" 2>/dev/null && [ -s "$TMPD/spring.json" ] &&
  tar -xOf "$TAR" code/colab_infer.py >"$TMPD/colab_infer.py" 2>/dev/null && [ -s "$TMPD/colab_infer.py" ] &&
  put "$TMPD/spring.json" /content/odia/prefetch/spring.json &&
  put "$TMPD/colab_infer.py" /content/odia/prefetch/colab_infer.py &&
  cell "$TMPD/prefetch.py" 120 && grep -q '^odia-prefetch [0-9]' "$TMPD/cell.out"; then
  say "the machine fetches the SPRING-INX files while the bundle goes up"
else
  say "the SPRING-INX files are fetched after the upload (no early fetch)"
fi
rm -f "$PARTS"[0-9]*
split -b 16M -d -a 3 "$TAR" "$PARTS" || { say "split failed"; exit 1; }
n=0
for p in "$PARTS"[0-9]*; do
  put "$p" "/content/odia/parts/${p##*/}" || { say "upload of $p failed"; exit 1; }
  n=$((n + 1))
done
rm -f "$PARTS"[0-9]*
cell "$TMPD/join.py" 600 || { say "joining the parts on the machine failed"; exit 1; }
got_n=$(sed -n 's/^parts \([0-9][0-9]*\)$/\1/p' "$TMPD/cell.out" | tail -n 1)
got_sha=$(sed -n 's/^sha256 \([0-9a-f]\{64\}\)$/\1/p' "$TMPD/cell.out" | tail -n 1)
if [ "$got_n" != "$n" ] || [ "$got_sha" != "$SHA" ]; then
  say "upload.tar on the machine has $got_n parts and sha256 '$got_sha', not $n and $SHA"
  exit 1
fi
put "$CONFIG" /content/odia/infer_config.json || { say "upload of $CONFIG failed"; exit 1; }
if [ "$HAS_KATHBATH" -eq 1 ]; then
  [ -s data/subsets/kathbath-odia-test/manifest.csv ] || { say "missing data/subsets/kathbath-odia-test/manifest.csv"; exit 1; }
  "$UV_PROJECT_ENVIRONMENT/bin/python" -c '
import csv, hashlib, json, sys
from odia_asr.normalize import normalize
with open(sys.argv[1], encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
spks = sorted({r["client_id"] for r in rows if r.get("client_id")})
hashes = sorted({hashlib.sha256(normalize(r["sentence"]).encode("utf-8")).hexdigest()
                 for r in rows if normalize(r["sentence"])})
out = {"test_clips": len(rows), "test_speakers": spks, "test_norm_sha256": hashes}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
' data/subsets/kathbath-odia-test/manifest.csv "$TMPD/kathbath_test_guard.json" ||
    { say "failed to build kathbath_test_guard.json"; exit 1; }
  put "$TMPD/kathbath_test_guard.json" /content/odia/kathbath_test_guard.json ||
    { say "upload of kathbath_test_guard.json failed"; exit 1; }
  say "uploaded kathbath_test_guard.json (test-unknown speaker and reference hashes)"
fi
say "uploaded $TAR in $n part(s), sha256 checked, and $CONFIG"

# 3. The rate again (colab usage can take a while to count a new machine), then the run. colab exec also ends while the
# run goes on (a dropped connection, 30 min without output); then a cell queued behind the run's cell tells when the
# run has ended. ODIA_MAX_SECONDS makes colab_train.py plan to end by PROC_END and end its own kernel 2 minutes later.
if usage_now "$TMPD/usage.run"; then
  say "usage rate $urate units/h for all machines of the account, $rate_before before this job: this $GPU machine" \
    "about $(machine_rate) units/h (table $RATE); balance $bal"
  hard_was=$HARD
  shorten_for_balance
  # The watchdog still has the old time. The kernel is idle: the first cell runs again and only moves that time.
  if [ "$HARD" -ne "$hard_was" ] && [ "$WATCHDOG" -eq 1 ]; then
    if { ready || ready; } && grep -q '^watchdog [0-9]' "$TMPD/cell.out"; then
      say "the watchdog on the machine now releases it at $(hm $((HARD - 30)))"
    else
      say "could not move the watchdog's time to $(hm $((HARD - 30))): ending the job"
      exit 1
    fi
  fi
fi
if [ -n "$CFG_RESERVE" ]; then
  RESERVE=$CFG_RESERVE
elif [ "$LIMIT" -le 30 ]; then
  RESERVE=$((SELF_RELEASE == 1 ? 7 : 5))
else
  RESERVE=15
fi
now=$(date +%s)
PROC_END=$((HARD - RESERVE * 60))
KILL_AT=$((PROC_END + 120))
if [ $((PROC_END - now)) -lt 300 ]; then
  say "less than 5 minutes are left for colab_train.py before the time limit: not starting it"
  exit 1
fi
say "running scripts/colab_train.py: it plans to end by $(hm "$PROC_END"), $RESERVE min before the time limit" \
  "($(hm "$HARD")), and ends itself at $(hm "$KILL_AT")"
mkdir -p "$TMPD/copier" || exit 1
copier &
COPIER_PID=$!
bg - timeout -k 30 $((KILL_AT + 60 - now)) colab exec -s "$S" --timeout 1800 \
  --env ODIA_INFER_CONFIG=/content/odia/infer_config.json --env ODIA_MAX_SECONDS=$((PROC_END - now + 120)) \
  -f scripts/colab_train.py
rc=$?
finished=0
if [ "$rc" -eq 0 ]; then
  finished=1
else
  say "colab exec ended with exit code $rc: waiting for colab_train.py to end"
  while :; do  # until colab_train.py has surely ended itself: a network outage can last a while
    left=$((KILL_AT + 60 - $(date +%s)))
    [ "$left" -ge 60 ] || break
    if cell "$TMPD/idle.py" "$left" && grep -q '^odia-job-idle' "$TMPD/cell.out"; then
      finished=1
      break
    fi
    # Not on "To authorize colab-cli": after the first hour the CLI also asks to sign in when the network is down
    if grep -qE "appears to be lost|Session '[^']*' not found" "$TMPD/cell.out"; then
      say "the colab CLI has lost the machine: not waiting any longer"
      break
    fi
    bg - sleep 20
  done
fi
stop_helper "$COPIER_PID"
COPIER_PID=''

# 4. Downloads. Success is judged from log.txt, because colab exec's exit code also covers a lost connection.
# fetch FILE: downloads $OUT/FILE into $DL, trying three times. Returns 1 if it failed, 2 if the other files are not
# worth trying either: FILE or the session is not there, the machine never answered, or the time limit is near.
fetch() {
  local try r hung=0 left
  for try in 1 2 3; do
    left=$((HARD - 120 - $(date +%s)))
    if [ "$left" -lt 30 ]; then
      say "too close to the time limit to download $1"
      return 2
    fi
    rm -f "$DL/$1"
    bg "$TMPD/dl.out" timeout -k 30 $((left < 600 ? left : 600)) colab download -s "$S" "$OUT/$1" "$DL/$1"
    r=$?
    if [ "$r" -eq 0 ] && [ -s "$DL/$1" ]; then return 0; fi
    show "$TMPD/dl.out"
    if grep -qE "File or directory not found|Session '[^']*' not found" "$TMPD/dl.out"; then
      say "$1 or the session is not there"
      return 2
    fi
    [ "$r" -ne 124 ] && [ "$r" -ne 137 ] || hung=$((hung + 1))
    [ "$try" -eq 3 ] || bg - sleep 10
  done
  say "download of $1 failed"
  [ "$hung" -lt 3 ] || return 2
  return 1
}
# fetch_checked SHA256 FILE: fetch, then the sha256 that outputs.sha256 lists; moves FILE into $R
fetch_checked() {
  local try r
  for try in 1 2; do
    fetch "$2"
    r=$?
    [ "$r" -eq 0 ] || return "$r"
    if [ "$(sha256sum <"$DL/$2" | cut -c 1-64)" = "$1" ]; then
      mv -f "$DL/$2" "$R/$2" && return 0
      return 1
    fi
    say "$2: its sha256 is not the one outputs.sha256 lists"
  done
  return 1
}
mkdir -p "$DL" || exit 1
ok=1
for f in log.txt run_info.json predictions.csv outputs.sha256; do
  fetch "$f"
  r=$?
  [ "$r" -eq 0 ] || ok=0
  [ "$r" -ne 2 ] || break
done
for f in log.txt run_info.json; do
  [ ! -f "$DL/$f" ] || mv -f "$DL/$f" "$R/$f"
done
if [ -s "$DL/outputs.sha256" ]; then
  mv -f "$DL/outputs.sha256" "$R/outputs.sha256"
  if grep -qvE '^[0-9a-f]{64}  [A-Za-z0-9][A-Za-z0-9._-]*$' "$R/outputs.sha256"; then
    say "outputs.sha256 has a line that is not 'sha256  name': not downloading the files it lists"
    ok=0
  else
    listed=0
    checked=0
    while read -r sha name; do
      listed=$((listed + 1))
      fetch_checked "$sha" "$name"
      r=$?
      if [ "$r" -eq 0 ]; then
        checked=$((checked + 1))
      else
        ok=0
        [ "$r" -ne 2 ] || break
      fi
    done <"$R/outputs.sha256"
    say "downloaded $checked of the $(wc -l <"$R/outputs.sha256") files that outputs.sha256 lists, sha256 checked"
  fi
fi
done_ok=0
if [ "$ok" -eq 1 ] && grep -q 'all done; outputs in' "$R/log.txt" 2>/dev/null; then done_ok=1; fi
if [ -f "$DL/predictions.csv" ]; then
  if [ "$done_ok" -eq 1 ]; then
    mv -f "$DL/predictions.csv" "$R/predictions.csv"
  else
    mv -f "$DL/predictions.csv" "$R/predictions.partial.csv"
  fi
fi
# A run that did not finish may have made a snapshot since the copier's last copy: copy it while there is time.
if [ "$done_ok" -eq 0 ] && [ $((HARD - 120 - $(date +%s))) -ge 300 ]; then
  say "the run did not finish: copying its last snapshot unless results/$RUN/snapshot has it"
  copy_snapshot "$TMPD/copier"
fi

# 5. The self-release test: the watchdog, told to release the machine now, must make it leave colab sessions.
if [ "$SELF_RELEASE" -eq 1 ]; then
  polls=$(((HARD - 100 - $(date +%s)) / 15))
  [ "$polls" -le 16 ] || polls=16
  if [ "$polls" -lt 4 ]; then
    say "SELF-RELEASE NOT TESTED: too close to the time limit"
  elif cell "$TMPD/release.py" 120 && grep -q '^odia-release-requested' "$TMPD/cell.out"; then
    t_req=$(date +%s)
    gone=0
    for i in $(seq 1 "$polls"); do
      bg - sleep 15
      if bg "$TMPD/sessions.rel" timeout -k 30 120 colab sessions &&
        ! awk -v e="$EP" '/ \| Hardware: / && $2 == e { f = 1 } END { exit !f }' "$TMPD/sessions.rel"; then
        gone=1
        break
      fi
    done
    show "$TMPD/sessions.rel"
    if [ "$gone" -eq 1 ]; then
      say "SELF-RELEASE WORKED: $EP left colab sessions $(($(date +%s) - t_req)) s after the watchdog was told," \
        "with no colab stop"
    else
      say "SELF-RELEASE DID NOT WORK: $EP is still in colab sessions $(($(date +%s) - t_req)) s after the watchdog" \
        "was told"
    fi
  else
    say "SELF-RELEASE NOT TESTED: the cell that moves the watchdog's time did not run"
  fi
fi

if [ "$done_ok" -eq 1 ]; then
  say "done: outputs in $R"
  exit 0
fi
if [ "$finished" -eq 0 ] && [ "$(date +%s)" -ge "$KILL_AT" ]; then
  rc=124
elif [ "$rc" -eq 0 ]; then
  rc=1
fi
say "colab_train.py failed or did not finish (exit code $rc): what was downloaded is in $R. Job log: $LOG"
exit "$rc"
