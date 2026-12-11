#!/usr/bin/env bash
# Scores kept training snapshots on one Colab GPU machine with scripts/colab_snapshot_eval.py: the dev set as the training
# run's own dev checks did, and the test sets as its test phase would have. Run it in WSL Ubuntu as the normal user:
#   bash -l scripts/colab_snapshot_eval_job.sh SNAPDIR STEPS GPUS SESSION OUTDIR [MAX_MINUTES]
#   bash -l scripts/colab_snapshot_eval_job.sh results/b1-kept-snapshots 7578,6477,5411,4345,3243 L4,T4 odia-b1eval \
#     results/b1-snapshot-scores
# SNAPDIR/step-N holds the snapshot of step N as colab_train_job.sh copied it (snapshot-00000N.tar.partNNN, 16 MiB each,
# and snapshot.sha256); the parts go up as they are and the machine checks each against that list. First
# data/subsets/b1-snapshot-eval/upload.tar (scripts/snapshot_eval.py pack) goes up, and the machine prepares the test
# sets and the dev set from it while the first snapshot goes up. Then, for each step in the order given: its cell runs
# while the next snapshot goes up; its outputs come down to OUTDIR/step-N (each file sha256 checked against the list
# the machine wrote) and scripts/snapshot_eval.py check must pass before the next step starts; then scripts/score.py
# scores its test predictions into OUTDIR/step-N/scores/SUBSET. A step whose OUTDIR/step-N already passes the check is
# skipped, and the other steps are then scored on the GPU type that the steps already in OUTDIR were scored on, whatever
# STEPS list scored them (the dev set's precision and batch size depend on it). A cell that left nothing on the machine
# (colab exec failed before the kernel had it) is sent once more. Nothing is written in SNAPDIR. Everything this script
# prints also goes to OUTDIR/job.log, with the runtime's access token blanked out of failed transfers.
# GPUS: the GPU types to try, in order (T4, L4, G4, A100), each with at most ODIA_TRIES (default 2) colab new attempts;
# the machines are named SESSION-1, SESSION-2, ... Time limit from the machine's assignment: 420 min on an L4, 720 on a
# T4, 300 on a G4 or an A100. MAX_MINUTES (5 to 960) can only shorten it, and so can the balance: as in
# colab_train_job.sh, a watchdog on the machine releases it 30 s before the limit, a timer here ends the job 90 s
# before it, the balance is checked about every 10 minutes and below ODIA_MIN_BALANCE (default 50) the job ends. A step
# starts only if the time left covers it (the slowest step so far, or 75 min on an L4, 150 on a T4 and 45 on a G4 or an
# A100 for the first, plus a fifth), with 10 minutes kept for the end; a GPU type whose limit is too short for the first
# step is not tried. The next snapshot's upload stops when it could no longer be scored in time. The EXIT trap stops the
# machine.
# Exit code: 0 every step scored and checked; 1 failed or not every step fitted in the time (what came down is kept);
# 2 bad arguments; 3 a machine from this job may still be running: run colab sessions now; 128+N ended by signal N.
set -uo pipefail
trap '' PIPE  # a closed console must not kill the job: the EXIT trap has to stop the machine

usage() { awk 'NR > 1 && /^#/ { print; next } NR > 1 { exit }' "$0" >&2; exit 2; }
[ $# -ge 5 ] && [ $# -le 6 ] || usage
SNAPDIR=${1%/}
STEPS=$2
GPUS=$3
SBASE=$4
OUTREL=${5%/}
MAX_MINUTES=${6:-}
rate_of() {  # compute units per hour, as in colab_train_job.sh (an L4 cost 2.73 in December 2026)
  case $1 in
    T4) echo 1.4 ;;
    L4) echo 2.8 ;;
    G4) echo 10.0 ;;
    A100) echo 6.7 ;;
    *) return 1 ;;
  esac
}
limit_of() {  # minutes from the assignment of the machine
  case $1 in
    T4) echo 720 ;;
    L4) echo 420 ;;
    G4 | A100) echo 300 ;;
    *) return 1 ;;
  esac
}
first_step_min() {  # the time the first step is assumed to need
  case $1 in
    T4) echo 150 ;;
    L4) echo 75 ;;
    *) echo 45 ;;
  esac
}
[[ $SNAPDIR =~ ^[A-Za-z0-9][A-Za-z0-9._/-]*$ ]] || { echo "SNAPDIR must be a relative path, not $SNAPDIR" >&2; exit 2; }
[[ $OUTREL =~ ^results/[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "OUTDIR must be results/NAME, not $OUTREL" >&2; exit 2; }
[[ $STEPS =~ ^[1-9][0-9]{0,5}(,[1-9][0-9]{0,5})*$ ]] || { echo "STEPS must be step numbers such as 7578,6477" >&2; exit 2; }
IFS=, read -r -a STEP_LIST <<<"$STEPS"
if [ "$(printf '%s\n' "${STEP_LIST[@]}" | sort -u | wc -l)" -ne "${#STEP_LIST[@]}" ]; then
  echo "STEPS lists a step twice: $STEPS" >&2
  exit 2
fi
if ! [[ $SBASE =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,35}$ ]]; then
  echo "SESSION must be at most 36 letters, digits, - and _, not $SBASE" >&2
  exit 2
fi
IFS=, read -r -a GPU_LIST <<<"$GPUS"
[ "${#GPU_LIST[@]}" -ge 1 ] || { echo "GPUS must be a comma-separated list of T4, L4, G4 and A100, not $GPUS" >&2; exit 2; }
for g in "${GPU_LIST[@]}"; do
  rate_of "$g" >/dev/null || { echo "GPUS must be a comma-separated list of T4, L4, G4 and A100, not $GPUS" >&2; exit 2; }
done
if [ -n "$MAX_MINUTES" ] && { ! [[ $MAX_MINUTES =~ ^[1-9][0-9]{0,2}$ ]] || [ "$MAX_MINUTES" -lt 5 ] ||
  [ "$MAX_MINUTES" -gt 960 ]; }; then
  echo "MAX_MINUTES must be a whole number from 5 to 960, not $MAX_MINUTES" >&2
  exit 2
fi
TRIES=${ODIA_TRIES:-2}
[[ $TRIES =~ ^[1-5]$ ]] || { echo "ODIA_TRIES must be a whole number from 1 to 5, not $TRIES" >&2; exit 2; }
FLOOR=${ODIA_MIN_BALANCE:-50}
if ! [[ $FLOOR =~ ^[0-9]{1,4}([.][0-9]{1,2})?$ ]]; then
  echo "ODIA_MIN_BALANCE must be a number of compute units such as 50 or 20.5, not $FLOOR" >&2
  exit 2
fi
LABEL=${ODIA_SNAP_LABEL:-indicwhisper-odia-b1}
[[ $LABEL =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "ODIA_SNAP_LABEL must be a plain name, not $LABEL" >&2; exit 2; }
MIX_WEIGHTS=${ODIA_MIX_WEIGHTS:-}
MIX_LIST=()
if [ -n "$MIX_WEIGHTS" ]; then
  if ! [[ $MIX_WEIGHTS =~ ^(100|[1-9][0-9]?)(,(100|[1-9][0-9]?))*$ ]]; then
    echo "ODIA_MIX_WEIGHTS must be a comma-separated list of percentages (1-100), not $MIX_WEIGHTS" >&2
    exit 2
  fi
  IFS=, read -r -a MIX_LIST <<<"$MIX_WEIGHTS"
  if [ "$(printf '%s\n' "${MIX_LIST[@]}" | sort -u | wc -l)" -ne "${#MIX_LIST[@]}" ]; then
    echo "ODIA_MIX_WEIGHTS lists a weight twice: $MIX_WEIGHTS" >&2
    exit 2
  fi
  if [[ ,$MIX_WEIGHTS, != *,100,* ]]; then
    echo "ODIA_MIX_WEIGHTS must include 100 (run B itself): $MIX_WEIGHTS" >&2
    exit 2
  fi
  if [ "${#STEP_LIST[@]}" -ne 1 ]; then
    echo "ODIA_MIX_WEIGHTS requires exactly one step in STEPS, not $STEPS" >&2
    exit 2
  fi
fi

cd "$(dirname "$0")/.." || exit 1
# REQUEST_TIMEOUT is read by the CLI's kernel client (workaround for issue #285); COLAB_CLI_* are set for colab new below
export PATH="$HOME/.local/bin:$PATH" UV_PROJECT_ENVIRONMENT="$HOME/.venvs/odia-asr" PYTHONUNBUFFERED=1 REQUEST_TIMEOUT=60

EVAL_DIR=data/subsets/b1-snapshot-eval
TAR=$EVAL_DIR/upload.tar
PARTS=$EVAL_DIR/upload.tar.part
[ -s "$TAR" ] && [ -s "$EVAL_DIR/dev.csv" ] && [ -s "$EVAL_DIR/tests.txt" ] ||
  { echo "missing $EVAL_DIR/upload.tar, dev.csv or tests.txt: run scripts/snapshot_eval.py pack first" >&2; exit 1; }
mapfile -t TESTS <"$EVAL_DIR/tests.txt"
for st in "${STEP_LIST[@]}"; do
  d="$SNAPDIR/step-$st"
  [ -s "$d/snapshot.sha256" ] || { echo "missing $d/snapshot.sha256" >&2; exit 1; }
  if grep -qvE "^[0-9a-f]{64}  snapshot-$(printf %06d "$st")\\.tar\\.part[0-9]{3}\$" "$d/snapshot.sha256"; then
    echo "$d/snapshot.sha256 has a line that is not a part of snapshot-$(printf %06d "$st").tar" >&2
    exit 1
  fi
  while read -r _sha name; do
    [ -s "$d/$name" ] || { echo "missing $d/$name" >&2; exit 1; }
  done <"$d/snapshot.sha256"
done

R=$OUTREL
mkdir -p "$R" "$HOME/.cache" || exit 1
exec 9>"$HOME/.cache/odia-asr-colab-job.lock" || exit 1
flock -n 9 || { echo "another Colab job script is running: wait until it ends" >&2; exit 1; }
LOG="$R/job.log"
TMPD=$(mktemp -d -p /dev/shm 2>/dev/null || mktemp -d) || exit 1
MAIN_PID=$$
phase=pre   # pre: no machine asked for; new: colab new started; up: colab new succeeded
asked=0
S=''
GPU=''
RATE=''
LIMIT=''
HARD=''
T_ASSIGN=''
EP=''
CHILD=''
balance_start=''
assigned_before=''
rate_before=0
bal=''
urate=''
TEE_PID=''
RUNNER_PID=''
MONITOR_PID=''
REAPER_PID=''
WATCHDOG=0
PROC_END=''
KILL_AT=''
NOT_RUN=0

alive() { [ -n "$TEE_PID" ] && kill -0 "$TEE_PID" 2>/dev/null; }
say() {
  local line
  line="$(date +%H:%M:%S) $*"
  if alive; then printf '%s\n' "$line"; else printf '%s\n' "$line" >>"$LOG"; fi
}
# the colab CLI's message for a failed request has the URL, with the runtime's access token in it
hide_token() { sed 's/colab-runtime-proxy-token=[^[:space:]&]*/colab-runtime-proxy-token=(hidden)/g' "$1"; }
show() { if alive; then hide_token "$1"; else hide_token "$1" >>"$LOG"; fi; }
# early MESSAGE: a message from before the log's tee starts, to the console and to the log
early() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }
hm() { date -d "@$1" +%H:%M:%S; }
# bg OUT COMMAND...: as in colab_train_job.sh (- console, FILE, +FILE to add to FILE); waits, so signals act at once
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
  if [ -n "$CHILD" ]; then
    kill -TERM "$CHILD" 2>/dev/null
    wait "$CHILD" 2>/dev/null
  fi
  exit $((128 + $1))
}
child_exit() {  # TERM in a helper process (timer, runner, monitor): end its colab call too, then the helper
  trap '' TERM
  [ -z "$CHILD" ] || kill -TERM "$CHILD" 2>/dev/null
  exit 0
}
usage_value() { sed -n "s/^$1: \\([0-9.][0-9.]*\\).*/\\1/p" "$2" 2>/dev/null | tail -n 1; }
usage_now() {
  bg "$1" timeout -k 30 300 colab usage || return 1
  bal=$(usage_value 'Current balance' "$1")
  urate=$(usage_value 'Usage rate' "$1")
  [ -n "$urate" ] || urate=0
  [ -n "$bal" ]
}
set_hard() {
  HARD=$1
  printf '%s\n' "$HARD" >"$TMPD/hard.tmp" && mv -f "$TMPD/hard.tmp" "$TMPD/hard"
}
job_sessions() {  # as in colab_train_job.sh
  if [ -n "$EP" ]; then
    awk -v e="$EP" '/ \| Hardware: / && $2 == e { print $2 }' "$1"
  elif [ "$phase" = up ]; then
    awk -v n="[$S]" '/ \| Hardware: / && $1 == n { print $2 }' "$1"
  else
    awk -v g="$GPU" 'FILENAME == ARGV[1] { old[$1] = 1; next }
      / \| Hardware: / && $5 == g && !($2 in old) { print $2 }' "$TMPD/before.endpoints" "$1"
  fi
}
read_ep() {
  local try
  for try in 1 2 3; do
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
stop_machine() {  # as in colab_train_job.sh: 0 once the session list shows no machine of this job
  local try tries targets t polls=1 quiet=0 found=0
  if [ "$phase" = up ]; then
    [ -n "$EP" ] || read_ep
    say "stopping $S (${EP:-endpoint unknown})"
    bg "$TMPD/stop.out" timeout -k 30 400 colab stop -s "$S"
    show "$TMPD/stop.out"
  elif ! grep -qE 'Backend rejected accelerator|Allocation refused' "$TMPD/new.out" 2>/dev/null; then
    polls=10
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
report_usage() {  # as in colab_train_job.sh: 1 if more machines are assigned than before the job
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
stop_helper() {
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
  stop_helper "$RUNNER_PID"
  stop_helper "$MONITOR_PID"
  stop_helper "$REAPER_PID"
  rm -f "$PARTS"[0-9]*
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
  rm -rf "$TMPD"
  say "exit code $status"
  exec >&- 2>&-
  local i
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

reaper() {  # as in colab_train_job.sh: 90 s before the time limit, ends this script (its EXIT trap stops the machine)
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

monitor() {  # the balance about every 10 minutes; below the floor it ends the job
  trap child_exit TERM
  trap '' HUP INT
  mkdir -p "$TMPD/monitor" || return
  while :; do
    bg - sleep 600
    if usage_now "$TMPD/monitor/usage"; then
      say "balance $bal units; usage rate $urate units/h for all machines of the account ($rate_before before this job)"
      if awk -v b="$bal" -v f="$FLOOR" 'BEGIN { exit !(b + 0 < f + 0) }'; then
        say "the balance is below $FLOOR units: ending the job"
        kill -TERM "$MAIN_PID" 2>/dev/null
        return
      fi
    fi
  done
}

# Steps still to score: a step whose OUTDIR/step-N passes the check is skipped; an incomplete one is moved aside.
step_checked() {  # step_checked STEP: 0 if OUTDIR/step-N has every file its outputs.sha256 lists and passes the check
  local d="$R/step-$1"
  [ -s "$d/outputs.sha256" ] || return 1
  (cd "$d" && sha256sum -c --quiet outputs.sha256) >/dev/null 2>&1 || return 1
  uv run python -I scripts/snapshot_eval.py check --dir "$d" --step "$1" --label "$LABEL" >/dev/null 2>&1
}
mix_dev_checked() {  # mix_dev_checked STEP WEIGHT BEAMS
  local d="$R/mix-$2-b$3"
  [ -s "$R/dev_fleurs.csv" ] && [ -s "$d/outputs.sha256" ] || return 1
  (cd "$d" && sha256sum -c --quiet outputs.sha256) >/dev/null 2>&1 || return 1
  uv run python -I scripts/snapshot_eval.py check-mix --dir "$d" --fleurs-dev "$R/dev_fleurs.csv" \
    --step "$1" --weight "$2" --beams "$3" --label "$LABEL" >/dev/null 2>&1
}
mix_test_checked() {  # mix_test_checked SUBSET FULL_LABEL
  local d="$R/test-$1"
  [ -s "$d/outputs.sha256" ] || return 1
  (cd "$d" && sha256sum -c --quiet outputs.sha256) >/dev/null 2>&1 || return 1
  uv run python -I scripts/snapshot_eval.py check-test --dir "$d" --subset "$1" --label "$2" >/dev/null 2>&1
}
TODO=()
PIN=''
if [ -n "$MIX_WEIGHTS" ]; then
  TODO=("${STEP_LIST[@]}")
  for d in "$R"/mix-*-b*; do
    [ -s "$d/outputs.sha256" ] && [ -s "$d/run_info.json" ] || continue
    (cd "$d" && sha256sum -c --quiet outputs.sha256) >/dev/null 2>&1 || continue
    dev=$(uv run python -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["machine"]["device"])' \
      "$d/run_info.json" 2>/dev/null) || continue
    case $dev in
      *T4*) g=T4 ;;
      *L4*) g=L4 ;;
      *A100*) g=A100 ;;
      *"RTX PRO 6000"*) g=G4 ;;
      *) early "$d was scored on '$dev', an unknown GPU: use a new OUTDIR" >&2; exit 1 ;;
    esac
    if [ -n "$PIN" ] && [ "$g" != "$PIN" ]; then
      early "$R holds mixes scored on a $PIN and on a $g: use a new OUTDIR" >&2
      exit 1
    fi
    PIN=$g
  done
else
  for st in "${STEP_LIST[@]}"; do
    if step_checked "$st"; then
      early "step $st: already scored and checked in $R/step-$st: skipped"
      continue
    fi
    if [ -e "$R/step-$st" ]; then
      mkdir -p "$R/earlier" && mv "$R/step-$st" "$R/earlier/step-$st-$(date +%Y%m%d-%H%M%S)" || exit 1
    fi
    TODO+=("$st")
  done
  [ "${#TODO[@]}" -gt 0 ] || { early "every step is scored already"; exit 0; }
  # The dev set's precision and batch size depend on the GPU type, and the dev WERs of all steps choose the snapshot:
  # when steps scored by an earlier run are kept in OUTDIR, the rest are scored on the same GPU type.
  for d in "$R"/step-*; do  # every step kept in OUTDIR, also one that a run with another STEPS list scored
    st=${d##*/step-}
    [[ $st =~ ^[1-9][0-9]*$ ]] && step_checked "$st" || continue  # a step folder that fails the check holds no kept scores
    dev=$(uv run python -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["machine"]["device"])' \
      "$R/step-$st/run_info.json" 2>/dev/null) ||
      { early "cannot read the GPU of step $st from its run_info.json" >&2; exit 1; }
    case $dev in
      *T4*) g=T4 ;;
      *L4*) g=L4 ;;
      *A100*) g=A100 ;;
      *"RTX PRO 6000"*) g=G4 ;;  # Colab's G4: NVIDIA RTX PRO 6000 Blackwell Server Edition
      *) early "step $st was scored on a '$dev', a GPU this script does not know: score every step again into a new" \
           "OUTDIR" >&2; exit 1 ;;
    esac
    if [ -n "$PIN" ] && [ "$g" != "$PIN" ]; then
      early "$R holds steps scored on a $PIN and on a $g: score every step again into a new OUTDIR" >&2
      exit 1
    fi
    PIN=$g
  done
fi
if [ -n "$PIN" ]; then
  [[ ,$GPUS, == *,"$PIN",* ]] ||
    { early "the steps already in $R were scored on a $PIN: GPUS must include $PIN" >&2; exit 2; }
  GPU_LIST=("$PIN")
  GPUS=$PIN
  early "the steps already in $R were scored on a $PIN: the others are scored on a $PIN too"
fi
# A step starts only if the time left covers it (5. below): the first is given first_step_min plus a fifth, and RESERVE
# minutes stay for the end. A GPU type whose time limit is not longer than that can never score a step: it is not tried.
RESERVE=10  # minutes for the last downloads and the stop
FIT=()
for g in "${GPU_LIST[@]}"; do
  lim=$(limit_of "$g")
  if [ -n "$MAX_MINUTES" ] && [ "$MAX_MINUTES" -lt "$lim" ]; then lim=$MAX_MINUTES; fi
  first=$(($(first_step_min "$g") * 6 / 5))
  if [ $((lim - RESERVE)) -gt "$first" ]; then
    FIT+=("$g")
  else
    early "a $g gets $lim min, and the first step needs about $first plus $RESERVE for the end: $g is not tried" >&2
  fi
done
[ "${#FIT[@]}" -gt 0 ] || { early "MAX_MINUTES $MAX_MINUTES leaves no time for a step on $GPUS" >&2; exit 2; }
GPU_LIST=("${FIT[@]}")
GPUS=$(IFS=,; echo "${FIT[*]}")

exec > >(trap '' HUP INT TERM; exec tee -p -a "$LOG") 2>&1
TEE_PID=$!
say "job: steps ${TODO[*]} of $SNAPDIR (label $LABEL), GPUs $GPUS (at most $TRIES tries each), sessions $SBASE-N," \
  "outputs in $R"
SHA=$(sha256sum "$TAR" | cut -d ' ' -f 1) || { say "sha256sum failed"; exit 1; }

# 1. A machine, as in colab_train_job.sh. The balance must cover the floor plus the GPU's table rate for the time limit
# plus the account's current usage rate for the time limit.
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
    need=$(awk -v f="$FLOOR" -v r="$RATE" -v m="$LIMIT" -v o="$rate_before" 'BEGIN { printf "%.2f", f + (r + o) * m / 60 }')
    if ! awk -v b="$bal" -v n="$need" 'BEGIN { exit !(b + 0 >= n + 0) }'; then
      say "balance $bal is below $need ($FLOOR + $RATE units/h for $LIMIT min + the $rate_before units/h already in" \
        "use): not trying $GPU"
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

shorten_for_balance() {  # as in colab_train_job.sh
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

# 2. First cell: folders, and the watchdog that releases the machine at the time limit (colab_train_job.sh's).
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
for d in os.environ.get("ODIA_MKDIRS", "").split(":"):
    if d:
        os.makedirs(d, exist_ok=True)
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
print("disk free %.0f GB" % (os.statvfs("/content").f_bavail * os.statvfs("/content").f_frsize / 1e9))
EOF
cat >"$TMPD/join.py" <<'EOF'
import glob, hashlib, os
parts = sorted(glob.glob("/content/odia/snapeval/up/upload.tar.part*"))
digest = hashlib.sha256()
with open("/content/odia/snapeval/upload.tar", "wb") as out:
    for p in parts:
        with open(p, "rb") as f:
            data = f.read()
        out.write(data)
        digest.update(data)
        os.remove(p)
print("parts", len(parts))
print("sha256", digest.hexdigest())
EOF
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
put() {  # put LOCAL REMOTE [UNTIL]: colab upload, up to 12 tries of up to 10 min each (20 s apart, then 60 s); its
  # output only on failure. Stops at once when the session is gone, after three tries that hung, and when less than
  # 30 s are left before UNTIL (epoch seconds; default: 150 s before the time limit).
  local try r hung=0 left until=${3:-$((HARD - 150))}
  for try in $(seq 1 12); do
    left=$((until - $(date +%s)))
    [ "$left" -ge 30 ] || { say "no time left to upload $1"; return 1; }
    bg "$TMPD/put.out" timeout -k 30 $((left < 600 ? left : 600)) colab upload -s "$S" "$1" "$2"
    r=$?
    [ "$r" -ne 0 ] || return 0
    show "$TMPD/put.out"
    if grep -qE "Session '[^']*' not found|appears to be lost" "$TMPD/put.out"; then return 1; fi
    [ "$r" -ne 124 ] && [ "$r" -ne 137 ] || hung=$((hung + 1))
    [ "$hung" -lt 3 ] || return 1
    [ "$try" -eq 12 ] || bg - sleep $((try < 3 ? 20 : 60))
  done
  return 1
}
MKDIRS=/content/odia/snapeval/up
[ -z "$MIX_WEIGHTS" ] || MKDIRS="$MKDIRS:/content/odia/snapeval/base_iw:/content/odia/snapeval/mix_models"
for st in "${TODO[@]}"; do MKDIRS="$MKDIRS:/content/odia/snapeval/parts/step-$st"; done
ready() { cell "$TMPD/ready.py" 180 "ODIA_RELEASE_IN_S=$((HARD - 30 - $(date +%s)))" "ODIA_MKDIRS=$MKDIRS"; }
{ ready || ready; } && grep -q '^odia-job-ready' "$TMPD/cell.out" || { say "the machine does not answer"; exit 1; }
if grep -q '^watchdog [0-9]' "$TMPD/cell.out"; then
  WATCHDOG=1
  say "the watchdog on the machine releases it at $(hm $((HARD - 30))) if nothing else has by then"
else
  say "WARNING: no watchdog on the machine (see above): only this script's timer keeps to the time limit"
fi

# 3. The eval bundle in 16 MiB parts (issues #272 and #297), joined and hashed on the machine; the snapshot lists.
rm -f "$PARTS"[0-9]*
split -b 16M -d -a 3 "$TAR" "$PARTS" || { say "split failed"; exit 1; }
n=0
for p in "$PARTS"[0-9]*; do
  put "$p" "/content/odia/snapeval/up/${p##*/}" || { say "upload of $p failed"; exit 1; }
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
for st in "${TODO[@]}"; do
  put "$SNAPDIR/step-$st/snapshot.sha256" "/content/odia/snapeval/parts/step-$st/snapshot.sha256" ||
    { say "upload of $SNAPDIR/step-$st/snapshot.sha256 failed"; exit 1; }
done
say "uploaded $TAR in $n part(s), sha256 checked, and the part lists of steps ${TODO[*]}"

if usage_now "$TMPD/usage.run"; then
  say "usage rate $urate units/h for all machines of the account, $rate_before before this job: this $GPU machine" \
    "about $(machine_rate) units/h (table $RATE); balance $bal"
  hard_was=$HARD
  shorten_for_balance
  if [ "$HARD" -ne "$hard_was" ] && [ "$WATCHDOG" -eq 1 ]; then
    if { ready || ready; } && grep -q '^watchdog [0-9]' "$TMPD/cell.out"; then
      say "the watchdog on the machine now releases it at $(hm $((HARD - 30)))"
    else
      say "could not move the watchdog's time to $(hm $((HARD - 30))): ending the job"
      exit 1
    fi
  fi
fi
PROC_END=$((HARD - RESERVE * 60))
KILL_AT=$((PROC_END + 120))
monitor &
MONITOR_PID=$!

# runner NAME NAME=VALUE...: scripts/colab_snapshot_eval.py as a cell, with those values in its environment, ending its
# kernel at KILL_AT. colab exec also ends while the cell goes on (a dropped connection, 30 min without output); then
# an idle cell queued behind it tells when it has ended. Writes "ended RC" or "lost RC" to $TMPD/NAME.state.
runner() {
  trap child_exit TERM
  trap '' HUP INT
  local name=$1 e envs=() rc left state=lost now
  shift
  for e in "$@"; do envs+=(--env "$e"); done
  now=$(date +%s)
  bg - timeout -k 30 $((KILL_AT + 60 - now)) colab exec -s "$S" --timeout 1800 \
    --env ODIA_MAX_SECONDS=$((KILL_AT - now)) "${envs[@]}" -f scripts/colab_snapshot_eval.py
  rc=$?
  if [ "$rc" -eq 0 ]; then
    state=ended
  else
    say "$name: colab exec ended with exit code $rc: waiting until the cell has ended"
    while :; do
      left=$((KILL_AT + 60 - $(date +%s)))
      [ "$left" -ge 60 ] || break
      if cell "$TMPD/idle.py" "$left" && grep -q '^odia-job-idle' "$TMPD/cell.out"; then
        state=ended
        break
      fi
      if grep -qE "appears to be lost|Session '[^']*' not found" "$TMPD/cell.out"; then
        say "the colab CLI has lost the machine"
        break
      fi
      bg - sleep 20
    done
  fi
  printf '%s %s\n' "$state" "$rc" >"$TMPD/$name.state"
}
run_cell() {  # run_cell NAME NAME=VALUE...: starts runner in the background
  rm -f "$TMPD/$1.state"
  runner "$@" &
  RUNNER_PID=$!
}
wait_cell() {  # wait_cell NAME: waits for the runner; 0 if the cell ended (well or not), 1 if the machine was lost
  local state rc
  wait "$RUNNER_PID"
  RUNNER_PID=''
  read -r state rc <"$TMPD/$1.state" 2>/dev/null || state=lost
  [ "$state" = ended ]
}

# upload_parts STEP [UNTIL]: every part of the snapshot of STEP, in the order of its list; gives up (1) at UNTIL
upload_parts() {
  local st=$1 until=${2:-$((HARD - 150))} d="$SNAPDIR/step-$1" sha name n=0 total t0
  total=$(wc -l <"$d/snapshot.sha256")
  t0=$(date +%s)
  say "step $st: uploading its $total parts"
  while read -r sha name; do
    put "$d/$name" "/content/odia/snapeval/parts/step-$st/$name" "$until" ||
      { say "upload of $d/$name failed"; return 1; }
    n=$((n + 1))
    [ $((n % 20)) -ne 0 ] || say "step $st: $n of $total parts up"
  done <"$d/snapshot.sha256"
  say "step $st: all $total parts up in $((($(date +%s) - t0) / 60)) min"
}

# fetch REMOTE LOCAL: colab download, up to 15 tries of up to 10 min each (10 s apart, then 60 s: about 13 minutes of
# pauses, so that a short break in the laptop's network does not end the job). 1 failed; 2 not there, the session is
# gone, three tries hung or the time limit is near. A failed try leaves no LOCAL file.
fetch() {
  local try r hung=0 left
  for try in $(seq 1 15); do
    left=$((HARD - 120 - $(date +%s)))
    if [ "$left" -lt 30 ]; then
      say "too close to the time limit to download $1"
      return 2
    fi
    rm -f "$2"
    bg "$TMPD/dl.out" timeout -k 30 $((left < 600 ? left : 600)) colab download -s "$S" "$1" "$2"
    r=$?
    if [ "$r" -eq 0 ] && [ -s "$2" ]; then return 0; fi
    rm -f "$2"
    show "$TMPD/dl.out"
    if grep -qE "File or directory not found|Session '[^']*' not found|appears to be lost" "$TMPD/dl.out"; then
      say "$1 or the session is not there"
      return 2
    fi
    [ "$r" -ne 124 ] && [ "$r" -ne 137 ] || hung=$((hung + 1))
    if [ "$hung" -ge 3 ]; then
      say "download of $1 failed: three tries hung"
      return 2
    fi
    [ "$try" -eq 15 ] || bg - sleep $((try < 3 ? 10 : 60))
  done
  say "download of $1 failed"
  return 1
}

# fetch_step STEP: the step's outputs.sha256 and every file it lists, each sha256 checked (two tries), into
# $R/.download-N, which becomes $R/step-N only once all are there. Without a list on the machine: its log.txt and
# run_info.json, if there, for a look, into $R/failed-step-N; NOT_RUN=1 if the machine has no log.txt of the step
# either (the cell never started).
fetch_step() {
  local st=$1 dl="$R/.download-$1" rdir="/content/odia/out/snapeval/step-$1" sha name try good r line lines=()
  NOT_RUN=0
  rm -rf "$dl" && mkdir -p "$dl" || return 1
  fetch "$rdir/outputs.sha256" "$dl/outputs.sha256"
  r=$?
  if [ "$r" -ne 0 ]; then
    if [ "$r" -eq 2 ] && grep -q 'File or directory not found' "$TMPD/dl.out"; then
      fetch "$rdir/log.txt" "$dl/log.txt"
      r=$?
      if [ "$r" -eq 2 ] && grep -q 'File or directory not found' "$TMPD/dl.out"; then NOT_RUN=1; fi
      fetch "$rdir/run_info.json" "$dl/run_info.json"
    fi
    rm -f "$dl/outputs.sha256"
    rm -rf "$R/failed-step-$st" && mv "$dl" "$R/failed-step-$st"
    return 1
  fi
  if grep -qvE '^[0-9a-f]{64}  [A-Za-z0-9][A-Za-z0-9._-]*$' "$dl/outputs.sha256"; then
    say "step $st: outputs.sha256 has a line that is not 'sha256  name'"
    return 1
  fi
  # the list is read first: on a Windows drive, a folder with an open file in it cannot be renamed
  mapfile -t lines <"$dl/outputs.sha256"
  for line in "${lines[@]}"; do
    read -r sha name <<<"$line"
    good=0
    for try in 1 2; do
      fetch "$rdir/$name" "$dl/$name" || break
      if [ "$(sha256sum <"$dl/$name" | cut -c 1-64)" = "$sha" ]; then
        good=1
        break
      fi
      say "step $st: $name: its sha256 is not the one outputs.sha256 lists"
    done
    if [ "$good" -eq 0 ]; then
      rm -rf "$R/failed-step-$st" && mv "$dl" "$R/failed-step-$st"
      return 1
    fi
  done
  mv "$dl" "$R/step-$st" || return 1
  say "step $st: downloaded the $(wc -l <"$R/step-$st/outputs.sha256") files outputs.sha256 lists, sha256 checked," \
    "into $R/step-$st"
}

# score_tests STEP: scripts/score.py on each test set (not fatal: the predictions are on the laptop already)
score_tests() {
  local st=$1 subset extra out row
  for subset in "${TESTS[@]}"; do
    extra=()
    [ "$subset" != kathbath-odia-test ] || extra=(--without-digits)
    out="$R/step-$st/scores/$subset"
    mkdir -p "$out" || continue
    if bg "$out/score.out" uv run python -I scripts/score.py --manifest "data/subsets/$subset/manifest.csv" \
      --predictions "$R/step-$st/predictions-$subset.csv" --out "$out" --expect-models "$LABEL-step$st" "${extra[@]}"
    then
      row=$(grep -m 1 "^| $LABEL-step$st |" "$out/summary.md")
      say "step $st: $subset: $row"
    else
      say "step $st: scoring $subset failed: see $out/score.out"
    fi
  done
}

# 4. The prep cell runs while the first snapshot goes up.
PREP_ENVS=(ODIA_SNAP_MODE=prep)
[ -z "$MIX_WEIGHTS" ] || PREP_ENVS+=(ODIA_MIX_PREP=1)
say "prep cell: test sets and dev set on the machine, while step ${TODO[0]}'s parts go up"
run_cell prep "${PREP_ENVS[@]}"
first_up=1
upload_parts "${TODO[0]}" || first_up=0
wait_cell prep || { say "the prep cell did not end: the machine may be lost"; exit 1; }
fetch /content/odia/snapeval/prep_log.txt "$R/prep_log.txt"
fetch /content/odia/snapeval/prep.json "$R/prep.json"
if [ ! -e "$R/prep_log.txt" ] && [ ! -e "$R/prep.json" ] && grep -q 'File or directory not found' "$TMPD/dl.out"; then
  # colab exec failed before the kernel had the cell (the idle cell then finds the kernel idle at once)
  say "the machine has no prep_log.txt and no prep.json: the prep cell did not run; sending it once more"
  run_cell prep "${PREP_ENVS[@]}"
  wait_cell prep || { say "the prep cell did not end: the machine may be lost"; exit 1; }
  fetch /content/odia/snapeval/prep_log.txt "$R/prep_log.txt"
  fetch /content/odia/snapeval/prep.json "$R/prep.json"
fi
if ! grep -q '"ok": true' "$R/prep.json" 2>/dev/null; then
  say "the prep cell failed: see $R/prep_log.txt and $R/prep.json"
  exit 1
fi
if [ -n "$MIX_WEIGHTS" ]; then
  fetch /content/odia/snapeval/dev_fleurs.csv "$R/dev_fleurs.csv" || { say "download of dev_fleurs.csv failed"; exit 1; }
  if [ "$(wc -l <"$R/dev_fleurs.csv")" -ne 151 ]; then
    say "dev_fleurs.csv does not hold 150 clips (lines: $(wc -l <"$R/dev_fleurs.csv"))"
    exit 1
  fi
fi
say "prep done on the machine (details in $R/prep.json)"
if [ "$first_up" -eq 0 ]; then
  upload_parts "${TODO[0]}" || exit 1
fi

# 5. Scoring: weight-mix mode (ODIA_MIX_WEIGHTS) or normal snapshot-scoring loop.
if [ -n "$MIX_WEIGHTS" ]; then
  st=${TODO[0]}

  fetch_verified() {  # fetch_verified NAME REMOTE_SUBDIR LOCAL_SUBDIR
    local name=$1 rdir="/content/odia/out/snapeval/$2" target="$R/$3" dl="$R/.download-$1"
    local sha fname try good r line lines=()
    NOT_RUN=0
    rm -rf "$dl" && mkdir -p "$dl" || return 1
    fetch "$rdir/outputs.sha256" "$dl/outputs.sha256"
    r=$?
    if [ "$r" -ne 0 ]; then
      if [ "$r" -eq 2 ] && grep -q 'File or directory not found' "$TMPD/dl.out"; then
        fetch "$rdir/log.txt" "$dl/log.txt"
        r=$?
        if [ "$r" -eq 2 ] && grep -q 'File or directory not found' "$TMPD/dl.out"; then NOT_RUN=1; fi
        fetch "$rdir/run_info.json" "$dl/run_info.json"
      fi
      rm -f "$dl/outputs.sha256"
      rm -rf "$R/failed-$name" && mv "$dl" "$R/failed-$name"
      return 1
    fi
    if grep -qvE '^[0-9a-f]{64}  [A-Za-z0-9][A-Za-z0-9._-]*$' "$dl/outputs.sha256"; then
      say "$name: outputs.sha256 has a bad line"
      return 1
    fi
    mapfile -t lines <"$dl/outputs.sha256"
    for line in "${lines[@]}"; do
      read -r sha fname <<<"$line"
      good=0
      for try in 1 2; do
        fetch "$rdir/$fname" "$dl/$fname" || break
        if [ "$(sha256sum <"$dl/$fname" | cut -c 1-64)" = "$sha" ]; then
          good=1
          break
        fi
        say "$name: $fname: sha256 mismatch"
      done
      if [ "$good" -eq 0 ]; then
        rm -rf "$R/failed-$name" && mv "$dl" "$R/failed-$name"
        return 1
      fi
    done
    rm -rf "$target" && mv "$dl" "$target" || return 1
    say "$name: downloaded $(wc -l <"$target/outputs.sha256") files, sha256 checked, into $target"
  }

  run_verified_cell() {  # run_verified_cell NAME REMOTE_SUBDIR LOCAL_SUBDIR ENV...
    local name=$1 rsub=$2 lsub=$3 resent=0
    shift 3
    run_cell "$name" "$@"
    if ! wait_cell "$name"; then
      say "$name: the cell did not end before the time limit, or the machine is lost"
      fetch_verified "$name" "$rsub" "$lsub"
      return 1
    fi
    if ! fetch_verified "$name" "$rsub" "$lsub"; then
      if [ "$NOT_RUN" -eq 1 ] && [ $(($(date +%s) + 600)) -le "$PROC_END" ]; then
        say "$name: no log.txt on the machine: sending cell once more"
        rm -rf "$R/failed-$name"
        run_cell "$name" "$@"
        if ! wait_cell "$name"; then
          say "$name: retry cell did not end"
          fetch_verified "$name" "$rsub" "$lsub"
          return 1
        fi
        resent=1
      fi
      if [ "$resent" -eq 0 ] || ! fetch_verified "$name" "$rsub" "$lsub"; then
        say "$name: failed or outputs could not be downloaded; see $R/failed-$name"
        return 1
      fi
    fi
    return 0
  }

  download_model_parts() {  # download_model_parts WEIGHT
    local w=$1 rdir="/content/odia/out/snapeval/model-mix-$1" mdir="$R/model"
    local sha fname try good line lines=() n=0 total
    mkdir -p "$mdir" || return 1
    fetch "$rdir/export_info.json" "$mdir/export_info.json" || return 1
    fetch "$rdir/log.txt" "$mdir/log.txt"
    fetch "$rdir/model.sha256" "$mdir/model.sha256" || return 1
    if grep -qvE "^[0-9a-f]{64}  model-mix${w}\\.tar\\.part[0-9]{3}\$" "$mdir/model.sha256"; then
      say "model-mix-$w: model.sha256 has an unexpected line"
      return 1
    fi
    mapfile -t lines <"$mdir/model.sha256"
    total=${#lines[@]}
    say "model-mix-$w: downloading $total weight parts to $mdir"
    for line in "${lines[@]}"; do
      read -r sha fname <<<"$line"
      if [ -s "$mdir/$fname" ] && [ "$(sha256sum <"$mdir/$fname" | cut -c 1-64)" = "$sha" ]; then
        n=$((n + 1))
        continue
      fi
      good=0
      for try in 1 2; do
        fetch "$rdir/$fname" "$mdir/$fname.tmp" || break
        if [ "$(sha256sum <"$mdir/$fname.tmp" | cut -c 1-64)" = "$sha" ]; then
          mv -f "$mdir/$fname.tmp" "$mdir/$fname"
          good=1
          break
        fi
        rm -f "$mdir/$fname.tmp"
        say "model-mix-$w: $fname: sha256 mismatch"
      done
      if [ "$good" -eq 0 ]; then
        say "model-mix-$w: failed to download $fname"
        return 1
      fi
      n=$((n + 1))
      [ $((n % 20)) -ne 0 ] || say "model-mix-$w: $n of $total parts down"
    done
    (cd "$mdir" && sha256sum -c --quiet model.sha256) || { say "model-mix-$w: sha256sum -c failed"; return 1; }
    say "model-mix-$w: all $total parts downloaded and sha256 verified in $mdir"
  }

  # 5a. Greedy dev evaluation for each mix weight
  for w in "${MIX_LIST[@]}"; do
    if mix_dev_checked "$st" "$w" 1; then
      say "mix ${w}% (beams 1): already scored and checked in $R/mix-$w-b1: skipped"
      continue
    fi
    [ $(($(date +%s) + 300)) -le "$PROC_END" ] || { say "no time left for mix ${w}% dev"; exit 1; }
    say "mix ${w}% (beams 1): scoring 3 dev sets (cv, spring, fleurs)"
    run_verified_cell "mix-$w-b1" "mix-$w-b1" "mix-$w-b1" \
      ODIA_SNAP_MODE=mix_dev ODIA_SNAP_STEP="$st" ODIA_SNAP_LABEL="$LABEL" \
      ODIA_MIX_WEIGHT="$w" ODIA_NUM_BEAMS=1 || exit 1
    bg - uv run python -I scripts/snapshot_eval.py check-mix --dir "$R/mix-$w-b1" \
      --fleurs-dev "$R/dev_fleurs.csv" --step "$st" --weight "$w" --beams 1 --label "$LABEL" ||
      { say "mix ${w}% (beams 1): check-mix failed"; exit 1; }
  done

  CHOSEN_W=$(uv run python -I scripts/snapshot_eval.py select-mix --dir "$R" --weights "$MIX_WEIGHTS") ||
    { say "select-mix failed"; exit 1; }
  say "selected mix weight by 3-dev mean WER (tie -> higher run B): ${CHOSEN_W}%"

  # 5b. Beam search (num_beams=5) check on chosen model's 3 dev sets
  if mix_dev_checked "$st" "$CHOSEN_W" 5; then
    say "mix ${CHOSEN_W}% (beams 5): already scored and checked in $R/mix-$CHOSEN_W-b5: skipped"
  else
    [ $(($(date +%s) + 600)) -le "$PROC_END" ] || { say "no time left for beam 5 dev"; exit 1; }
    say "mix ${CHOSEN_W}% (beams 5): scoring 3 dev sets"
    run_verified_cell "mix-$CHOSEN_W-b5" "mix-$CHOSEN_W-b5" "mix-$CHOSEN_W-b5" \
      ODIA_SNAP_MODE=mix_dev ODIA_SNAP_STEP="$st" ODIA_SNAP_LABEL="$LABEL" \
      ODIA_MIX_WEIGHT="$CHOSEN_W" ODIA_NUM_BEAMS=5 || exit 1
    bg - uv run python -I scripts/snapshot_eval.py check-mix --dir "$R/mix-$CHOSEN_W-b5" \
      --fleurs-dev "$R/dev_fleurs.csv" --step "$st" --weight "$CHOSEN_W" --beams 5 --label "$LABEL" ||
      { say "mix ${CHOSEN_W}% (beams 5): check-mix failed"; exit 1; }
  fi

  CHOSEN_BEAMS=$(uv run python -I scripts/snapshot_eval.py select-beam --dir "$R" --weight "$CHOSEN_W") ||
    { say "select-beam failed"; exit 1; }
  FULL_LABEL=$(uv run python -I scripts/snapshot_eval.py mix-label --label "$LABEL" --step "$st" \
    --weight "$CHOSEN_W" --beams "$CHOSEN_BEAMS") || { say "mix-label failed"; exit 1; }
  say "selected decoding: weight=${CHOSEN_W}%, num_beams=${CHOSEN_BEAMS}, label=${FULL_LABEL} (details in $R/selection.json)"

  # 5c. Export chosen mix weights on machine (if a mix won)
  if [ "$CHOSEN_W" -lt 100 ]; then
    say "exporting chosen mix (${CHOSEN_W}% run B) to HF float16 folder and 16 MiB tar parts"
    run_cell "export-mix-$CHOSEN_W" ODIA_SNAP_MODE=mix_export ODIA_SNAP_STEP="$st" \
      ODIA_SNAP_LABEL="$LABEL" ODIA_MIX_WEIGHT="$CHOSEN_W"
    wait_cell "export-mix-$CHOSEN_W" || { say "mix_export cell did not end"; exit 1; }
    rm -f "$R/export_info.json"
    fetch "/content/odia/out/snapeval/model-mix-$CHOSEN_W/export_info.json" "$R/export_info.json"
    if [ ! -e "$R/export_info.json" ] && grep -q 'File or directory not found' "$TMPD/dl.out"; then
      say "no export_info.json on machine: sending mix_export once more"
      run_cell "export-mix-$CHOSEN_W" ODIA_SNAP_MODE=mix_export ODIA_SNAP_STEP="$st" \
        ODIA_SNAP_LABEL="$LABEL" ODIA_MIX_WEIGHT="$CHOSEN_W"
      wait_cell "export-mix-$CHOSEN_W" || { say "mix_export retry cell did not end"; exit 1; }
      fetch "/content/odia/out/snapeval/model-mix-$CHOSEN_W/export_info.json" "$R/export_info.json"
    fi
    if ! grep -q '"ok": true' "$R/export_info.json" 2>/dev/null; then
      fetch "/content/odia/out/snapeval/model-mix-$CHOSEN_W/log.txt" "$R/export_log.txt"
      say "mix_export failed: see $R/export_info.json and $R/export_log.txt"
      exit 1
    fi
    say "mix_export succeeded on machine (details in $R/export_info.json)"
  fi

  # 5d. Transcribe each test set one by one, downloading and scoring each as soon as it finishes
  for subset in "${TESTS[@]}"; do
    if mix_test_checked "$subset" "$FULL_LABEL"; then
      say "$subset: already transcribed and checked in $R/test-$subset: skipped"
    else
      [ $(($(date +%s) + 300)) -le "$PROC_END" ] || { say "no time left for test set $subset"; exit 1; }
      say "$subset: transcribing with $FULL_LABEL (num_beams=$CHOSEN_BEAMS)"
      run_verified_cell "test-$subset" "test-$subset" "test-$subset" \
        ODIA_SNAP_MODE=mix_test ODIA_SNAP_STEP="$st" ODIA_SNAP_LABEL="$LABEL" \
        ODIA_MIX_WEIGHT="$CHOSEN_W" ODIA_NUM_BEAMS="$CHOSEN_BEAMS" ODIA_TEST_SUBSET="$subset" || exit 1
      bg - uv run python -I scripts/snapshot_eval.py check-test --dir "$R/test-$subset" \
        --subset "$subset" --label "$FULL_LABEL" || { say "$subset: check-test failed"; exit 1; }
    fi
    extra=()
    [ "$subset" != kathbath-odia-test ] || extra=(--without-digits)
    sout="$R/scores/$subset"
    mkdir -p "$sout" || continue
    if bg "$sout/score.out" uv run python -I scripts/score.py \
      --manifest "data/subsets/$subset/manifest.csv" \
      --predictions "$R/test-$subset/predictions-$subset.csv" \
      --out "$sout" --expect-models "$FULL_LABEL" "${extra[@]}"
    then
      row=$(grep -m 1 "^| $FULL_LABEL |" "$sout/summary.md")
      say "$subset: scored: $row"
    else
      say "$subset: local scoring failed: see $sout/score.out"
    fi
  done

  # 5e. Download chosen mix weights with checksum verification (only if a mix won)
  if [ "$CHOSEN_W" -lt 100 ]; then
    download_model_parts "$CHOSEN_W" || exit 1
  fi
  say "done: weight-mix job finished (weight ${CHOSEN_W}%, beams ${CHOSEN_BEAMS}, label ${FULL_LABEL}); outputs in $R"
  exit 0
fi

# Normal snapshot-scoring loop (ODIA_MIX_WEIGHTS unset)
slowest=$(($(first_step_min "$GPU") * 60))
prev=''
done_n=0
for i in "${!TODO[@]}"; do
  st=${TODO[$i]}
  next=${TODO[$((i + 1))]:-}
  need=$((slowest * 6 / 5))
  if [ $(($(date +%s) + need)) -gt "$PROC_END" ]; then
    say "not enough time for step $st: about $((need / 60)) min needed, $(((PROC_END - $(date +%s)) / 60)) left;" \
      "not scored: ${TODO[*]:$i}"
    break
  fi
  t_step=$(date +%s)
  say "step $st: scoring (dev set, then ${TESTS[*]})"
  run_cell "step-$st" ODIA_SNAP_MODE=score ODIA_SNAP_STEP="$st" ODIA_SNAP_LABEL="$LABEL"
  [ -z "$prev" ] || score_tests "$prev"
  next_up=1
  # after PROC_END - need the next step could not pass its time check: the upload stops then, so that this step's
  # outputs still come down in time
  if [ -n "$next" ]; then upload_parts "$next" $((PROC_END - need)) || next_up=0; fi
  if ! wait_cell "step-$st"; then
    say "step $st: the cell did not end before the time limit, or the machine is lost"
    fetch_step "$st"
    exit 1
  fi
  if ! fetch_step "$st"; then
    resent=0
    if [ "$NOT_RUN" -eq 1 ] && [ $(($(date +%s) + need)) -le "$PROC_END" ]; then
      # no log.txt on the machine: colab exec failed before the kernel had the cell. The parts are still there.
      say "step $st: the machine has no log.txt of it: the cell did not run; sending it once more"
      rm -rf "$R/failed-step-$st"
      run_cell "step-$st" ODIA_SNAP_MODE=score ODIA_SNAP_STEP="$st" ODIA_SNAP_LABEL="$LABEL"
      if ! wait_cell "step-$st"; then
        say "step $st: the cell did not end before the time limit, or the machine is lost"
        fetch_step "$st"
        exit 1
      fi
      resent=1
    fi
    if [ "$resent" -eq 0 ] || ! fetch_step "$st"; then
      say "step $st: the cell failed or its outputs could not be downloaded and checked; what came is in" \
        "$R/failed-step-$st"
      exit 1
    fi
  fi
  if ! bg - uv run python -I scripts/snapshot_eval.py check --dir "$R/step-$st" --step "$st" --label "$LABEL"; then
    say "step $st: the check failed: not going on"
    exit 1
  fi
  took=$(($(date +%s) - t_step))
  [ "$took" -le "$slowest" ] || slowest=$took
  [ "$done_n" -gt 0 ] || slowest=$took  # from the first step on, the slowest step measured here
  done_n=$((done_n + 1))
  say "step $st: done in $((took / 60)) min ($done_n of ${#TODO[@]})"
  prev=$st
  if [ "$next_up" -eq 0 ] && [ $(($(date +%s) + slowest * 6 / 5)) -le "$PROC_END" ]; then
    upload_parts "$next" $((PROC_END - slowest * 6 / 5)) || break  # break: score_tests "$prev" still runs below
  fi
done
[ -z "$prev" ] || score_tests "$prev"
if [ "$done_n" -eq "${#TODO[@]}" ]; then
  say "done: every step scored and checked; outputs in $R"
  exit 0
fi
say "scored $done_n of ${#TODO[@]} steps; outputs in $R"
exit 1
