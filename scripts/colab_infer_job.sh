#!/usr/bin/env bash
# Runs one Colab inference job. Run it in WSL Ubuntu as the normal user (any working folder):
#   bash -l scripts/colab_infer_job.sh SUBSET CONFIG [GPU] [SESSION] [MAX_MINUTES]
#   bash -l scripts/colab_infer_job.sh cv27-test-50 configs/zero-shot-cv27-test-50.json T4 odia-eval1 30
# It starts a GPU machine (T4 by default, L4 or A100) named SESSION, uploads data/subsets/SUBSET/upload.tar (made by
# scripts/make_subset.py) in 16 MiB parts with a sha256 check, uploads CONFIG, runs scripts/colab_infer.py for at most
# MAX_MINUTES (default 60), downloads predictions.csv, run_info.json and log.txt into results/RUN/ (the config's out_dir
# must be /content/odia/out/RUN), and stops the machine. Everything it prints also goes to results/RUN/job.log.
# Files from an earlier failed run of the same RUN are first moved to results/RUN/earlier-DATE-TIME/.
# It does not start if another job holds the lock, if a session named SESSION exists, or if the balance is below 50
# plus the cost of MAX_MINUTES + 30 minutes at the GPU's hourly rate (T4 1.2, L4 2.0, A100 6.7 units).
# Its EXIT trap stops the machine whatever happens, then lists the sessions until the machine is gone. If colab new
# fails or is cut short, it watches the session list for about 5 minutes and stops any new session with the job's
# GPU; it never stops a session that was listed before the job.
# Exit code: 0 done; 1 failed (partial predictions are kept as predictions.partial.csv); 2 bad arguments; 124
# colab_infer.py did not finish in MAX_MINUTES; 128+N ended by signal N; 3 a machine from this job may still be
# running, or there are more machines than before the job: run colab sessions now.
set -uo pipefail
trap '' PIPE  # a closed console must not kill the job: the EXIT trap has to stop the machine

usage() { awk 'NR > 1 && /^#/ { print; next } NR > 1 { exit }' "$0" >&2; exit 2; }
[ $# -ge 2 ] && [ $# -le 5 ] || usage
SUBSET=$1
CONFIG=$2
GPU=${3:-T4}
S=${4:-odia-job}
MAX_MINUTES=${5:-60}
case $GPU in  # compute units per hour, rounded up from the rates measured in November 2026
  T4) RATE=1.2 ;;
  L4) RATE=2.0 ;;
  A100) RATE=6.7 ;;
  *) echo "GPU must be T4, L4 or A100, not $GPU" >&2; exit 2 ;;
esac
[[ $SUBSET =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "SUBSET must be a folder name, not $SUBSET" >&2; exit 2; }
[[ $S =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$ ]] || { echo "SESSION must be letters, digits, - and _, not $S" >&2; exit 2; }
if ! [[ $MAX_MINUTES =~ ^[1-9][0-9]{0,2}$ ]] || [ "$MAX_MINUTES" -lt 5 ] || [ "$MAX_MINUTES" -gt 720 ]; then
  echo "MAX_MINUTES must be a whole number from 5 to 720, not $MAX_MINUTES" >&2
  exit 2
fi

cd "$(dirname "$0")/.." || exit 1
# REQUEST_TIMEOUT is read by the CLI's kernel client (workaround for issue #285); COLAB_CLI_* are set for colab new below
export PATH="$HOME/.local/bin:$PATH" UV_PROJECT_ENVIRONMENT="$HOME/.venvs/odia-asr" PYTHONUNBUFFERED=1 REQUEST_TIMEOUT=60

TAR="data/subsets/$SUBSET/upload.tar"
PARTS="data/subsets/$SUBSET/upload.tar.part"
[ -s "$TAR" ] || { echo "missing $TAR: run scripts/make_subset.py first" >&2; exit 1; }
[ -f "$CONFIG" ] || { echo "missing $CONFIG" >&2; exit 1; }
size=$(stat -c %s "$TAR") || exit 1
[ "$size" -le $((1024 * 1024 * 1024)) ] || { echo "$TAR is over 1 GiB: fetch such data on the machine" >&2; exit 1; }
OUT=$(uv run python -c '
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
if cfg.get("upload_tar") != "/content/odia/upload.tar":
    sys.exit("upload_tar must be /content/odia/upload.tar")
print(cfg["out_dir"])
' "$CONFIG") || { echo "cannot use $CONFIG (see above)" >&2; exit 1; }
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
flock -n 9 || { echo "another colab_infer_job.sh is running: wait until it ends" >&2; exit 1; }
# Files from an earlier failed run of this out_dir are kept, but moved out of the way.
earlier="$R/earlier-$(date +%Y%m%d-%H%M%S)"
for f in log.txt run_info.json predictions.partial.csv; do
  [ ! -e "$R/$f" ] || { mkdir -p "$earlier" && mv "$R/$f" "$earlier/"; } || exit 1
done

LOG="$R/job.log"
TMPD=$(mktemp -d) || exit 1
phase=pre   # pre: no machine asked for; new: colab new started; up: colab new succeeded
EP=''       # this job's machine (endpoint), once known
CHILD=''
balance=''
assigned_before=''
TEE_PID=''

alive() { [ -n "$TEE_PID" ] && kill -0 "$TEE_PID" 2>/dev/null; }
say() {  # a status line, on the console and in the log (straight into the log if tee is gone)
  local line
  line="$(date +%H:%M:%S) $*"
  if alive; then printf '%s\n' "$line"; else printf '%s\n' "$line" >>"$LOG"; fi
}
show() { if alive; then cat "$1"; else cat "$1" >>"$LOG"; fi; }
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
usage_value() { sed -n "s/^$1: \\([0-9.][0-9.]*\\).*/\\1/p" "$2" 2>/dev/null | tail -n 1; }

# Endpoints in the session list $1 that belong to this job: EP once known; otherwise sessions with this job's GPU
# that were not listed before the job. Lines look like "[name] endpoint | Hardware: T4 | Shape: ... | Variant: ...".
job_sessions() {
  if [ -n "$EP" ]; then
    awk -v e="$EP" '/ \| Hardware: / && $2 == e { print $2 }' "$1"
  else
    awk -v g="$GPU" 'FILENAME == ARGV[1] { old[$1] = 1; next }
      / \| Hardware: / && $5 == g && !($2 in old) { print $2 }' "$TMPD/before.endpoints" "$1"
  fi
}

stop_machine() {  # returns 0 once the session list shows no machine of this job
  local try tries targets t polls=1 quiet=0 found=0
  if [ "$phase" = up ]; then
    say "stopping $S ($EP)"
    bg +"$LOG" timeout -k 30 400 colab stop -s "$S"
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
          bg +"$LOG" timeout -k 30 400 colab stop -s "$t"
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
  local try after balance_end
  for try in 1 2; do
    bg "$TMPD/usage.end" timeout -k 30 300 colab usage || { say "colab usage failed after the job"; return 0; }
    after=$(sed -n 's/^Active assignments: \([0-9][0-9]*\).*/\1/p' "$TMPD/usage.end")
    { [ -n "$after" ] && [ "$after" -gt "$assigned_before" ]; } || break
    bg - sleep 30
  done
  show "$TMPD/usage.end"
  balance_end=$(usage_value 'Current balance' "$TMPD/usage.end")
  if [ -n "$balance_end" ]; then
    say "balance $balance before the job, $balance_end after: $(awk -v a="$balance" -v b="$balance_end" \
      'BEGIN { printf "%.2f", a - b }') units used (account-wide)"
    if awk -v b="$balance_end" 'BEGIN { exit !(b + 0 < 50) }'; then
      say "WARNING: the balance is below 50 units: pause and tell Amit"
    fi
  fi
  if [ -n "$after" ] && [ "$after" -gt "$assigned_before" ]; then
    say "WARNING: $after machines assigned now, $assigned_before before the job"
    return 1
  fi
  return 0
}

finish() {
  local status=$?
  trap '' HUP INT TERM
  if [ "$phase" != pre ]; then
    if stop_machine; then
      say "no machine from this job is left"
    else
      say "WARNING: a machine from this job may still be running: run colab sessions, stop any session that was not listed before the job, and tell Amit"
      status=3
    fi
    report_usage || status=3
  fi
  rm -f "$PARTS"[0-9]*
  rm -rf "$TMPD" "$DL"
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

# From here on everything goes to the console and to the log; tee survives a closed console and ignores signals.
exec > >(trap '' HUP INT TERM; exec tee -p -a "$LOG") 2>&1
TEE_PID=$!
say "job: subset $SUBSET, config $CONFIG, GPU $GPU, session $S, colab_infer.py gets at most $MAX_MINUTES min"
SHA=$(sha256sum "$TAR" | cut -d ' ' -f 1) || { say "sha256sum failed"; exit 1; }

# 1. Balance and sessions before the job
bg "$TMPD/usage.before" timeout -k 30 300 colab usage
rc=$?
show "$TMPD/usage.before"
[ "$rc" -eq 0 ] || { say "colab usage failed: check the sign-in"; exit 1; }
balance=$(usage_value 'Current balance' "$TMPD/usage.before")
assigned_before=$(sed -n 's/^Active assignments: \([0-9][0-9]*\).*/\1/p' "$TMPD/usage.before")
[ -n "$balance" ] && [ -n "$assigned_before" ] || { say "cannot read the balance from colab usage"; exit 1; }
need=$(awk -v r="$RATE" -v m="$MAX_MINUTES" 'BEGIN { printf "%.2f", 50 + r * (m + 30) / 60 }')
if ! awk -v b="$balance" -v n="$need" 'BEGIN { exit !(b + 0 >= n + 0) }'; then
  say "balance $balance is below $need (50 + $RATE units/h for $MAX_MINUTES + 30 min): not starting; tell Amit"
  exit 1
fi
bg "$TMPD/sessions.before" timeout -k 30 300 colab sessions
rc=$?
show "$TMPD/sessions.before"
[ "$rc" -eq 0 ] || { say "colab sessions failed"; exit 1; }
awk '/ \| Hardware: / { print $2 }' "$TMPD/sessions.before" >"$TMPD/before.endpoints"
if awk -v n="[$S]" '$1 == n { f = 1 } END { exit !f }' "$TMPD/sessions.before"; then
  say "a session named $S exists: stop it first or use another name"
  exit 1
fi

# 2. Machine
phase=new
say "starting a $GPU machine named $S"
bg "$TMPD/new.out" timeout -k 30 1500 env COLAB_CLI_REQUEST_TIMEOUT=300 COLAB_CLI_ASSIGN_RETRIES=1 \
  colab new -s "$S" --gpu "$GPU"
rc=$?
show "$TMPD/new.out"
[ "$rc" -eq 0 ] || { say "colab new failed (exit code $rc)"; exit 1; }
phase=up
for try in 1 2 3; do
  if bg "$TMPD/sessions.new" timeout -k 30 300 colab sessions; then
    EP=$(awk -v n="[$S]" '$1 == n && / \| Hardware: / { print $2; exit }' "$TMPD/sessions.new")
    [ -z "$EP" ] || break
  fi
  bg - sleep 10
done
[ -n "$EP" ] || { show "$TMPD/sessions.new"; say "cannot find $S in the session list"; exit 1; }
say "machine $S is $EP"
if bg "$TMPD/usage.new" timeout -k 30 300 colab usage; then
  show "$TMPD/usage.new"
  rate_now=$(usage_value 'Usage rate' "$TMPD/usage.new")
  balance_now=$(usage_value 'Current balance' "$TMPD/usage.new")
  if [ -n "$rate_now" ] && [ -n "$balance_now" ] && ! awk -v b="$balance_now" -v r="$rate_now" -v t="$RATE" \
    -v m="$MAX_MINUTES" 'BEGIN { if (r + 0 < t + 0) r = t; exit !(b - r * (m + 20) / 60 >= 50) }'; then
    say "at $rate_now units/h this job could take the balance below 50: stopping; tell Amit"
    exit 1
  fi
fi

# 3. Uploads: the tar in 16 MiB parts (issues #272 and #297), joined and hashed on the machine
cat >"$TMPD/ready.py" <<'EOF'
import os
os.makedirs("/content/odia/parts", exist_ok=True)
print("odia-job-ready")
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
printf 'print("odia-job-idle")\n' >"$TMPD/idle.py"
cell() {  # runs the Python file $1 in the machine's kernel for at most $2 s; its output is also in $TMPD/cell.out
  bg "$TMPD/cell.out" timeout -k 30 "$2" colab exec -s "$S" --timeout 0 -f "$1"
  local rc=$?
  show "$TMPD/cell.out"
  return "$rc"
}
put() { bg - timeout -k 30 600 colab upload -s "$S" "$1" "$2" || bg - timeout -k 30 600 colab upload -s "$S" "$1" "$2"; }
# the first exec on a new machine can lose its connection and hang (issue #285): try twice
cell "$TMPD/ready.py" 180 || cell "$TMPD/ready.py" 180 || { say "the machine does not answer"; exit 1; }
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
say "uploaded $TAR in $n part(s), sha256 checked, and $CONFIG"

# 4. The job. colab exec also ends while the job still runs (a dropped connection, 30 min without output); then a
# cell queued behind the job's cell tells when the job has ended.
deadline=$(($(date +%s) + MAX_MINUTES * 60))
say "running scripts/colab_infer.py"
bg - timeout -k 30 $((MAX_MINUTES * 60)) colab exec -s "$S" --timeout 1800 \
  --env ODIA_INFER_CONFIG=/content/odia/infer_config.json -f scripts/colab_infer.py
rc=$?
finished=0
if [ "$rc" -eq 0 ]; then
  finished=1
else
  say "colab exec ended with exit code $rc: waiting for the job to end"
  for try in 1 2 3 4 5; do
    left=$((deadline - $(date +%s)))
    [ "$left" -ge 60 ] || break
    if cell "$TMPD/idle.py" "$left" && grep -q '^odia-job-idle' "$TMPD/cell.out"; then
      finished=1
      break
    fi
    bg - sleep 20
  done
fi

# 5. Downloads. Success is judged from log.txt, because colab exec's exit code also covers a lost connection.
fetch() {  # downloads $OUT/$1 into $DL, trying three times
  local try
  for try in 1 2 3; do
    rm -f "$DL/$1"
    if bg - timeout -k 30 300 colab download -s "$S" "$OUT/$1" "$DL/$1" && [ -s "$DL/$1" ]; then return 0; fi
    bg - sleep 10
  done
  say "download of $1 failed"
  return 1
}
mkdir -p "$DL" || exit 1
fetch log.txt
fetch run_info.json
fetch predictions.csv
if [ -s "$DL/log.txt" ] && [ -s "$DL/run_info.json" ] && [ -s "$DL/predictions.csv" ] \
  && grep -q 'all done; outputs in' "$DL/log.txt"; then
  mv -f "$DL/log.txt" "$DL/run_info.json" "$DL/predictions.csv" "$R/" || exit 1
  [ "$rc" -eq 0 ] || say "colab exec ended with exit code $rc, but colab_infer.py finished"
  say "done: outputs in $R"
  exit 0
fi
for f in log.txt run_info.json; do
  [ ! -f "$DL/$f" ] || mv -f "$DL/$f" "$R/$f"
done
[ ! -f "$DL/predictions.csv" ] || mv -f "$DL/predictions.csv" "$R/predictions.partial.csv"
if [ "$finished" -eq 0 ] && [ "$(date +%s)" -ge "$deadline" ]; then
  rc=124
elif [ "$rc" -eq 0 ]; then
  rc=1
fi
saved=''
for f in log.txt run_info.json predictions.partial.csv; do
  [ ! -e "$R/$f" ] || saved="$saved $R/$f"
done
say "colab_infer.py failed or did not finish (exit code $rc). Saved:${saved:- no output files}. Job log: $LOG"
exit "$rc"
