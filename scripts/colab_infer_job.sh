#!/usr/bin/env bash
# Runs one Colab inference job. Run it in WSL Ubuntu as the normal user (any working folder):
#   bash -l scripts/colab_infer_job.sh SUBSET CONFIG [GPU] [SESSION] [MAX_MINUTES]
#   bash -l scripts/colab_infer_job.sh cv27-test-50 configs/zero-shot-cv27-test-50.json T4 odia-eval1 30
# It starts a GPU machine (T4 by default, L4, G4 or A100) named SESSION, uploads data/subsets/SUBSET/upload.tar (made by
# scripts/make_subset.py) in 16 MiB parts with a sha256 check, uploads CONFIG, runs scripts/colab_infer.py for at most
# MAX_MINUTES (default 60), downloads predictions.csv, run_info.json and log.txt into results/RUN/ (the config's out_dir
# must be /content/odia/out/RUN), and stops the machine. Everything it prints also goes to results/RUN/job.log.
# Files from an earlier failed run of the same RUN are first moved to results/RUN/earlier-DATE-TIME/.
# It does not start if another job holds the lock, if a session named SESSION exists, or if the balance is below
# ODIA_MIN_BALANCE (default 50) plus the cost of MAX_MINUTES + 30 minutes + 1 minute per upload part at the GPU's
# hourly rate (T4 1.4, L4 2.0, G4 10.0, A100 6.7 units; all but the T4 figure are third-party ones, and Colab can
# charge more: an L4 cost 2.73 in December 2026).
# Its EXIT trap stops the machine whatever happens, then lists the sessions until the machine is gone. If colab new
# fails or is cut short, it watches the session list for about 5 minutes and stops any new session with the job's
# GPU; it never stops a session that was listed before the job. In case this script dies without its EXIT trap
# (killed, or the computer shut down), colab_infer.py ends its own kernel 2 minutes after MAX_MINUTES, and Colab then
# ends the idle machine.
# Exit code: 0 done; 1 failed (partial predictions are kept as predictions.partial.csv); 2 bad arguments; 124
# colab_infer.py did not finish in MAX_MINUTES; 128+N ended by signal N; 3 a machine from this job may still be
# running, or there are more machines than before the job: run colab sessions now. If job.log does not end with
# "exit code N", this script was killed before it could stop the machine: treat that as exit code 3.
set -uo pipefail
trap '' PIPE  # a closed console must not kill the job: the EXIT trap has to stop the machine

usage() { awk 'NR > 1 && /^#/ { print; next } NR > 1 { exit }' "$0" >&2; exit 2; }
[ $# -ge 2 ] && [ $# -le 5 ] || usage
SUBSET=$1
CONFIG=$2
GPU=${3:-T4}
S=${4:-odia-job}
MAX_MINUTES=${5:-60}
case $GPU in  # compute units per hour: T4 rounded up from colab usage, L4, G4 and A100 from third-party measurements
  T4) RATE=1.4 ;;
  L4) RATE=2.0 ;;
  G4) RATE=10.0 ;;
  A100) RATE=6.7 ;;
  *) echo "GPU must be T4, L4, G4 or A100, not $GPU" >&2; exit 2 ;;
esac
[[ $SUBSET =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "SUBSET must be a folder name, not $SUBSET" >&2; exit 2; }
[[ $S =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$ ]] || { echo "SESSION must be letters, digits, - and _, not $S" >&2; exit 2; }
if ! [[ $MAX_MINUTES =~ ^[1-9][0-9]{0,2}$ ]] || [ "$MAX_MINUTES" -lt 5 ] || [ "$MAX_MINUTES" -gt 720 ]; then
  echo "MAX_MINUTES must be a whole number from 5 to 720, not $MAX_MINUTES" >&2
  exit 2
fi
FLOOR=${ODIA_MIN_BALANCE:-50}  # the balance, in compute units, that a job must never take the account below
if ! [[ $FLOOR =~ ^[0-9]{1,4}([.][0-9]{1,2})?$ ]]; then
  echo "ODIA_MIN_BALANCE must be a number of compute units such as 50 or 20.5, not $FLOOR" >&2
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
parts=$(((size + 16777215) / 16777216))  # 16 MiB parts; the balance checks allow 1 minute for each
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
# Files from an earlier failed run of this out_dir are kept, but moved out of the way (.download becomes download).
earlier="$R/earlier-$(date +%Y%m%d-%H%M%S)"
for f in log.txt run_info.json predictions.partial.csv .download; do
  [ ! -e "$R/$f" ] || { mkdir -p "$earlier" && mv "$R/$f" "$earlier/${f#.}"; } || exit 1
done

LOG="$R/job.log"
# Small files, in RAM where possible: with the disk full, the stop at the end must still work
TMPD=$(mktemp -d -p /dev/shm 2>/dev/null || mktemp -d) || exit 1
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

# Endpoints in the session list $1 that belong to this job: EP once known. Without EP: after a successful colab new,
# only the session listed as [S]; after a failed or cut-short colab new, sessions with this job's GPU that were not
# listed before the job. Lines look like "[name] endpoint | Hardware: T4 | Shape: ... | Variant: ...".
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
    { [ -n "$after" ] && [ "$after" -gt "$assigned_before" ]; } || break
    bg - sleep 30
  done
  show "$TMPD/usage.end"
  balance_end=$(usage_value 'Current balance' "$TMPD/usage.end")
  if [ -n "$balance_end" ]; then
    say "balance $balance before the job, $balance_end after: $(awk -v a="$balance" -v b="$balance_end" \
      'BEGIN { printf "%.2f", a - b }') units used (account-wide)"
    if awk -v b="$balance_end" -v f="$FLOOR" 'BEGIN { exit !(b + 0 < f + 0) }'; then
      say "WARNING: the balance is below $FLOOR units"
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
  rm -f "$PARTS"[0-9]*  # first, to free the disk space the job used before the stop needs any
  if [ "$phase" != pre ]; then
    if stop_machine; then
      say "no machine from this job is left"
    else
      say "WARNING: a machine from this job may still be running: run colab sessions and stop any session" \
        "that was not listed before the job"
      status=3
    fi
    report_usage || status=3
  fi
  rm -rf "$TMPD"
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
need=$(awk -v f="$FLOOR" -v r="$RATE" -v m="$MAX_MINUTES" -v p="$parts" \
  'BEGIN { printf "%.2f", f + r * (m + 30 + p) / 60 }')
if ! awk -v b="$balance" -v n="$need" 'BEGIN { exit !(b + 0 >= n + 0) }'; then
  say "balance $balance is below $need ($FLOOR + $RATE units/h for $MAX_MINUTES + 30 + $parts min): not starting"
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
named=$(awk '/ \| Hardware: / && $1 != "[?]" { printf " %s", $1 }' "$TMPD/sessions.before")
[ -z "$named" ] || say "note: sessions made with colab new are running:$named. A killed job can leave one" \
  "behind: stop it if it is not in use"

# 2. Machine. colab new sends one assignment request: if a retry were refused, colab new would report a refusal, and
# a machine from the first, timed-out request would show up later without being watched for.
phase=new
say "starting a $GPU machine named $S"
bg "$TMPD/new.out" timeout -k 30 1500 env COLAB_CLI_REQUEST_TIMEOUT=300 COLAB_CLI_ASSIGN_RETRIES=0 \
  colab new -s "$S" --gpu "$GPU"
rc=$?
show "$TMPD/new.out"
[ "$rc" -eq 0 ] || { say "colab new failed (exit code $rc)"; exit 1; }
phase=up
if ! read_ep; then
  show "$TMPD/ep.out"
  say "cannot read the endpoint of $S from ~/.config/colab-cli/sessions.json"
  exit 1
fi
say "machine $S is $EP"
if bg "$TMPD/usage.new" timeout -k 30 300 colab usage; then
  show "$TMPD/usage.new"
  rate_now=$(usage_value 'Usage rate' "$TMPD/usage.new")
  balance_now=$(usage_value 'Current balance' "$TMPD/usage.new")
  if [ -n "$rate_now" ] && [ -n "$balance_now" ] && ! awk -v b="$balance_now" -v r="$rate_now" -v t="$RATE" \
    -v m="$MAX_MINUTES" -v p="$parts" -v f="$FLOOR" \
    'BEGIN { if (r + 0 < t + 0) r = t; exit !(b - r * (m + 20 + p) / 60 >= f + 0) }'; then
    say "at $rate_now units/h this job could take the balance below $FLOOR: stopping"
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
# cell queued behind the job's cell tells when the job has ended. ODIA_MAX_SECONDS makes colab_infer.py end its own
# kernel 2 minutes after the deadline, in case this script is no longer there to stop the machine.
deadline=$(($(date +%s) + MAX_MINUTES * 60))
say "running scripts/colab_infer.py"
bg - timeout -k 30 $((MAX_MINUTES * 60)) colab exec -s "$S" --timeout 1800 \
  --env ODIA_INFER_CONFIG=/content/odia/infer_config.json --env ODIA_MAX_SECONDS=$((MAX_MINUTES * 60 + 120)) \
  -f scripts/colab_infer.py
rc=$?
finished=0
if [ "$rc" -eq 0 ]; then
  finished=1
else
  say "colab exec ended with exit code $rc: waiting for the job to end"
  while :; do  # until the deadline: a network outage can last a while
    left=$((deadline - $(date +%s)))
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

# 5. Downloads. Success is judged from log.txt, because colab exec's exit code also covers a lost connection.
# fetch FILE: downloads $OUT/FILE into $DL, trying three times. Returns 1 if it failed, 2 if the other files are not
# worth trying either: FILE or the session is not there, or the machine never answered.
fetch() {
  local try r hung=0
  for try in 1 2 3; do
    rm -f "$DL/$1"
    bg "$TMPD/dl.out" timeout -k 30 300 colab download -s "$S" "$OUT/$1" "$DL/$1"
    r=$?
    show "$TMPD/dl.out"
    if [ "$r" -eq 0 ] && [ -s "$DL/$1" ]; then return 0; fi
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
mkdir -p "$DL" || exit 1
ok=1
# In the order colab_infer.py makes them: when one is not on the machine, the later ones are not either. After other
# failures (network, server errors) the later files are still fetched, to be kept as partial results.
for f in log.txt predictions.csv run_info.json; do
  fetch "$f"
  r=$?
  [ "$r" -eq 0 ] || ok=0
  [ "$r" -ne 2 ] || break
done
if [ "$ok" -eq 1 ] && grep -q 'all done; outputs in' "$DL/log.txt"; then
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
