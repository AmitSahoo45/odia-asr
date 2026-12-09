#!/usr/bin/env bash
# run.sh NAME [key=value ...] [-- JOB ARGS]: runs scripts/colab_infer_job.sh against the fake colab (bin/colab) in its
# own copy of the repo, work/w-NAME/repo, and writes work/w-NAME/report.txt. JOB ARGS default to: t1 configs/t.json T4
# odia-t1 5. Keys:
#   balance=N rate=N                   what colab usage shows (default 90.00 units, 1.18/hr while a machine runs)
#   "pre=ENDPOINT GPU"                 a session that is running before the job (a browser runtime, say)
#   "prelocal=NAME ENDPOINT"           a session name already in the colab CLI's local list
#   "duringjob=ENDPOINT GPU"           a session that starts right after the job's machine (opened in the browser)
#   mode.new=400|orphan|hang           colab new is refused; times out and the machine appears 5 s later; hangs
#   mode.exec=lost|prune|slow|fail|nooutput   colab_infer.py loses the connection (job goes on); CLI drops the
#                                      session; prints progress for 10 min; fails with partial outputs; fails at once
#                                      without writing any output file
#   mode.download=fail|trunc|slow      every download fails; predictions.csv arrives cut short and its download fails
#                                      (disk full); predictions.csv takes 30 s
#   mode.epread=fail|slow              the job's read of the CLI's sessions.json fails every time; takes 5 s
#   once.stop_fail|upload_fail|sessions_fail|exec_cold   that call fails once (exec_cold: the first cell hangs)
#   failcall=COMMAND:N[-M]             the Nth (to Mth) call of that colab command fails as if the network were down
#   env.NAME=VALUE                     sets NAME in the job script's environment
#   pipe=N                             the console is read by head -n N, which then exits
#   seedold=1                          results/t1-run holds files from an earlier failed run
# run.sh --setup makes work/home (the fakes in ~/.local/bin, the fake project Python in ~/.venvs/odia-asr/bin) and
# work/upload.tar (20 MiB of random bytes: 2 parts).
T=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$T/../.." && pwd)
WORK=$T/work
if [ "${1:-}" = --setup ] || [ ! -e "$WORK/.ready" ]; then
  mkdir -p "$WORK/home/.local/bin" "$WORK/home/.venvs/odia-asr/bin" "$WORK/home/.cache" || exit 1
  cp "$T"/bin/* "$WORK/home/.local/bin/" && cp "$T/venv/bin/python" "$WORK/home/.venvs/odia-asr/bin/" || exit 1
  for f in "$WORK/home/.local/bin/"* "$WORK/home/.venvs/odia-asr/bin/python"; do
    [ -x "$f" ] || chmod +x "$f" || exit 1  # a Windows drive under WSL shows files as executable and refuses chmod
  done
  [ -s "$WORK/upload.tar" ] || head -c 20971520 /dev/urandom >"$WORK/upload.tar" || exit 1
  touch "$WORK/.ready"
  [ "${1:-}" != --setup ] || exit 0
fi
name=${1:?usage: run.sh NAME [key=value ...] [-- JOB ARGS]}
shift
W=$WORK/w-$name
ST=$W/state
rm -rf "$W"
mkdir -p "$ST" "$W/repo/scripts" "$W/repo/data/subsets/t1" || exit 1
touch "$ST/assign" "$ST/local" "$ST/pending"
cp "$REPO/scripts/colab_infer_job.sh" "$REPO/scripts/colab_infer.py" "$W/repo/scripts/" || exit 1
cp -r "$T/configs" "$W/repo/" && cp "$WORK/upload.tar" "$W/repo/data/subsets/t1/" || exit 1
pipe=''
while [ $# -gt 0 ] && [ "$1" != -- ]; do
  k=${1%%=*}
  v=${1#*=}
  case $k in
    balance|rate) echo "$v" >"$ST/$k" ;;
    pre) echo "$v" >>"$ST/assign" ;;
    prelocal) echo "$v" >>"$ST/local" ;;
    duringjob) echo "$v" >>"$ST/duringjob" ;;
    mode.*) echo "$v" >"$ST/$k" ;;
    once.*) touch "$ST/$k" ;;
    failcall)
      c=${v%%:*}
      r=${v#*:}
      for i in $(seq "${r%%-*}" "${r#*-}"); do echo "$c $i" >>"$ST/failcalls"; done ;;
    env.*) export "${k#env.}=$v" ;;
    pipe) pipe=$v ;;
    seedold)
      mkdir -p "$W/repo/results/t1-run"
      for f in log.txt run_info.json predictions.partial.csv; do echo "old $f" >"$W/repo/results/t1-run/$f"; done ;;
    *) echo "run.sh: unknown key $k" >&2; exit 2 ;;
  esac
  shift
done
[ $# -eq 0 ] || shift
[ $# -gt 0 ] || set -- t1 configs/t.json T4 odia-t1 5
cd "$W/repo" || exit 1
export HOME=$WORK/home FAKE_STATE=$ST
start=$(date +%s)
if [ -n "$pipe" ]; then
  bash scripts/colab_infer_job.sh "$@" 2>&1 | head -n "$pipe" >"$W/console.txt"
  rc=${PIPESTATUS[0]}
else
  bash scripts/colab_infer_job.sh "$@" >"$W/console.txt" 2>&1 &
  pid=$!
  echo "$pid" >"$W/pid"
  wait "$pid"
  rc=$?
fi
{
  echo "== $name: exit $rc"
  echo "-- seconds: $(($(date +%s) - start))"
  echo "-- sessions left: $(tr '\n' ';' <"$ST/assign")"
  echo "-- sessions still to appear: $(tr '\n' ';' <"$ST/pending")"
  echo "-- results: $(ls -A results/t1-run 2>/dev/null | tr '\n' ' ')"
  echo "-- parts left: $(ls data/subsets/t1 | tr '\n' ' ')"
  echo "-- console tail:"
  tail -n 14 "$W/console.txt"
} >"$W/report.txt"
