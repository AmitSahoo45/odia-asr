#!/usr/bin/env bash
# Tests scripts/colab_infer_job.sh against a fake colab CLI (bin/colab) in 24 scenarios, run in parallel: about 6 minutes,
# no Colab machine, no compute units and no Python. Run it after every change to the job script, in WSL or Git Bash:
#   bash tests/fake_colab/run_all.sh
# Prints PASS or FAIL per scenario and exits 1 if any failed. Each scenario's console.txt, report.txt, fake colab state
# and repo copy (with results/t1-run/job.log) are in tests/fake_colab/work/w-NAME/ (not in git).
# Each check: the exit code; no session left but the ones running before the job; job.log ends with the exit code.
cd "$(dirname "$0")" || exit 1
bash -n ../../scripts/colab_infer_job.sh || exit 1
./run.sh --setup || exit 1

run() { ./run.sh "$@" >/dev/null 2>&1 & }
run happy
run lost mode.exec=lost
run fail mode.exec=fail
run orphan mode.new=orphan
run e400 mode.new=400
run stopfail once.stop_fail
run prune mode.exec=prune
run samename "prelocal=odia-t1 gpu-x" "pre=gpu-x T4"
run lowbal balance=50.5
run amit "pre=gpu-amit T4" mode.new=orphan
run amit2 "pre=gpu-amit T4"
run uploadfail once.upload_fail
run sessfail once.sessions_fail
run pipe pipe=3
run highrate balance=55 rate=20 -- t1 configs/t.json A100 odia-t1 5
run badconfig -- t1 configs/bad.json T4 odia-t1 5
run badargs -- t1 configs/t.json X4 odia-t1 5
run rerunfail seedold=1 mode.exec=fail
run rerunok seedold=1
run sighup mode.new=hang
./signal_when.sh sighup "starting a T4" HUP 2 >/dev/null &
run sigterm mode.exec=slow
./signal_when.sh sigterm "progress 3" TERM 0 >/dev/null &
run teekill mode.exec=slow
./teekill.sh >/dev/null &
run cold once.exec_cold
run deadline mode.exec=slow
wait

fails=0
# check NAME EXIT [SESSIONS_LEFT] [nolog]: SESSIONS_LEFT as the report shows them, "ENDPOINT GPU;" each
check() {
  local w=work/w-$1 got left pend last why=''
  got=$(sed -n '1s/^== .*: exit //p' "$w/report.txt" 2>/dev/null)
  left=$(sed -n 's/^-- sessions left: //p' "$w/report.txt" 2>/dev/null)
  pend=$(sed -n 's/^-- sessions still to appear: //p' "$w/report.txt" 2>/dev/null)
  last=$(tail -n 1 "$w/repo/results/t1-run/job.log" 2>/dev/null)
  [ "$got" = "$2" ] || why="$why exit $got, not $2;"
  [ "$left" = "${3:-}" ] && [ -z "$pend" ] || why="$why sessions left: '$left$pend', not '${3:-}';"
  if [ "${4:-}" = nolog ]; then
    [ ! -e "$w/repo/results/t1-run/job.log" ] || why="$why job.log made;"
  else
    [[ $last == *"exit code $2" ]] || why="$why job.log ends '$last';"
  fi
  [ -z "$why" ] && echo "PASS $1" || { echo "FAIL $1:$why"; fails=$((fails + 1)); }
}
# extra NAME TEST DESCRIPTION: one more check, run in the scenario's results folder
extra() {
  if (cd "work/w-$1/repo/results/t1-run" 2>/dev/null && eval "$2"); then echo "PASS $1: $3"
  else echo "FAIL $1: $3"; fails=$((fails + 1)); fi
}
check happy 0
extra happy '[ -s predictions.csv ] && [ -s run_info.json ] && grep -q "all done" log.txt' "outputs downloaded"
check lost 0
check fail 1
extra fail '[ -s predictions.partial.csv ] && [ ! -e predictions.csv ]' "partial predictions kept apart"
check orphan 1
check e400 1
check stopfail 0
check prune 1
check samename 1 'gpu-x T4;'
check lowbal 1
check amit 1 'gpu-amit T4;'
check amit2 0 'gpu-amit T4;'
check uploadfail 0
check sessfail 1
check pipe 0
check highrate 1
check badconfig 1 '' nolog
check badargs 2 '' nolog
check rerunfail 1
extra rerunfail 'grep -qv "^old" predictions.partial.csv && [ "$(cat earlier-*/log.txt)" = "old log.txt" ]' \
  "earlier files moved, new partial predictions saved"
check rerunok 0
extra rerunok '[ -s predictions.csv ] && [ ! -e predictions.partial.csv ] && [ "$(ls earlier-* | wc -l)" -eq 3 ]' \
  "earlier files moved"
check sighup 129
check sigterm 143
check teekill 143
check cold 0
check deadline 124
echo "$fails failed"
[ "$fails" -eq 0 ]
