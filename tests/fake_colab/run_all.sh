#!/usr/bin/env bash
# Tests scripts/colab_infer_job.sh against a fake colab CLI (bin/colab) in 38 scenarios, run in parallel: about 6 minutes,
# no Colab machine, no compute units and no Python. Run it after every change to the job script, in WSL or Git Bash:
#   bash tests/fake_colab/run_all.sh
# Prints PASS or FAIL per check and exits 1 if any failed. Each scenario's console.txt, report.txt, fake colab state
# and repo copy (with results/t1-run/job.log) are in tests/fake_colab/work/w-NAME/ (not in git).
# Each scenario is checked for: the exit code; no session left but the ones started by someone else; no upload parts
# left; job.log ends with the exit code.
cd "$(dirname "$0")" || exit 1
bash -n ../../scripts/colab_infer_job.sh || exit 1
./run.sh --setup || exit 1
rm -rf work/w-*  # the signal helpers below must not see a pid or console file from an earlier run

run() { ./run.sh "$@" >/dev/null 2>&1 & }
run happy
run lost mode.exec=lost
run fail mode.exec=fail
run orphan mode.new=orphan
run e400 mode.new=400
run stopfail once.stop_fail
run prune mode.exec=prune
run samename "prelocal=odia-t1 gpu-x" "pre=gpu-x T4"
run leftover "prelocal=old-job gpu-old" "pre=gpu-old T4"
run lowbal balance=50.5
run lowbal2 balance=50.72
run floor env.ODIA_MIN_BALANCE=20 balance=30
run browser "pre=gpu-browser T4"
run browser2 "pre=gpu-browser T4" mode.new=orphan
run opened "duringjob=gpu-opened T4"
run opened2 "duringjob=gpu-opened T4" failcall=usage:4
run opened3 "duringjob=gpu-opened T4" failcall=sessions:2-4
run opened4 "duringjob=gpu-opened T4" mode.epread=fail
run opened5 "duringjob=gpu-opened T4" mode.epread=slow
./signal_when.sh opened5 "Session READY" TERM 1 >/dev/null &
run uploadfail once.upload_fail
run sessfail once.sessions_fail
run pipe pipe=3
run highrate balance=55 rate=20 -- t1 configs/t.json A100 odia-t1 5
run badconfig -- t1 configs/bad.json T4 odia-t1 5
run badargs -- t1 configs/t.json X4 odia-t1 5
run rerunfail seedold=1 mode.exec=fail
run rerunok seedold=1
run idlelost mode.exec=lost failcall=exec:4-10
run dlfail mode.download=fail
run dlnet failcall=download:1-3
run nooutput mode.exec=nooutput
run dltrunc mode.download=trunc
run dlterm mode.download=slow
./signal_when.sh dlterm "Downloaded ./content/odia/out/t1-run/log.txt." TERM 1 >/dev/null &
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
  local w=work/w-$1 got left pend parts last why=''
  got=$(sed -n '1s/^== .*: exit //p' "$w/report.txt" 2>/dev/null)
  left=$(sed -n 's/^-- sessions left: //p' "$w/report.txt" 2>/dev/null)
  pend=$(sed -n 's/^-- sessions still to appear: //p' "$w/report.txt" 2>/dev/null)
  parts=$(sed -n 's/^-- parts left: //p' "$w/report.txt" 2>/dev/null)
  last=$(tail -n 1 "$w/repo/results/t1-run/job.log" 2>/dev/null)
  [ "$got" = "$2" ] || why="$why exit $got, not $2;"
  [ "$left" = "${3:-}" ] && [ -z "$pend" ] || why="$why sessions left: '$left$pend', not '${3:-}';"
  [ "$parts" = "upload.tar " ] || why="$why subset folder holds '$parts';"
  if [ "${4:-}" = nolog ]; then
    [ ! -e "$w/repo/results/t1-run/job.log" ] || why="$why job.log made;"
  else
    [[ $last == *"exit code $2" ]] || why="$why job.log ends '$last';"
  fi
  [ -z "$why" ] && echo "PASS $1" || { echo "FAIL $1:$why"; fails=$((fails + 1)); }
}
# extra NAME TEST DESCRIPTION: one more check, run in the scenario's results folder (its fake state is ../../../state)
extra() {
  if (cd "work/w-$1/repo/results/t1-run" 2>/dev/null && eval "$2"); then echo "PASS $1: $3"
  else echo "FAIL $1: $3"; fails=$((fails + 1)); fi
}
# fast NAME SECONDS: the scenario ended within SECONDS
fast() {
  local s
  s=$(sed -n 's/^-- seconds: //p' "work/w-$1/report.txt" 2>/dev/null)
  if [ -n "$s" ] && [ "$s" -le "$2" ]; then echo "PASS $1: ended within $2 s"
  else echo "FAIL $1: took ${s:-?} s, more than $2"; fails=$((fails + 1)); fi
}
check happy 0
extra happy '[ -s predictions.csv ] && [ -s run_info.json ] && grep -q "all done" log.txt' "outputs downloaded"
extra happy '[ "$(cat ../../../state/env.ODIA_MAX_SECONDS)" = 420 ]' "colab_infer.py gets a limit 2 min past MAX_MINUTES"
check lost 0
check fail 1
extra fail '[ -s predictions.partial.csv ] && [ ! -e predictions.csv ]' "partial predictions kept apart"
check orphan 1
check e400 1
check stopfail 0
check prune 1
fast prune 120
check samename 1 'gpu-x T4;'
check leftover 0 'gpu-old T4;'
extra leftover 'grep -qF "note: sessions made with colab new are running: [old-job]." job.log' "a leftover session is reported"
check lowbal 1
check lowbal2 1
extra lowbal2 'grep -qF "is below 50.74 (50 + 1.2 units/h for 5 + 30 + 2 min)" job.log' "the upload parts count in the reserve"
check floor 0
check browser 0 'gpu-browser T4;'
check browser2 1 'gpu-browser T4;'
check opened 3 'gpu-opened T4;'
check opened2 3 'gpu-opened T4;'
check opened3 3 'gpu-opened T4;'
check opened4 3 'gpu-opened T4;'
extra opened4 'grep -qF "stopping odia-t1 (endpoint unknown)" job.log' "without the endpoint, only odia-t1 is stopped"
check opened5 3 'gpu-opened T4;'
extra opened5 'grep -q "signal 15" job.log && grep -q "stopping odia-t1 (gpu-" job.log' "a read cut short by a signal is done again before the stop"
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
check idlelost 0
extra idlelost 'grep -q "^odia-job-idle" job.log' "the wait goes on after 7 failed idle cells"
check dlfail 1
extra dlfail '[ "$(grep -c " colab download " ../../../state/calls.log)" -eq 9 ]' "each file is tried 3 times"
check dlnet 1
extra dlnet '[ -s predictions.partial.csv ] && [ -s run_info.json ] && [ ! -e log.txt ]' "files after a failed one are fetched"
check nooutput 1
extra nooutput '[ "$(grep -c " colab download " ../../../state/calls.log)" -eq 1 ] && grep -q "Saved: no output files" job.log' \
  "a file that is not on the machine ends the downloads at once"
check dltrunc 1
extra dltrunc '[ ! -e predictions.csv ] && [ -s predictions.partial.csv ]' "a cut-off predictions.csv is not taken as done"
check dlterm 143
extra dlterm '[ -s .download/log.txt ] && grep -q "downloaded files kept in" job.log' "files downloaded before a signal are kept"
check sighup 129
check sigterm 143
check teekill 143
check cold 0
check deadline 124
echo "$fails failed"
[ "$fails" -eq 0 ]
