#!/usr/bin/env bash
# Tests scripts/colab_train_job.sh against the fake colab CLI (bin/colab, with its fake colab_train.py) in 19 scenarios,
# run in parallel on a clock 10 times faster than the real one (bin/date; 4 times in the two self-release scenarios):
# about 3 minutes, no Colab machine, no compute units and no Python. Run it after every change to the job script, in WSL:
#   bash tests/fake_colab/run_train_all.sh
# Prints PASS or FAIL per check and exits 1 if any failed. Each scenario's console.txt, report.txt, fake colab state
# and repo copy (with results/tt-run/job.log) are in tests/fake_colab/work/w-NAME/ (not in git).
# Each scenario is checked for: the exit code; no session left but the ones started by someone else; no upload parts
# left; job.log ends with the exit code.
cd "$(dirname "$0")" || exit 1
bash -n ../../scripts/colab_train_job.sh || exit 1
./run.sh --setup || exit 1
rm -rf work/w-t*  # the signal helper below must not see a pid or console file from an earlier run

run() { local n=$1; shift; ./run.sh "$n" job=train "$@" >/dev/null 2>&1 & }
run thappy
run tself env.ODIA_TEST_SELF_RELEASE=1 speed=4
run tselfbroken env.ODIA_TEST_SELF_RELEASE=1 mode.watchdog=broken speed=4
run tnowd mode.watchdog=none
run tlost mode.exec=lost
run tfail mode.train=fail
# on an L4 with a 35-minute limit the reserve is 15 minutes, as in a full run: after colab_train.py ends itself, the
# downloads then have about 60 real seconds, not the 3 that a T4's 5-minute reserve leaves on the fast clock
run tslow mode.train=slow -- t1 configs/tt.json L4 odia-t1 35
run thang mode.exec=hang
run tgpu balance=200 mode.new.G4=400 -- t1 configs/tt.json G4,A100 odia-t1
run torphan balance=200 mode.new.G4=orphan -- t1 configs/tt.json G4,T4 odia-t1 25
run tlowbal -- t1 configs/tt.json G4,T4 odia-t1
run tnobal balance=50.3
run tdrain mode.train=drain steps=40
run tbadsha mode.train=badsha steps=8
run tterm steps=40
./signal_when.sh tterm "copied the snapshot of step 2" TERM 0 >/dev/null &
run thighrate balance=52 rate=20
run tdlfail mode.download=fail
run tbadargs -- t1 configs/tt.json X4 odia-t1 15
run tswapped -- t1 configs/tt.json odia-t1 T4 15
wait

fails=0
# check NAME EXIT [SESSIONS_LEFT] [nolog]: SESSIONS_LEFT as the report shows them, "ENDPOINT GPU;" each
check() {
  local w=work/w-$1 got left pend parts last why=''
  got=$(sed -n '1s/^== .*: exit //p' "$w/report.txt" 2>/dev/null)
  left=$(sed -n 's/^-- sessions left: //p' "$w/report.txt" 2>/dev/null)
  pend=$(sed -n 's/^-- sessions still to appear: //p' "$w/report.txt" 2>/dev/null)
  parts=$(sed -n 's/^-- parts left: //p' "$w/report.txt" 2>/dev/null)
  last=$(tail -n 1 "$w/repo/results/tt-run/job.log" 2>/dev/null)
  [ "$got" = "$2" ] || why="$why exit $got, not $2;"
  [ "$left" = "${3:-}" ] && [ -z "$pend" ] || why="$why sessions left: '$left$pend', not '${3:-}';"
  [ "$parts" = "upload.tar " ] || why="$why subset folder holds '$parts';"
  if [ "${4:-}" = nolog ]; then
    [ ! -e "$w/repo/results/tt-run/job.log" ] || why="$why job.log made;"
  else
    [[ $last == *"exit code $2" ]] || why="$why job.log ends '$last';"
  fi
  [ -z "$why" ] && echo "PASS $1" || { echo "FAIL $1:$why"; fails=$((fails + 1)); }
}
# extra NAME TEST DESCRIPTION: one more check, run in the scenario's results folder (its fake state is ../../../state)
extra() {
  if (cd "work/w-$1/repo/results/tt-run" 2>/dev/null && eval "$2"); then echo "PASS $1: $3"
  else echo "FAIL $1: $3"; fails=$((fails + 1)); fi
}
# snapshot_ok: results/tt-run/snapshot holds a snapshot whose parts match its list
snapshot_ok='[ -s snapshot/snapshot.sha256 ] && (cd snapshot && sha256sum -c --quiet snapshot.sha256)'
check thappy 0
extra thappy '[ -s predictions.csv ] && [ -s model.tar.part001 ] && grep -q "all done" log.txt' "outputs downloaded"
extra thappy "$snapshot_ok" "a snapshot copied, sha256 checked"
extra thappy '[ ! -e .snapshot-tmp ] && [ ! -e .download ]' "no temporary folders left"
check tself 0
extra tself 'grep -q "SELF-RELEASE WORKED" job.log && grep -qx "gpu-t4-s-[0-9]*" ../../../state/released' \
  "the watchdog releases the machine"
check tselfbroken 0
extra tselfbroken 'grep -q "SELF-RELEASE DID NOT WORK" job.log' "a watchdog that does not work is reported"
check tnowd 0
extra tnowd 'grep -q "WARNING: no watchdog on the machine" job.log' "a missing watchdog is reported"
check tlost 0
extra tlost 'grep -q "^odia-job-idle" job.log && [ -s predictions.csv ]' "the run is waited for after a lost connection"
check tfail 1
extra tfail '[ -s predictions.partial.csv ] && [ ! -e predictions.csv ] && grep -q FAILED log.txt' \
  "partial predictions kept apart"
extra tfail "$snapshot_ok" "the snapshot made before the failure is kept"
check tslow 124
extra tslow 'grep -q "time limit: the process ends itself" log.txt && [ -s predictions.partial.csv ]' \
  "colab_train.py ends itself at its limit; the files are downloaded"
check thang 143
extra thang 'grep -q "time limit: ending the job" job.log' "the laptop's timer ends a run that does not end"
check tgpu 0
extra tgpu 'grep -q "starting a A100 machine named odia-t1-3" job.log' "after two refusals for G4, an A100"
check torphan 0
extra torphan '[ "$(grep -c " stopping gpu-orphan" job.log)" -eq 2 ] && grep -q "starting a T4 machine named odia-t1-3" job.log' \
  "both late G4 machines stopped, then a T4"
check tlowbal 0
extra tlowbal 'grep -q "not trying G4" job.log && grep -q "starting a T4 machine named odia-t1-2" job.log' \
  "a GPU type the balance cannot cover is skipped"
check tnobal 1
extra tnobal '! grep -q " colab new " ../../../state/calls.log' "no machine asked for"
check tdrain 143
extra tdrain 'grep -q "the balance is below 50 units: ending the job" job.log' "the job ends when the balance drops"
check tbadsha 0
extra tbadsha 'grep -q "copying the snapshot of step 2 failed" job.log && grep -qE "copied the snapshot of step [468] " job.log' \
  "a snapshot with a wrong sha256 is not kept; the next one is"
extra tbadsha "$snapshot_ok" "the snapshot kept matches its list"
check tterm 143
extra tterm "$snapshot_ok" "the snapshot copied before the signal is kept"
check thighrate 143
extra thighrate 'grep -q "time limit moved to" job.log && grep -q "time limit: ending the job" job.log' \
  "a high usage rate shortens the limit"
check tdlfail 1
check tbadargs 2 '' nolog
check tswapped 2 '' nolog
echo "$fails failed"
[ "$fails" -eq 0 ]
