#!/usr/bin/env bash
# One sitting on one IBM Heron QPU, about 330 s of QPU time: screen -> phase cal -> corrected storage -> readout cal ->
# crosstalk -> scaling. See docs/runbook_330s.md for what each step is for, the expected cost and the checks.
#
# The key is read from the environment only. Never put it in a file or on the command line:
#   export QISKIT_IBM_TOKEN=...              # IBM Cloud API key
#   export QISKIT_IBM_INSTANCE=crn:v1:...    # instance CRN (not the instance name)
#
# Usage:
#   bash experiments/run_bundle_330s.sh ibm_kingston cost     # estimates only, nothing is sent (needs the key)
#   bash experiments/run_bundle_330s.sh ibm_kingston run      # submits the jobs one after the other
#   OUT=runs/bundle_<UTC time> bash experiments/run_bundle_330s.sh ibm_kingston run      # resume a run that stopped
#   SKIP_CROSSTALK=1 bash experiments/run_bundle_330s.sh ibm_kingston run      # without step 5 (saves about 22 s)
# Resuming never submits a step again if its job was accepted: finished steps are skipped, running ones are waited for.
set -euo pipefail
export PYTHONUTF8=1   # same text encoding on Windows as elsewhere
BACKEND=${1:?backend name, e.g. ibm_kingston}
MODE=${2:-cost}
OUT=${OUT:-runs/bundle_$(date -u +%Y%m%dT%H%M%SZ)}
POLL=${POLL:-30}
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
: "${QISKIT_IBM_TOKEN:?export QISKIT_IBM_TOKEN first}"
: "${QISKIT_IBM_INSTANCE:?export QISKIT_IBM_INSTANCE (the CRN) first}"

SUBMIT=""
[ "$MODE" = "run" ] && SUBMIT="--submit"
newest() { ls -td "$OUT"/"$1"_* 2>/dev/null | head -1; }
submitted() {  # $1 folder prefix: newest folder whose job was accepted by IBM (empty if none)
  local d
  for d in $(ls -td "$OUT"/"$1"_* 2>/dev/null); do
    if grep -q '"job_ids"' "$d/config.json" 2>/dev/null; then echo "$d"; return 0; fi
  done
}
stop() {
  echo; echo "STOPPED: $*"
  echo "To go on:  OUT=$OUT bash experiments/run_bundle_330s.sh $BACKEND $MODE"
  exit 1
}
# Submit a step, unless this bundle already has its job. Sets DIR to the step's folder. $1 folder prefix, rest: command
step() {
  local prefix=$1; shift
  DIR=""
  [ "$MODE" = "run" ] && DIR=$(submitted "$prefix")
  if [ -n "$DIR" ]; then echo "already submitted: $DIR"; return 0; fi
  "$@" --out "$OUT" $SUBMIT || stop "$prefix was not submitted, or the connection dropped while submitting. Look at the" \
    "jobs page on quantum.cloud.ibm.com first: if a new job is listed there, going on would run this step twice."
  DIR=$(newest "$prefix")
}
wait_fetch() {  # $1 script, $2 folder, $3 file that appears when done, $4 "needed" if later steps use the result
  [ "$MODE" = "run" ] || return 0
  local out
  until [ -e "$2/$3" ]; do
    out=$(python "experiments/$1" --fetch "$2" 2>&1) || true
    echo "$out"
    [ -e "$2/$3" ] && break
    case "$out" in *": ERROR"*|*": CANCELLED"*)
      mv "$2" "$OUT/failed_$(basename "$2")"
      stop "IBM reports that this job failed; its folder was renamed to failed_*. Going on submits this step again.";;
    esac
    if [ -e "$2/bits.npz" ]; then  # downloaded, so no QPU time is lost: only the analysis failed
      [ "${4:-}" = "needed" ] && stop "the data are saved in $2, but the analysis failed (message above)."
      echo "WARNING: data saved in $2, but the analysis failed (message above). Going on with the next step."
      return 0
    fi
    sleep "$POLL"
  done
}
log() { echo; echo "=== $* ($(date -u +%H:%M:%S) UTC)"; }

if [ "$MODE" = "run" ]; then  # everything the analysis needs, before any QPU time is spent
  python -c "import matplotlib.pyplot, sklearn, scipy, qiskit_ibm_runtime" || stop "a Python package is missing (nothing was submitted)."
  echo "bundle folder: $OUT"
fi

# 1. Ramsey screen of 16 couplers, both orientations: pick 4 stored qubits that hold a phase (~8-10 s)
log "1/6 screen"
step "screen_$BACKEND" python experiments/ibm_screen.py --backend "$BACKEND"
SCREEN=$DIR
wait_fetch ibm_screen.py "$SCREEN" chosen/pairs.json needed
PAIRS=$SCREEN/chosen
[ "$MODE" = "run" ] || PAIRS=results/ibm_run/kingston_20261213/screen/chosen   # cost mode: any pairs.json
NCHOSEN=$(python -c "import json, sys; print(len(json.load(open(sys.argv[1]))))" "$PAIRS/pairs.json" | tr -d '\r')
[ "$NCHOSEN" = 4 ] || stop "the screen found $NCHOSEN good stored qubits, not 4 (see the table above)."

# 2. Phase calibration of those stored qubits, 0-200 us (~10-13 s). Must come right before step 3 (drift ~1 kHz / 40 min)
log "2/6 phase calibration"
CAL=$(submitted "phasecal_$BACKEND")
if [ "$MODE" = "run" ] && [ -n "$CAL" ] && [ -z "$(submitted "$BACKEND")" ] && [ -z "$(find "$CAL/pairs.json" -mmin -30)" ]; then
  echo "resuming: $CAL is more than 30 min old and the storage run is not submitted yet, so the phases are measured again"
  mv "$CAL" "$OUT/old_$(basename "$CAL")"
fi
step "phasecal_$BACKEND" python experiments/ibm_phase_cal.py --backend "$BACKEND" --pairs-from "$PAIRS" \
  --tmem-us 0,12.5,25,37.5,50,62.5,75,87.5,100,112.5,125,137.5,150,162.5,175,187.5,200
CAL=$DIR
wait_fetch ibm_phase_cal.py "$CAL" phase_cal.json needed
CALJSON=$CAL/phase_cal.json

# 3. Phase-corrected storage run, n = 4, 0-200 us in 25 us steps, 500 tasks x 64 snapshots (~105 s)
log "3/6 corrected storage run"
if [ "$MODE" = "run" ]; then CORR="--phase-cal $CALJSON"; else CORR="--pairs-from $PAIRS"; fi  # cost: same qubits
step "$BACKEND" python experiments/ibm_submit.py --backend "$BACKEND" --n 4 --tasks 500 --snapshots 64 --max-minutes 2.5 \
  --tmem-us 0,25,50,75,100,125,150,175,200 $CORR
RUN=$DIR
if [ "$MODE" = "run" ]; then
  wait_fetch ibm_fetch.py "$RUN" bits.npz
  [ -e "$RUN/summary.md" ] || python experiments/ibm_analyze.py "$RUN" ||
    echo "WARNING: data saved in $RUN, but the analysis failed (message above). Going on with the next step."
fi

# 4. Readout-only calibration: single / pair / 8 pairs / 48 pairs read together (~10-12 s)
log "4/6 readout calibration"
step "readout_$BACKEND" python experiments/ibm_readout_cal.py --backend "$BACKEND" --choose --n-all 48 --n-group 8
RO=$DIR
wait_fetch ibm_readout_cal.py "$RO" readout_cal.csv

# 5. Crosstalk, full size: n = 16 pairs packed vs spread, same tasks, 500 tasks x 64 snapshots (~20-25 s)
if [ -z "${SKIP_CROSSTALK:-}" ]; then
  log "5/6 crosstalk"
  step "crosstalk_$BACKEND" python experiments/ibm_crosstalk.py --backend "$BACKEND" --n 16 --tasks 500 --snapshots 64 --max-seconds 30
  XT=$DIR
  wait_fetch ibm_crosstalk.py "$XT" crosstalk.csv
fi

# 6. Scaling, n = 2..48 nested best couplers, no storage, 96 snapshots (128 from n = 24) (~75-90 s)
log "6/6 scaling"
step "scaling_$BACKEND" python experiments/ibm_scaling.py --backend "$BACKEND" --snapshots 96,96,96,96,96,96,128,128,128 --max-seconds 100
SC=$DIR
wait_fetch ibm_scaling.py "$SC" scaling.csv

log "done; folders in $OUT. Add the new scaling / crosstalk folders to SOURCES in experiments/noise_gap.py to re-run the gap analysis."
