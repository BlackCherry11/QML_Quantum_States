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
set -euo pipefail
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
wait_fetch() {  # $1 script, $2 folder, $3 file that appears when done
  [ "$MODE" = "run" ] || return 0
  until [ -e "$2/$3" ]; do
    python "experiments/$1" --fetch "$2" || true
    [ -e "$2/$3" ] || sleep "$POLL"
  done
}
log() { echo; echo "=== $* ($(date -u +%H:%M:%S) UTC)"; }

# 1. Ramsey screen of 16 couplers, both orientations: pick 4 stored qubits that hold a phase (~8-10 s)
log "1/6 screen"
python experiments/ibm_screen.py --backend "$BACKEND" --out "$OUT" $SUBMIT
SCREEN=$(newest "screen_$BACKEND")
wait_fetch ibm_screen.py "$SCREEN" chosen/pairs.json
PAIRS=$SCREEN/chosen
[ "$MODE" = "run" ] || PAIRS=results/ibm_run/kingston_20261213/screen/chosen   # cost mode: any pairs.json

# 2. Phase calibration of those stored qubits, 0-200 us (~10-13 s). Must come right before step 3 (drift ~1 kHz / 40 min)
log "2/6 phase calibration"
python experiments/ibm_phase_cal.py --backend "$BACKEND" --pairs-from "$PAIRS" --tmem-us 0,12.5,25,37.5,50,62.5,75,87.5,100,112.5,125,137.5,150,162.5,175,187.5,200 --out "$OUT" $SUBMIT
CAL=$(newest "phasecal_$BACKEND")
wait_fetch ibm_phase_cal.py "$CAL" phase_cal.json
CALJSON=$CAL/phase_cal.json

# 3. Phase-corrected storage run, n = 4, 0-200 us in 25 us steps, 500 tasks x 64 snapshots (~105 s)
log "3/6 corrected storage run"
if [ "$MODE" = "run" ]; then CORR="--phase-cal $CALJSON"; else CORR="--pairs-from $PAIRS"; fi  # cost: same qubits
python experiments/ibm_submit.py --backend "$BACKEND" --n 4 --tasks 500 --snapshots 64 --max-minutes 2.5 \
  --tmem-us 0,25,50,75,100,125,150,175,200 $CORR --out "$OUT" $SUBMIT
RUN=$(ls -td "$OUT"/"$BACKEND"_* 2>/dev/null | head -1)
if [ "$MODE" = "run" ]; then
  until [ -e "$RUN/bits.npz" ]; do python experiments/ibm_fetch.py "$RUN" || true; [ -e "$RUN/bits.npz" ] || sleep "$POLL"; done
  python experiments/ibm_analyze.py "$RUN"
fi

# 4. Readout-only calibration: single / pair / 8 pairs / 48 pairs read together (~10-12 s)
log "4/6 readout calibration"
python experiments/ibm_readout_cal.py --backend "$BACKEND" --choose --n-all 48 --n-group 8 --out "$OUT" $SUBMIT
RO=$(newest "readout_$BACKEND")
wait_fetch ibm_readout_cal.py "$RO" readout_cal.csv

# 5. Crosstalk, full size: n = 16 pairs packed vs spread, same tasks, 500 tasks x 64 snapshots (~20-25 s)
log "5/6 crosstalk"
python experiments/ibm_crosstalk.py --backend "$BACKEND" --n 16 --tasks 500 --snapshots 64 --max-seconds 30 --out "$OUT" $SUBMIT
XT=$(newest "crosstalk_$BACKEND")
wait_fetch ibm_crosstalk.py "$XT" crosstalk.csv

# 6. Scaling, n = 2..48 nested best couplers, no storage, 96 snapshots (128 from n = 24) (~75-90 s)
log "6/6 scaling"
python experiments/ibm_scaling.py --backend "$BACKEND" --snapshots 96,96,96,96,96,96,128,128,128 --max-seconds 100 --out "$OUT" $SUBMIT
SC=$(newest "scaling_$BACKEND")
wait_fetch ibm_scaling.py "$SC" scaling.csv

log "done; folders in $OUT. Add the new scaling / crosstalk folders to SOURCES in experiments/noise_gap.py to re-run the gap analysis."
