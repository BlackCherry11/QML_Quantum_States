# Runbook: one ~330 s sitting on an IBM Heron QPU

For a collaborator who runs the next hardware batch on their own IBM Quantum account. Everything is in
`experiments/run_bundle_330s.sh`; this page says what each step is for, what it costs and what to check.

## Before you start

1. Python 3.10+ and the packages: `pip install -e ".[hardware]"` from the repo root (qiskit, qiskit-aer,
   qiskit-ibm-runtime, pandas).
2. An IBM Quantum Platform instance (the Open Plan gives 10 min per 28 days). Note its **CRN** (Instances page, not the
   name).
3. Put the key in the environment of the shell you run from. Never write it into a file in the repo, a notebook or the
   command line (it would end up in shell history and in logs):

   ```bash
   read -s QISKIT_IBM_TOKEN && export QISKIT_IBM_TOKEN     # paste the API key, press Enter (not echoed)
   export QISKIT_IBM_INSTANCE='crn:v1:bluemix:public:quantum-computing:us-east:a/...::'
   ```

   Delete or rotate the key when the batch is done.
4. Pick the chip with the best live calibration. On 2026-12-13 `ibm_kingston` was best, `ibm_fez` second.

## Dry run (no QPU time)

```bash
bash experiments/run_bundle_330s.sh ibm_kingston cost
```

This connects to IBM (key needed), builds and transpiles every circuit on the live calibration and prints each step's
estimated QPU time. Nothing is submitted. Expected estimates (from the FakeKingston snapshot):

| step | script | what | estimated | expected real |
|---|---|---|---|---|
| 1 | `ibm_screen.py` | Ramsey screen, 16 couplers x 2 orientations: pick 4 stored qubits that hold a phase | 7 s | ~8-10 s |
| 2 | `ibm_phase_cal.py` | phase calibration of those 4 stored qubits, 0-200 us | 8 s | ~10-13 s |
| 3 | `ibm_submit.py --phase-cal` | phase-corrected storage run, n = 4, 0-200 us in 25 us steps, 500 tasks x 64 snapshots | 104 s | ~125 s |
| 4 | `ibm_readout_cal.py` | readout only: one qubit at a time, one pair at a time, 8 pairs, 48 pairs together, heralded | 10 s | ~12 s |
| 5 | `ibm_crosstalk.py --n 16` | 16 pairs packed vs spread, same 500 tasks | 18 s | ~22 s |
| 6 | `ibm_scaling.py` | n = 2..48 nested best couplers, no storage, 96 / 128 snapshots | 75 s | ~90 s |
|   | | **total** | **~222 s** | **~270-330 s** |

Real usage has been about 1.2x IBM's estimate (124 s vs 102 s on 2026-12-13), plus a few seconds per job. Each script
refuses to submit above its `--max-seconds` / `--max-minutes` limit, so a recalibrated chip cannot silently eat the quota.

## Real run

```bash
bash experiments/run_bundle_330s.sh ibm_kingston run
```

The script submits the six jobs one after the other and waits for each (it polls every 30 s with the scripts' own
`--fetch`). The order matters:

- **Steps 1 -> 2 -> 3 must run back to back.** Stored-qubit phase drifts change within ~40 min (q21 went from +5.3 to
  +2.0 kHz on 2026-12-13), so the phase calibration is only good for the run right after it. If the queue is long
  between 2 and 3 (more than ~20 min), stop and redo step 2.
- Steps 4-6 do not depend on the others and can be re-run alone with the commands printed in the script.

Everything lands in `runs/bundle_<UTC time>/` (one folder per step, with `config.json`, `pairs.json`, tasks, bits and the
analysis). Send that folder back as a zip; it holds no credentials.

## If it stops partway

Run it again with `OUT` set to the bundle folder it printed at the start:

```bash
OUT=runs/bundle_<UTC time> bash experiments/run_bundle_330s.sh ibm_kingston run
```

A step whose job IBM accepted is never submitted again: finished steps are skipped and running ones are waited for. This
also holds after Ctrl-C, a closed terminal or a restart (set the two environment variables again first). Without `OUT` the
script starts a new bundle and spends the QPU time again.

- If it stopped *while submitting* because the connection dropped, look at the jobs page on quantum.cloud.ibm.com first.
  If a new job is listed there although the script has no job id for it, going on would run that step twice.
- If the storage run (step 3) was not submitted yet and the phase calibration is more than 30 min old, resuming measures
  the phases again (~10 s).
- If a job failed on IBM's side, the script stops, renames its folder to `failed_*`, and submits that step again on resume.
- If only an analysis fails, the data are already in the step's `bits.npz`. Steps 3-6 then go on with a warning.

## What each step answers

- **1-3 storage (quantum memory).** Repeats the best Kingston result (70% crossing with Clifford shadows at 132 us,
  95% CI 113-144 us) with more tasks and out to 200 us. Check: `copies_vs_tmem.png`, `summary.md`.
- **4 readout.** The learner data say the extra ~2x loss is an isotropic (gate- or initialisation-type) error and *not*
  readout (`results/noise_gap/summary.md`). Prediction: readout read one at a time, per pair and all 96 together will
  all match the reported values, with no correlated pair flips. The heralded setting measures how often a qubit starts
  in |1>; an initialisation error p per qubit would explain about 4p of extra loss per pair, so p around 0.6% (Kingston)
  would explain the whole gap. If the herald shows much less, the extra error is in the gates.
- **5 crosstalk.** Full-size version of the 12 s test: 16 pairs, packed vs spread. The nested scaling runs already show
  a fixed pair loses only 0.05-0.1% contrast per doubling of n, so the prediction is "no difference beyond ~0.5%".
- **6 scaling.** Repeats n = 2..48 with more snapshots, to see whether the per-pair excess is the same as on
  2026-12-13 (each pair kept its own level for 2 h; we do not know about days).

## After the run

- Storage: `python experiments/ibm_analyze.py RUN_DIR`, then `experiments/ibm_decoders.py` as before.
- Error bars: add the new folders to `experiments/bootstrap_hardware.py` (STORAGE / SCALING / CROSSTALK lists).
- Noise gap: add the new scaling and crosstalk folders to `SOURCES` in `experiments/noise_gap.py` and re-run it.

## If something goes wrong

- `Host not in allowlist` / TLS errors: the machine needs access to `quantum.cloud.ibm.com`, `iam.cloud.ibm.com` and
  `*.cloud-object-storage.appdomain.cloud`.
- `instance not found`: pass the CRN, not the instance name.
- A job fails or is cancelled, or the script stops: see "If it stops partway".
- Quota: the Open Plan window rolls over 28 days; the six steps need ~5.5 min of the 10.
