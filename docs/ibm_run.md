# IBM hardware run: two-copy learner with a stored copy

This is the hardware experiment recommended by study 3 (`docs/hardware_noise_results.md`). It runs the two-copy Bell
learner on an IBM Heron chip at n = 4, with copy B stored for 0 to 300 us. It measures where the learner stops beating
the best single-copy learner (noiseless Clifford shadows). Everything up to submission is ready and checked end to end
on a local noisy simulation. **First hardware run: ibm_kingston, 2026-12-13 (results below).**

## Hardware results: ibm_kingston, 2026-12-13

There were two jobs on the same 4 couplers (148-149, 15-14, 94-95, 20-21; stored copy on 149, 14, 95, 21) with the same
tasks and preparations. The first had no dynamical decoupling, the second used XpXm decoupling (`--dd`). Each used
124 s of QPU time, against 102 s estimated. Data, summaries and plots are in `results/ibm_run/kingston_20261213/`.

![signal by Pauli type](../results/ibm_run/kingston_20261213/signal_by_type.png)

**1. With no storage, the memory advantage shows up clearly on the hardware.** At `t_mem = 0`, using the decoder
trained only on simulation:

| | copies for 70% | copies for 90% |
|---|---|---|
| two-copy, hardware, no DD | 2.5 | 12.4 |
| two-copy, hardware, DD | 2.0 | 8.4 |
| two-copy, model prediction | 2.0 | 7.2 |
| single-copy Clifford shadows, noiseless simulation | 26 | 69 |

That is a 10 to 13x fewer copies at 70% and 5.5 to 8x fewer at 90%, against a single-copy learner given perfect
hardware. The measured signal is 0.69 (no DD) and 0.78 (DD), against 0.84 predicted.

**2. Storage is much worse than the model predicts, and only for X/Y components.**

- When the unknown Pauli has only Z and I, the stored copy holds Z eigenstates. The signal then follows the model's
  T1 prediction within error bars, out to 300 us (left panel, no DD).
- When the Pauli has an X or Y, the signal falls to 0.14 to 0.24 at 25 us and to zero by 50 us. The model predicts
  0.70 and 0.59. That is far faster than the calibrated T2 of the stored qubits (430 to 540 us, echo).
- Weight-1 Paulis partly come back at 150 to 200 us (+0.2 to +0.3). Decay cannot do that, but a coherent phase can.
  So the likely cause is a coherent phase on the stored qubits: a frequency offset from the drive frame, or ZZ coupling
  to neighbours, of order a few kHz. Plain T2 decay is ruled out.
- XpXm decoupling raises the signal at 0 us, but it does not rescue X/Y storage. It also makes the Z-type decay
  faster. One possible reason is that synchronised pulses on neighbouring qubits do not cancel ZZ between them, and
  each pulse adds error.

**3. Measured crossing with Clifford shadows:** below 25 us without DD and between 25 and 50 us with DD (70% target).
The model predicted 205 us for these qubits.

**What this means.** At zero storage, the hardware advantage at n = 4 is real. With storage, what limits it on today's
chips is a coherent phase error on idle qubits, not T1 or T2. Study 3's model left this out. It also suggests a fix that
costs almost nothing: measure each stored qubit's phase against time (a Ramsey-type check, about 20 s of QPU), then
undo it with a virtual Z rotation, which needs no extra pulse. Or learn the correction from data, as a calibration step
for the decoder. Staggered decoupling, which pulses neighbouring qubits at different times, is the other option to
test.

### Follow-up the same day: phase calibration and correction

These runs used the same qubits and tasks. A Ramsey-type calibration (`experiments/ibm_phase_cal.py`, 13 s of QPU)
put each stored qubit in |+>, let it wait 0 to 300 us, and read it along X and Y. The run with the correction then
used 124 s. Data are in `results/ibm_run/kingston_20261213/{phase_cal,corrected}`.

![phase calibration](../results/ibm_run/kingston_20261213/phase_cal/phase_cal.png)

- **The collapse was a coherent phase.** The stored qubits drift by -11.6, +7.4, -1.2 and +5.3 kHz from their drive
  frames, steadily (phase linear in time, residual 0.07 to 0.08 rad). The exception is q149 (0.32 rad).
- **The model plus these phases reproduces the morning's uncorrected X/Y data** at every storage time, including the
  revival at 150 us (0.043 predicted vs 0.053 ± 0.010 measured). Nothing was fitted to the run itself.
- **Free-decay T2\*** is 358 to 447 us on three of the stored qubits, close to their echo T2. q149 is different. Its
  Ramsey contrast oscillates (0.64 at 25 us, 0.36 at 50 us, 0.63 at 75 us), which points to two frequencies, as from a
  coupled two-level defect or charge-parity switching. A fixed phase correction cannot undo that.
- **Correction result** (virtual RZ after the delay, no extra pulses), for X/Y-type Paulis:

  | storage | uncorrected | corrected | model with measured contrast | ideal model |
  |---|---|---|---|---|
  | 0 us | 0.69 | 0.80 | 0.84 | 0.84 |
  | 25 us | 0.14 | 0.55 | 0.54 | 0.70 |
  | 50 us | -0.02 | 0.23 | 0.35 | 0.59 |
  | 100 us | -0.05 | 0.08 | 0.33 | 0.42 |

  At 25 us the correction recovers all the signal the measured contrast allows. From 50 us on it falls short, mainly
  because of q149 and some drift between calibration and run.
- **Crossing with Clifford shadows (70%)** moved from below 25 us to 50 to 75 us. For 90% it is now 25 to 50 us. At
  0 us the corrected run reaches 70% with 2.0 copies and 90% with 7.9 copies, against a prediction of 7.2.

Next step: choose the stored qubits by a Ramsey screen (stable phase, high contrast) instead of by reported T2, which
would avoid qubits like q149. Or swap roles on the 148-149 pair so that 148 stores the copy.

### Re-analysis with calibration-aware decoders (no QPU time)

`experiments/ibm_decoders.py` scores each query by a likelihood ratio, `sum log(1 + s_Q v_Q)`. Here `s_Q` is the
signal expected if Q were the unknown Pauli. The decoders differ only in where `s_Q` comes from:

- **model:** the calibration-sheet model.
- **ramsey:** the model plus the measured phase and contrast of each stored qubit. It uses no hardware labels.
- **learned:** one factor per pair and Pauli type, fitted on hardware tasks with known answers. It uses 5-fold
  cross-validation, so every task is scored by factors fitted on other tasks. The factors may be negative, so a phase
  that flips the sign of the signal is learned from data.

Results are in `results/ibm_run/kingston_20261213/decoders/`.

| run | decoder | 70% crossing | copies for 70% at 25 / 50 us |
|---|---|---|---|
| no DD | mean | below 25 us | not reached / not reached |
| no DD | ramsey | 21 us | 40 / 36 |
| no DD | learned | 21 us | 40 / 41 |
| DD | learned | 25 to 50 us | 14 / not reached |
| phase-corrected | mean | 50 to 75 us | 3.7 / 22 |
| phase-corrected | learned | 57 us | 3.5 / 15.5 |

- On the uncorrected data, the decoders that know or learn the phase turn "never reaches 70% within 128 copies" into
  about 40 copies at 25 to 50 us. That is still worse than Clifford shadows (26).
- On the corrected data, the learned decoder saves about 30% of the copies at 50 us and moves the crossing from 50-75
  us to 57 us.

This is the expected limit, not a weakness of the decoder. A phase `theta` on the stored qubit turns the X/Y part of
the stored state partly into a component (`X_A Y_B`) that the Bell basis never measures. The data keep only a factor
`cos(theta)`, and no post-processing can recover the rest. So the phase has to be undone in the circuit, before the
Bell measurement, as the virtual-Z correction does. Training then adds a modest gain on top.

### Scaling run and screened storage run (same afternoon, 137 s of QPU)

**Scaling, no storage** (`experiments/ibm_scaling.py`, one job, 67 s). The pairs are nested: the best 48 couplers,
ranked with no storage, and size n uses the first n. There are 300 tasks per size. Results are in
`results/ibm_run/kingston_20261213/scaling/`.

![scaling](../results/ibm_run/kingston_20261213/scaling/scaling.png)

| n (physical qubits) | signal meas / pred | copies 70% meas / pred | copies 90% meas / pred | Clifford 70% / 90% |
|---|---|---|---|---|
| 2 (4) | 0.83 / 0.88 | 2.0 / 2.0 | 7.5 / 6.1 | 8 / 19 |
| 4 (8) | 0.75 / 0.86 | 2.2 / 2.0 | 9.9 / 6.9 | 26 / 69 |
| 8 (16) | 0.66 / 0.81 | 2.7 / 2.0 | 13.7 / 8.5 | 416 / 1,030 |
| 12 (24) | 0.55 / 0.76 | 3.5 / 2.2 | 18.4 / 9.6 | 6,400 / 16,000 |
| 16 (32) | 0.49 / 0.70 | 4.6 / 2.3 | 25 / 11 | 1.0e5 / 2.7e5 * |
| 24 (48) | 0.36 / 0.60 | 8.8 / 3.2 | 51 / 17 | 2.7e7 / 6.8e7 * |
| 32 (64) | 0.24 / 0.50 | 18.5 / 4.7 | 125 / 25 | 6.8e9 / 1.8e10 * |
| 48 (96) | 0.11 / 0.30 | 91 / 13 | not reached / 69 | 4.5e14 / 1.1e15 * |

\* Clifford numbers above n = 12 extrapolate the simulated `1.59 x 2^n` (70%) and `4.06 x 2^n` (90%) laws. Huang et al.
prove that any single-copy learner needs exponentially many copies.

On real hardware, the measured per-qubit rate is `r = -0.13` against `-0.07` predicted from the calibration. The
learner loses signal about twice as fast per pair as the model says, probably from crosstalk across the many
simultaneous pairs, readout crosstalk and drift. Even so, `r` is far from -1, and at 96 physical qubits the two-copy
learner reaches 70% with 91 copies.

**Ramsey screen and corrected storage** (`experiments/ibm_screen.py`, 8 s; phase calibration 7 s; storage run 0 to 150
us, 55 s). The screen tried 16 couplers in both orientations and picked the stored qubits with the steadiest phase.
The chosen qubits were 21, 28, 33 and 95, whose contrast stays at 0.55 or above up to 150 us. These qubits were then
recalibrated and corrected. Results are in `results/ibm_run/kingston_20261213/{screen,phase_cal_screened,screened_corrected}/`.

| storage | X/Y signal meas / pred | copies 70% | copies 90% |
|---|---|---|---|
| 0 us | 0.79 / 0.83 | 2.0 | 8.8 |
| 50 us | 0.44 / 0.56 | 5.7 | 39 |
| 100 us | 0.24 / 0.38 | 17.5 | not reached |
| 150 us | 0.18 / 0.26 | 41.5 | not reached |

- **70% crossing with Clifford shadows: 129 us**, against below 25 us uncorrected and 50 to 75 us with the first
  correction. The model predicts above 150 us for these qubits.
- **90% crossing: 64 us.**
- The X/Y signal is now 70 to 80% of the model at every storage time. Z-type Paulis match the model.
- q21 drifted from +5.3 to +2.0 kHz in 40 minutes. The phase calibration has to be taken right before the run.

### Second chip: ibm_fez scaling (50 s of QPU)

This ran on the same day with the same code, 250 tasks, n = 2 to 48. At submission, Fez had the better live
calibration of the two remaining chips (summed predicted rate over 48 pairs: -4.4 for Fez vs -5.4 for Marrakesh).
Results are in `results/ibm_run/fez_20261213/scaling/`. The comparison figure is
`results/ibm_run/scaling_two_chips.png`.

![two chips](../results/ibm_run/scaling_two_chips.png)

| n | Fez copies 70% / 90% | Kingston copies 70% / 90% |
|---|---|---|
| 4 | 2.0 / 8.5 | 2.2 / 9.9 |
| 8 | 2.5 / 12 | 2.7 / 13.7 |
| 16 | 4.7 / 30 | 4.6 / 25 |
| 32 | 39 / 212 | 18.5 / 125 |
| 48 | 69% at 256 copies (not reached) | 91 / 82% at 256 copies |

The measured per-qubit rate is -0.18 on Fez (model -0.09) and -0.13 on Kingston (model -0.07). Both chips lose signal
about twice as fast per pair as their calibrations predict, so this is systematic, not a quirk of one chip. The
likely causes are crosstalk between simultaneous pairs, readout crosstalk and drift, all missing from the model. On
both chips, the two-copy learner's cost grows slowly. The single-copy cost grows as 2^n.

### Crosstalk test (preliminary, 12 s of QPU)

This was a small test, run with the quota left. A full-size version is planned after the quota refills (around
2027-01-10). `experiments/ibm_crosstalk.py` ran n = 8 on ibm_kingston, no storage, 250 tasks x 64 snapshots, with the
same tasks in two layouts:

- **packed:** every pair touches another pair.
- **spread:** no pair is a neighbour of, or shares a neighbour with, another pair.

Data are in `results/ibm_run/kingston_20261213/crosstalk/`.

| layout | signal meas / pred | ratio (68% CI) | per-pair extra factor | copies 70% / 90% |
|---|---|---|---|---|
| packed | 0.638 / 0.778 | 0.820 (0.811-0.828) | 0.975 | 2.6 / 14.7 |
| spread | 0.654 / 0.809 | 0.809 (0.801-0.817) | 0.974 | 2.7 / 12.7 |

- Both layouts lose the same fraction relative to their own prediction. So **crosstalk between neighbouring pairs is not
  what makes the chip lose signal twice as fast as the model.** It is an extra loss of about 2.5% per pair, present
  wherever the pair sits.
- Per-pair factors fitted from the data are 4 to 5% below the model for Z-type Paulis and X/Y Paulis alike. A phase or
  dephasing error would hit only X/Y, so it is not that. This points to readout and gate errors being larger than
  reported, or to crosstalk from reading out all qubits at the same time. Both layouts read out 16 qubits at once, so
  the test cannot rule out the second.
- Two pairs appear in both layouts. 45-44 does a little worse when packed (0.94/0.95 vs 0.97/0.98) and 68-69 does not.
  This is too few pairs to conclude anything.
- Next (after the refill): a readout-only calibration of the same qubits, measured one at a time and all together, to
  separate the reported readout error, simultaneous-readout crosstalk and gate error.

## What the run does

- **Task.** Same as in the rest of the repo: `rho = (I + a P)/2^n`, `a = ±0.95`, unknown random Pauli `P`. The learner
  sees two candidate Paulis and has to say which one is `P`. n = 4, 300 tasks.
- **One shot = one Bell snapshot = two copies.** Copy B gets a random product state of the `rho` ensemble (one `U(θ, φ)`
  per qubit), then waits `t_mem`. Copy A gets its own random product state right before the measurement. Then every pair
  gets CX, H and is read out. Compiled on Heron this is 28 SX, 4 CZ and 8 measurements. That matches the gate count
  study 3's model charges.
- **Why parameters.** Every shot needs a new random product state. So each storage time is one circuit with 16
  parameters, and the Sampler PUB binds 300 tasks x 64 snapshots = 19,200 rows with `shots = 1`. IBM does not accept
  the delay itself as a parameter, so there is one PUB per storage time. All 13 PUBs go in **one job**.
- **Storage times.** 0, 25, ..., 300 us (13 values). This is wider than the 0 to 200 us that study 3 suggested (see
  below).
- **Qubits.** The script reads the backend's calibration at submission time. It ranks every coupler by its predicted
  information rate at 100 us of storage and picks the best 4 as a matching. Inside each coupler, the qubit with the
  longer T2 stores copy B. Ranking at 100 us rather than at 0 us favours long T2, because storage time is what limits
  this run.
- **Learner (the ML step).** A logistic decoder (`qmem.learner`) is trained **only on simulated data** from the model,
  with the same calibration and storage time. It is then applied to the hardware bits. This is the same set-up as the
  paper, where the network is trained on simulation and used on hardware data. The untrained "larger mean" estimator is
  reported next to it.
- **No error suppression.** Dynamical decoupling and twirling are off, as in the model. `--dd` turns on XpXm
  decoupling for a second, optional job (see "Risks").

## Predictions

These come from the exact pair-channel model of study 3, with per-qubit calibration of the 4 chosen couplers. They use
the calibration snapshots in qiskit-ibm-runtime 0.52.1 (Boston/Pittsburgh/Kingston April 2026, Fez Feb 2025).
"Crossing" is the storage time at which the two-copy learner needs as many copies as noiseless Clifford shadows
(26 copies for 70%, 69 for 90%, at n = 4).

![predicted copies vs storage time](../results/ibm_run/predictions/predicted_copies_vs_tmem.png)

| chip | rate at 0 us | rate at 150 us | crossing, 70% | crossing, 90% |
|---|---|---|---|---|
| ibm_pittsburgh (Heron r3) | -0.03 | -0.67 | 257 us | 167 us |
| ibm_boston (Heron r3) | -0.03 | -0.72 | 235 us | 155 us |
| ibm_kingston (Heron r2) | -0.07 | -0.86 | 193 us | 127 us |
| ibm_fez (Heron r2) | -0.06 | -1.50 | 110 us | 71 us |

The crossings are later than study 3's ~150 us. That number used median qubits and the asymptotic rate `r = -1`. Here
we pick qubits with long T2, and n = 4 has its own constant factors. At n = 4 the 70% crossing falls where the per-qubit
rate is about -1 to -1.1. 128 copies per task are enough to locate the 70% crossing on every Heron chip and
the 90% crossing on all of them. Full tables are in `results/ibm_run/predictions/<chip>/summary.md`. Those folders use
256 snapshots only to draw complete curves; their QPU estimate does not apply to the planned run.

## Dry run (local noisy simulation of ibm_boston)

`python experiments/ibm_submit.py --fake FakeBoston --run-local` runs the exact PUBs the real job would get on
qiskit-aer. It uses a noise model built by Aer from the same calibration snapshot: gate errors, thermal relaxation
during gates and delays, and readout errors. That noise model is built independently of ours. Then
`ibm_analyze.py` processes the bits as it would process hardware data. It took 36 min on 4 cores. The results are in
`results/ibm_run/dry_run_fake_boston/`.

![dry run copies vs storage time](../results/ibm_run/dry_run_fake_boston/copies_vs_tmem.png)

- The measured signal (mean Bell estimate of `tr(P rho)^2`) matches the prediction at every storage time, within
  about 1 standard error (for example 0.865 ± 0.004 vs 0.863 at 0 us, 0.352 ± 0.010 vs 0.348 at 150 us). The decoy
  stays at 0. So the bit order, the parameter binding, the delays and the bit-to-estimate mapping are right.
- Crossing with Clifford shadows: **70% at 231 us measured vs 237 us predicted, 90% at 150 us vs 153 us.**
- The decoder trained on simulation works on the simulated "hardware" bits as well as the mean estimator does.

This checks the pipeline and the model against Aer. It does not check the physics of a real chip, because Aer uses
the same kind of Markovian noise.

## QPU time

IBM's estimate is about 2 s per job plus `(rep_delay + circuit duration)` per execution (shots x bindings).
`rep_delay` is 250 us by default.

| run | executions | estimate |
|---|---|---|
| planned (300 tasks x 64 snapshots x 13 storage times) | 249,600 | **1.7 min** |
| same with `--dd` (second job) | 249,600 | about 1.7 min |

The Open Plan gives 10 min per rolling 28 days. So the main run, a DD run and one repeat fit in one window. The
script refuses to submit above `--max-minutes` (default 8). The real usage is saved by `ibm_fetch.py`.

## How to submit (with your own IBM account)

1. Create an IBM Quantum Platform account at quantum.cloud.ibm.com. Create an Open Plan instance (us-east) and copy
   its CRN, then create an API key.
2. Install and save the account once:

   ```
   pip install -e ".[hardware]"
   python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token='YOUR_API_KEY', instance='YOUR_CRN', set_as_default=True)"
   ```

   (Or set `QISKIT_IBM_TOKEN` and `QISKIT_IBM_INSTANCE` instead of saving.)
3. Check the cost and the chosen qubits. This submits **nothing**:

   ```
   python experiments/ibm_submit.py --backend auto
   ```

   `auto` tries every QPU your plan can use and picks the best predicted one. You can also name one, for example
   `--backend ibm_kingston`. This writes a run folder `runs/<backend>_<time>/` with the tasks, the calibration of the
   chosen qubits and the predictions for that day.
4. Submit:

   ```
   python experiments/ibm_submit.py --backend <name> --submit
   ```

   This sends one job in job mode (no session needed) and saves the job id in the run folder. Optionally, run a second
   job with `--dd`. If IBM rejects the payload as too large, add `--job-per-tmem` to send 13 small jobs (about 2 s more
   each).
5. When the job is done (queue time varies from minutes to hours):

   ```
   python experiments/ibm_fetch.py runs/<run folder>
   python experiments/ibm_analyze.py runs/<run folder>
   ```

   This gives `summary.md`, `signal.png`, `copies_vs_tmem.png` and `accuracy_curves.png`: measured vs predicted, with
   bootstrap error bars.

## Risks and what to look at first

- **Calibration drift.** The prediction uses that day's calibration (it is saved with the run). If the signal at 0 us
  is off, look at readout first. It is most of the error budget at 0 us.
- **T2 echo vs free decay.** IBM reports a Hahn-echo T2. A qubit idling without decoupling decays with the free
  (Ramsey) T2*, which is often shorter, and also sees TLS and crosstalk noise. So the real signal may fall faster than
  predicted at long storage times, mainly for X/Y-type Paulis. The `--dd` job checks this directly. If DD moves the
  crossing out a lot, that is a result in itself: the cheapest memory protection beats the trained encoders here.
- **Which chips the Open Plan offers** changes over time. `--backend auto` handles this. On Heron r2 (Kingston), the
  crossing is predicted near 190 us, still inside the sweep.
- **Crosstalk and leakage** are not in the model. The 4 pairs run in parallel, and any extra loss shows up as a lower
  signal at 0 us.

## Files

```
src/qmem/ibm_run.py              qubit choice, circuits, preparations, prediction model, analysis
experiments/ibm_submit.py        build, cost, dry-run or submit
experiments/ibm_fetch.py         download results of a submitted job
experiments/ibm_analyze.py       measured vs predicted curves, copies needed, crossing
experiments/ibm_predictions_plot.py  the multi-chip prediction figure
tests/test_ibm_run.py            preparation ensemble = rho, noiseless circuit gives the clean learner, model sanity
results/ibm_run/                 predictions for 4 chips, dry run on fake Boston
```

## Update 2026-12-15: what the 2x extra loss is

`docs/noise_gap.md` analyses every run above with no new QPU time. The extra loss is not crosstalk, readout crosstalk,
drift or leakage. It is an isotropic error of about 3% (Kingston) and 4% (Fez) per pair, local to each pair, steady for
hours and absent from the reported calibration: a gate error about 13x the reported CZ error, or qubits starting in |1>
about 0.8-1% of the time. Bootstrap error bars for the numbers on this page are in `results/ibm_run/bootstrap/`. The
next hardware batch (readout calibration with herald, full crosstalk, scaling repeat) is in `docs/runbook_330s.md`.

## Update 2026-12-26: second sitting on ibm_kingston

Storage, readout calibration and scaling repeated after 13 days: `docs/kingston_20261226.md`.
