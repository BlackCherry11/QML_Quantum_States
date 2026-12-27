# QML_Quantum_States

Simulating the quantum-memory learning advantage of Huang, Broughton et al., "Quantum advantage in
learning from experiments", Science 376, 1182 (2022) (arXiv:2112.00778), and studying how it survives a noisy memory: in
simulation, in a proof, and on IBM quantum computers. See `docs/literature_review.md` for background.

## Studies

| Study | Main result | Write-up |
|---|---|---|
| Reproduction | two copies for 70% at any n, against about 1.5 x 2^n for Clifford shadows | below |
| Energy decay (T1) of the stored copy | the advantage survives a decay probability of about 0.5 | `docs/noise_results.md` |
| Threshold theorem | the learner keeps its exponential advantage exactly when the per-qubit rate is above -1 | `docs/threshold_theorem.md`, `docs/theorem_section.pdf` |
| Trained encoders | raise the threshold from 0.5 to 0.76 at n = 10, with free gates | `docs/encoder_results.md`, `docs/novelty_check.md` |
| IBM gate, readout and idle errors | today's error rates allow the advantage up to n = 48 in the model | `docs/hardware_noise_results.md` |
| Runs on ibm_kingston and ibm_fez | the advantage shows on 96 physical qubits and lasts 109 to 132 us of storage | `docs/ibm_run.md`, `docs/kingston_20261226.md` |
| Extra loss on the chips | about 3 to 4% per pair beyond the calibration, not crosstalk; probably the gates | `docs/noise_gap.md`, `docs/kingston_20261226.md` |
| Encoders under Kingston noise | none is worth running on today's chip | `docs/kingston_encoders.md` |
| Decay threshold on ibm_kingston | the chip follows the theorem's rule to about 3%; with flagged decays the advantage grows up to 16 qubits | `docs/decay_threshold_run.md` |
| Plan for the next chip runs | 24-qubit loss run, entangled states, measured single-copy rival, second chip: predictions and costs, nothing sent yet | `docs/january_runs.md` |
| Spin-chain states | large gain over shadow methods, but none over a single-copy learner that knows the model | `docs/physical_states_results.md`, `docs/spin_chain_hardware.md` |

## Task

The state is `rho = (I + a P) / 2^n` with `|a| = 0.95` and an unknown random non-identity n-qubit Pauli `P`.
A learner receives copies of the state, is shown two Paulis (one is `P`, the other a random decoy) and has to say
which one is the true `P`. Guessing gives 50%. We report the number of copies needed to reach 70% (the paper's
level) and 90% accuracy, for n = 2 to 10.

| Learner | Memory | Measurement |
|---|---|---|
| `bell_two_copy` | two copies stored | Bell-basis measurement on each qubit pair |
| `clifford_shadow` | one copy at a time | random Clifford, computational-basis readout (classical shadows) |
| `pauli_shadow` | one copy at a time | random single-qubit Pauli bases (classical shadows) |

## Trained step

For every protocol and every number of copies, a logistic-regression decoder is trained on labelled simulated
experiments and tested on fresh ones. It sees, for each of the two queries, the features `[mean v, (mean v)^2, mean(v^2)/N]`
of the per-snapshot estimates `v`, and the difference of these between the two queries. The decoder has to find out which
statistic carries the signal. A hand-written estimator (mean for Bell, unbiased U-statistic for shadows) is reported next to it.
This is a deliberately small model. It is not the recurrent network of the paper.

## Results (3 seeds, `results/`)

![copies needed vs qubits](results/samples_vs_qubits_70.png)

Mean copies needed (trained decoder):

| n | Bell, 70% | Clifford, 70% | Pauli, 70% | Bell, 90% | Clifford, 90% | Pauli, 90% |
|---|---|---|---|---|---|---|
| 2 | 2.0 | 7.6 | 9.0 | 5.8 | 18.6 | 26.1 |
| 4 | 2.0 | 26.0 | 43.6 | 6.1 | 66.3 | 174.6 |
| 6 | 2.0 | 95.4 | 202.3 | 5.9 | 253.2 | 1165.9 |
| 8 | 2.0 | 404.2 | 875.7 | 6.4 | 1006.2 | 6154.6 |
| 10 | 2.0 | 1590.1 | 3982.3 | 6.3 | 4042.6 | 36147.4 |

What the simulation shows, and what it does not:

- The two-copy learner needs a constant number of copies. Two copies (one Bell snapshot) already give about 72.5% accuracy,
  so the 70% crossing sits at the smallest possible budget and the 70% curve is flat by construction. About 6 copies give 90%.
- Single-copy learners need exponentially many copies: Clifford shadows about 1.5 x 2^n for 70%, Pauli shadows a larger base
  (about 3^(3n/4) scaling). At n = 10 the gap is roughly 800x for 70% and 650x for 90% (Clifford) against the Bell learner.
- The trained decoder matches the hand-derived estimator to within seed spread. It confirms the learner finds the right statistic
  but does not beat it here. The advantage comes from the measurement, not from the ML step.
- The advantage is established here for the noiseless, exactly Bell-measurable case. This matches the paper's simulations and
  theory; it is not a new result. It also says nothing about noisy memory.

## Noisy memory (T1 relaxation of the stored copy)

See `docs/noise_results.md`. Short version: with amplitude damping on the stored copy the advantage survives up to a decay
probability of about 0.5 (0.52 at n = 10 for 70% accuracy, 0.45 for 90%), which is about 0.7 T1 of storage. Thresholds follow a
geometric-mean rule on the channel's Pauli-transfer eigenvalues (0.5 for pure T1, 0.37 for T2 = T1, 0.29 if both copies decay). The
non-unital part of T1 noise does not matter for random Paulis but creates a sign-dependent blind spot for Z-type observables.

![noise threshold vs qubits](results/noise/threshold_vs_n.png)

## Exactness and validation

All numbers come from samplers that are exact in distribution, not from approximate models:

- Bell: explicit sampling from `p(b) = (1 + a^2 s_P(b)) / 4^n`.
- Clifford and Pauli shadows: the per-snapshot statistics reduce to a few categories by symmetry, sampled exactly, so n = 10 is cheap.

`tests/test_validation.py` checks the Bell sampler against an exact 4-qubit density-matrix calculation, the Clifford sampler against
stim's random Clifford tableaux (n = 2, 3), and the Pauli-shadow sampler against an exact density-matrix simulation (n = 2, 3).

## Layout

```
src/qmem/protocols.py   measurement protocols, including NoisyBellTwoCopy (memory channel on the stored copy)
src/qmem/noise.py       single-qubit memory channels as Pauli-transfer matrices (amplitude damping, T1/T2, twirl)
src/qmem/learner.py     features and trainable decoder (swap in other decoders here)
src/qmem/sweep.py       accuracy curves and copies-needed
src/qmem/encoding.py, encoder_sweep.py, train_jax.py    trained encoders for the stored copy
src/qmem/hardware.py, kingston_encoders.py              IBM error model, encoders under it
src/qmem/ibm_run.py, noise_gap.py, decay_run.py         circuits and analysis of the IBM runs
src/qmem/physical.py, chain_run.py                      spin-chain states, in simulation and as chip circuits
experiments/            one script per sweep, IBM job, analysis or figure
tests/                  validation against exact simulation
results/                csv files, plots and raw IBM data
docs/                   one write-up per study
```

## Run

```
pip install -e ".[test]" pandas
pip install jax qiskit qiskit-aer qiskit-ibm-runtime   # encoder training, IBM runs and their tests
python experiments/run_sweep.py      # about 40 s on 4 cores
python experiments/analyze.py
python experiments/run_noise_sweep.py   # about 45 min on 4 cores
python experiments/run_ztype.py
python experiments/analyze_noise.py
pytest
```

## Trained encoders for the stored copy

See `docs/encoder_results.md`. Short version: an encoder/decoder trained from scratch (general unitaries on 2 to 4 qubits, ancilla flag
read by the learner) raises the T1 threshold from gamma* = 0.5 to 0.60 with one ancilla per qubit (it rediscovers dual-rail) and to
0.76 at n = 10 with 2-qubit blocks and 2 ancillas (it finds a single-excitation "one-hot" code), at 2 physical qubits per stored qubit.
At gamma = 0.5 and n = 10 that is 51 copies instead of 931 for 70% accuracy. Encoders without ancillas, and the repetition and [[4,2,2]] codes,
give no useful gain. A per-qubit rate computed from the encoder alone predicts the learning threshold to within 0.02.

![rate vs gamma](results/encoder/rate_vs_gamma.png)

## IBM gate, readout and idle errors

See `docs/hardware_noise_results.md`. Short version: with median IBM calibrations (Heron r2/r3, Eagle r3), compiled native
gates and readout errors, each qubit pair costs a small fixed fraction of the signal (per-qubit rate r = -0.03 on Heron r3,
-0.13 on Eagle), so the two-copy advantage keeps growing with n. Using each chip's best couplers it holds up to n = 48 in the
model (no crosstalk, leakage or drift). Errors could grow 26x (Heron r3) or 7x (Eagle) before it stops growing; readout dominates
the budget. Storage time limits a memory experiment (about 140 us on Heron r3). The compiled one-hot encoder (12 two-qubit gates
each way) helps only after about 35 to 50 us of storage and little overall, because real T2 dephasing is not protected. Readout
mitigation does not change the copies needed. Checked against qiskit-aer density-matrix simulation.

![copies vs n](results/hardware/copies_vs_n_devices.png)

```
pip install qiskit qiskit-aer qiskit-ibm-runtime pandas
python experiments/extract_calibrations.py
python experiments/hardware_rates.py
python experiments/run_hardware_sweep.py --procs 4
python experiments/real_chip_pairs.py
python experiments/analyze_hardware.py
```

## IBM hardware runs (ibm_kingston and ibm_fez, December 2026)

See `docs/ibm_run.md`. The experiment uses n = 4 on the 4 best couplers of an IBM Heron chip, with the stored copy waiting
0 to 300 us. It takes 300 tasks x 64 Bell snapshots per storage time, one shot per random preparation, and 13 PUBs in one
Sampler job. That is about 1.7 min of QPU time, within the free plan's 10 min. The model predicts that the two-copy learner
stops beating noiseless Clifford shadows at 235 to 257 us (70% target) on Heron r3, and at about 190 us on Heron r2
(ibm_kingston). A local noisy simulation of the exact job on fake ibm_boston gives 231 us, against 237 us predicted.

On real ibm_kingston, at zero storage, the two-copy learner reached 70% with 2.0 to 2.5 copies and 90% with 8 to 12. The
noiseless Clifford-shadow learner needs 26 and 69. The stored copy, though, lost its X/Y information within 25 to 50 us,
far faster than T2, with partial revivals. That points to a coherent phase error on idle qubits. Z-type components followed
the model. A Ramsey calibration showed coherent drifts of -12 to +7 kHz on the stored qubits, and the model with these
phases reproduces the collapse. A virtual-Z correction raised the X/Y signal at 25 us from 0.14 to 0.55 and moved the 70%
crossing from below 25 us to 50 to 75 us. One stored qubit with a beating Ramsey signal limits it beyond that. Choosing the stored qubits by a Ramsey screen and
correcting them moved the 70% crossing to 129 us. A no-storage scaling run reached n = 48 (96 physical qubits): 70%
accuracy with 91 copies, where single-copy learners need about 10^14. The measured per-qubit rate is -0.13 (model -0.07). A repeat on ibm_fez gives -0.18 (model -0.09), with 70% at
n = 32 for 39 copies.

A second sitting on ibm_kingston on 26 December repeated this: storage crossing at 109 us (95% CI 103 to 117), and 70% at
n = 48 with 126 copies (95 to 180). See `docs/kingston_20261226.md`. Both chips lose signal about twice as fast as their
calibrations predict. The extra loss is a stable property of each coupler, not crosstalk or initialisation; readout explains
part of it and the rest points to the gates (`docs/noise_gap.md`).

![predicted copies vs storage time](results/ibm_run/predictions/predicted_copies_vs_tmem.png)

```
python experiments/ibm_submit.py --fake FakeBoston --run-local   # dry run, about 35 min on 4 cores
python experiments/ibm_submit.py --backend auto                  # cost and qubit choice on your account, submits nothing
python experiments/ibm_submit.py --backend <name> --submit       # the real run
python experiments/ibm_fetch.py runs/<run folder>
python experiments/ibm_analyze.py runs/<run folder>
```

## Energy-decay threshold on the chip

See `docs/decay_threshold_run.md`. Energy decay of known strength was applied to the stored copy with gates, with the predictions
fixed before the run. At n = 8 the per-qubit rate follows the theorem's log2(1 - gamma) with slope 0.971 (0.966 to 0.975); the 3%
gap is traced to the gates applying slightly less decay than set. The two-copy learner wins at gamma = 0.35 (85 copies, against about 380 for simulated single-copy
shadows) and fails at 0.6. If each decay is flagged, 34 copies are enough at gamma = 0.7. The crossing near 0.5 is
bracketed, not pinned down.

A follow-up measured the growth with size. With half the energy lost and each decay flagged, 16 qubits need 203 copies (144 to
277), against about 97,000 for simulated noiseless single-copy shadows. Without the flag, 1,024 copies are not enough. The flag
comes from reading a helper qubit, so a stored qubit that decays by itself would need an encoding to provide one.

![decay threshold](results/decay_run/kingston_20261227/decay_threshold.png)

![growth with size](results/decay_run/kingston_20261227_size/growth_with_size.png)

## States from physical spin chains

See `docs/physical_states_results.md`. The same learners run on states from small physical experiments instead of the
synthetic random-Pauli states: ground states of transverse-field Ising and disordered XXZ chains, and states after a
quench of a chaotic Ising chain. Task A (which of two equal-weight Pauli strings is a strong correlation of the state):
the two-copy learner needs 2 to 11 copies up to n = 10, against 2^n-like growth for Clifford shadows (270 to 560x more at
n = 10). Its lead over Pauli shadows is exponential on ground states (high-weight correlations) and a constant ~5x after a
short quench (local correlations). Kingston gate and readout noise costs 1.1 to 1.4x; storage time and T1 memory noise
hurt most on the high-weight correlators. Task B (area-law ground state or volume-law thermalized state, from the
half-chain swap test): about 4 copies for the two-copy learner up to 14 qubits, against 35 to 148 for noiseless
randomized measurements.

These gains are over shadow methods that are told nothing about the state. In a later check at n = 8, a single-copy learner that
knows the family and its parameters needed 22 to 28 copies for 90%, against 29 to 127 for the two-copy learner with chip noise.
So this is not an advantage over every single-copy learner (`docs/spin_chain_hardware.md`).

![task A](results/physical/taskA_copies_vs_n.png)

```
python experiments/run_physical.py --task A --seeds 3
python experiments/run_physical.py --task B --seeds 3
python experiments/physical_state_stats.py
python experiments/analyze_physical.py
```
