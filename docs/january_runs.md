# The next 20 minutes on IBM chips: ranked plan

Prepared 27 December 2026. Everything here was rehearsed on calibration snapshots of the chips; nothing has been sent to IBM. The core
plan takes about 390 of the 1,200 seconds, the optional run 150 more. At least 660 seconds stay free for a repeat of whatever turns out to matter most.

## Ranked runs

"Billed" is 1.25 times the estimate; past runs billed 1.18 to 1.2 times. Every job is 8 to 38 s, because a 145 s job was cancelled on 27 December and still billed.

| rank | step | chip | jobs | billed | what the paper could say if it works |
|---|---|---|---|---|---|
| 1 | `loss24` | Kingston | 4 | 106 s | With half the stored energy lost and each loss flagged, 24 qubits need about a thousand copies. Any method without quantum memory needs at least 3.2 million, by proof, not simulation. |
| 2 | `pairs_a` | Kingston | 4 | 39 s | The advantage holds for states that are verified to be entangled, up to 32 qubits. |
| 3 | `single_a` | Kingston | 2 | 33 s | The rival without quantum memory was measured on the same chip (2 to 8 qubits), not only simulated. |
| 4 | `size_b` | Fez | 2 | 67 s | The flagged-loss result repeats on a second chip, up to 16 qubits. |
| 5 | `pairs_b` | Fez | 4 | 39 s | The entangled-state result repeats on a second chip. |
| 6 | `single10_a` | Kingston | 4 | 72 s | The measured rival's cost keeps growing as predicted at 10 qubits. |
| 7 | `single_b` | Fez | 2 | 33 s | The rival is measured on both chips. |
| | **core total** | | 22 | **389 s** | |
| 8, optional | `threshold_b` | Fez | 3 | 148 s | The loss rule holds on a second chip, with more points near the 50% limit. |

With two accounts of 10 minutes: the Kingston steps (250 s) on one, the Fez steps (139 s, or 287 s with the optional one) on the other.

## Not worth chip time: detecting losses during real storage

This was the most wanted run, so it was checked block by block instead of with chip averages (`experiments/flag_storage_scan.py`,
`results/flag_storage/scan.json`), with a perfect echo assumed in its favour.

- Storing one qubit in two (dual-rail) flags every loss, but pays only if both qubits have T2 above 4/3 of T1. That holds for 0 of 131 couplers on
  the Kingston snapshot, 0 of 123 on Fez and 1 of 117 on Marrakesh.
- The better code (1.5 logical qubits on 3) beats storing the copy bare on the same block after 100 to 150 us, but only because the block contains poor qubits.
  Four good qubits stored bare beat the best blocks at every storage time at which the learner still has an advantage, on all three chips, with reported errors and with 2.3 times those errors.

So on these chips a flag for natural decay costs more than it gives. The paper should keep saying that the losses were applied by gates.
The snapshots are from April 2026 (Kingston) and February 2025 (Fez, Marrakesh); the scan can be repeated on a live calibration for free.

## Predictions

Copies for 70% accuracy at the three noise levels, from the compiled circuits (`results/january/rehearsal.json` has all intervals). ">" means not reached with
the copies taken. The predictions that count are written by `prepare` from the live calibration on the day, and must be committed before sending.

**1. `loss24`** (24 lines A-B-E, 72 qubits, 64 tasks x 2,048 snapshots, flag used). Levels: reported errors / plus 0.8% wrong starts / plus 3% per CZ.

| decay | n = 12 | n = 24 | proven single-copy minimum, n = 24 |
|---|---|---|---|
| 0.35 | 8 / 17 / 38 | 101 / 302 / 1,573 | 3.2 million |
| 0.5 | 16 / 34 / 111 | 430 / 1,225 / > 4,096 | 3.2 million |

The run of 27 December at n = 16 landed near the middle level (203 copies measured, 176 predicted), so the middle column is the expected one.
The upper end of its interval at decay 0.5 (675 to 3,084) is close to the 4,096 copies taken. Decay 0.35 is the safety net. **Counts against us:** decay 0.35 at n = 24 not reached.

The minimum is 0.192 (2^n + 1) copies, for any adaptive single-copy learner with perfect copies (Huang et al. 2022, Theorem 7, restated for our signal strength in the
corrected converse note).

**2, 5. `pairs`** (16 lines of four, 64 qubits). Levels: reported errors / plus 1.5% per CZ / plus 3% per CZ.

| | n = 2 | n = 4 | n = 8 | n = 16 | n = 32 |
|---|---|---|---|---|---|
| Kingston | 2.4 / 2.7 / 3.0 | 2.2 / 3.0 / 3.7 | 2.5 / 4.9 / 12 | 3.9 / 19 / 75 | 9.4 / 164 / > 1,536 |
| Fez | 2.1 / 2.4 / 3.1 | 2.0 / 2.6 / 3.9 | 2.5 / 5.5 / 13 | 4.6 / 20 / 105 | 15 / 362 / > 1,536 |
| Clifford shadows, noiseless | 7.5 | 25 | 380 | 97,000 | about 7e9 (extrapolated) |

Entanglement witness on Kingston (above 1 is impossible without entanglement): n = 16 mean 2.07 / 1.83 / 1.63, all 32 prepared states above 1 by 3 standard errors at every level;
n = 32 mean 1.56 / 1.22 / 0.95. **Counts against us:** n = 16 not reached, or the n = 16 witness not above 1. At the third level n = 32 fails on both counts, so n = 32 may not work.

**3, 6, 7. `single`** (random Pauli basis on every qubit, 48 qubits). Levels: reported errors / plus 1% flips per qubit.

| | n = 2 | n = 4 | n = 6 | n = 8 | n = 10 |
|---|---|---|---|---|---|
| Kingston | 8 / 8 | 32 / 34 | 129 / 143 | 671 / 796 | 4,606 / 5,588 |
| Fez | 7 / 7 | 28 / 31 | 170 / 186 | 655 / 731 | |
| same method, noiseless | 6.9 | 28 | 129 | 591 | 2,824 |

The n = 10 interval is wide (2,677 to 7,570). **Counts against us:** measured costs clearly below the noiseless ones; the reference would then be wrong.

**4. `size_b`**, flag used, decay 0.5: n = 8 7 / 12 / 23, n = 16 72 / 210 / 1,024. Flag ignored: n = 8 478 / 742 / > 1,024, n = 16 not reached.
**Counts against us:** n = 16 with the flag not reached.

## The entangled states

Code: `src/qmem/pair_states.py`. The states used so far, (I + aP)/2^n, are mixtures of product states. The new ones are

    rho = (I + aP)(I + bQ)/2^n,   P and Q commuting Paulis, a, b = +-0.95.

The sites come in pairs, and on some pairs P and Q anticommute on both sites. Cut the qubits so that one such pair is split and the others are not. Up to local unitaries on the two sides, rho is
then a Bell pair of fidelity 0.95 and otherwise random noise, so it is entangled. For any state without entanglement across that cut |<P>| + |<Q>| + |<PQ>| is at most 1. The run measures this sum
on the prepared copies, without readout correction.

The question is unchanged: is P or a decoy R carried by the state? The rule for drawing Q makes P, Q and PQ each uniform over all Paulis of every pair (exact, tested), before
discarding draws with no anticommuting pair. That keeps the task exponentially hard without quantum memory:

- Averaged over the four signs, minus the log of the likelihood ratio of one outcome is at most 1.5 (p^2 + q^2 + r^2), where p, q, r are the values of P, Q, PQ
  on the measured state. This inequality was checked by computer in double precision, not proved by hand.
- Each of p^2, q^2, r^2 averages to 2^-n over the uniform Paulis; discarding draws raises this by at most 1/(1 - 0.75^(n/2)).
- As in the product-state proof this gives N >= 0.0496 (1 - 0.75^(n/2)) 2^n: 9 copies at n = 8, about 2,900 at n = 16 and 2.1e8 at n = 32. At n = 8 the
  comparison still rests on simulated and measured rivals. Redrawing a decoy that equals P, Q or PQ changes N by less than 0.1% from n = 8 on.

The bound holds for a learner that is not told Q. It was derived twice in separate checks, but no person has read the proof yet; keep that caveat beside the number.

**What it does not show.** The entanglement of each state is one encoded Bell pair, not many-body entanglement, and the states are designed, not physical.

## The measured rival

Code: `src/qmem/single_copy_run.py`. Each copy is measured on its own in a random Pauli basis on every qubit. There are no two-qubit gates, so gate errors hardly touch
it, and it runs on 48 qubits chosen by the same rule. It costs 1.6 times more copies than global Clifford shadows at n = 8 (591 against 380, noiseless), so the paper should show three lines: this one measured, Clifford shadows
simulated, and the proven minimum. A measured global Clifford version would need many two-qubit gates at n = 8, and gate errors would only make the rival look worse.

## How to run it

```bash
export QISKIT_IBM_TOKEN=...  QISKIT_IBM_INSTANCE=...        # never in a file
python experiments/january_runs.py prepare --steps loss24 pairs_a single_a single10_a     # free, about 5 minutes
git add -f runs/january && git commit -m "Predictions for the January runs"               # before sending
python experiments/january_runs.py go --budget 300 --steps loss24 pairs_a single_a single10_a
```

`go` sends one job at a time, keeps 20 s on the account, stops at the first failed or cancelled job and never sends a job twice. After an interruption, run the same line again.
Expect 15 to 30 minutes of waiting per job, so the core plan takes most of a day.

Checks: `tests/test_pair_states.py`, `tests/test_single_copy_run.py`, `tests/test_january_runs.py` (budget and stop rules), and `tests/test_ibm_compare.py`, which sends the
compiled circuits through IBM's local sampler and reads them back.

## Limits of the rehearsal

- Noise is stochastic and does not depend on the gate angles; crosstalk, drift and coherent errors are left out.
- The swap in the entangled circuits puts 3.5 CZ on every site, against 1 in earlier Bell runs. How the measured extra error adds up over them is a guess, hence the wide range.
- Qubit choice on Fez uses coupler errors measured on 13 December.
- `loss24` uses 24 separated lines, close to the most Kingston allows; the last ones are about twice as bad as the first.
- Shots used to calibrate the decoders come from the same jobs and are not counted as copies.
