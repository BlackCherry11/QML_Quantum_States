# Spin-chain states on a chip: why this run is not worth QPU time as posed

Simulation only. Code: `src/qmem/chain_run.py`, `experiments/chain_predict.py`; numbers: `results/chain/predict_summary.csv`.

## The states can be prepared

Two copies of an n-site chain fit on a line of 2n heavy-hex qubits. Swapping the two copies inside each pair (3 CZ) switches
between the even and the odd bonds, and the last swap is free because the Bell measurement does not care which qubit
holds which copy.

| family | layers | CZ gates at n = 4 / 8 / 12 | CZ depth |
|---|---|---|---|
| Ising ground state (variational, h = 1 to 1.6) | 1 | 28 / 60 / 92 | 8 |
| dimerised XXZ ground state (variational) | 2 | 58 / 122 / 186 | 19 |
| kicked Ising quench | 2 steps | 52 / 112 / 172 | 15 |

At n = 8 the one-layer Ising states have fidelity 0.85 (h = 1) to 0.98 (h = 1.6) with the exact ground state, the two-layer dimer states 0.997
or better. Angles are optimised on 8 sites and reused at larger n.

With Kingston's reported errors plus the 0.8% wrong-start error, the two-copy learner still reaches 70% with about 5 copies
at n = 8 on both ground-state families. If the extra loss of December came from the CZ gates instead (about 3% per pair), the
dimer states would be out of reach.

The heralded readout of 2026-12-26 found only about 0.06% of qubits starting in |1>, so the extra loss does point to the gates. That
makes the pessimistic case the likely one: at n = 8 the predicted two-copy signal falls to 0.17 (Ising) and 0.04 (dimer), and the
Ising cost rises to 47 / 338 copies.

## But the advantage is not over every single-copy learner

Copies for 70% / 90% at n = 8 (24 states, 100 queries each, one seed). The two-copy column has the chip noise. The single-copy columns are noiseless.

| family | two-copy, chip noise | Clifford shadows | Pauli shadows | single-copy, told the family |
|---|---|---|---|---|
| Ising | 5 / 29 | 485 / 1552 | 142 / 911 | 10 / 22 |
| dimer | 5 / 32 | 334 / 965 | 1061 / 8666 | 14 / 28 |
| quench | 16 / 127 | 1127 / 3759 | 120 / 488 | 2 / 27 |

The last column is a learner that knows the family and its parameters but not the local spin axes, which were randomised on
every site. It finds the axes from random Pauli shots and then computes the answer. It needs no quantum memory and wins at 90%
on every family. Told the same facts, the noisy two-copy learner needs 7 / 16, 8 / 16 and 4 / 32 copies, so the gap is at most
about a factor of two.

Without random axes the task is easier still: the strong correlators are nearly the same strings for every state, so a learner
can name them with no copies at all (found independently in the project's paper review). Even with random axes, the support of a
string gives some of the answer away: ranking by the training states alone scores 49% (Ising), 71% (dimer) and 97% (quench).

This is expected in principle. Li, Ye and Deng (arXiv 2612.11662) prove that for one-dimensional fixed-depth sources with any
constant noise, polynomially many single-copy measurements match any multi-copy learner. Short circuits are also what the chip
can run. So a spin-chain run can support "beats shadow methods that are told nothing about the state", and cannot support an exponential
advantage on physical states.

## What a useful version needs

- Claim only the structure-agnostic comparison, and report the structure-aware learner beside it; or
- a two-dimensional source of the kind used by Li, Ye and Deng, where single-copy hardness is proved at constant depth.
  Their Bell test has a noise threshold near 9e-4 per location, below today's Heron error rates.

## Limits of this check

n = 4 and 8 only, one seed. Noise is stochastic Pauli error; coherent errors and crosstalk are left out. The structure-aware learner
is told the exact parameters, which flatters it. The random-axis step is ours, not part of the earlier physical-states study.
