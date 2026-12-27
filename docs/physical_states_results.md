# Two-copy learning on states from physical spin chains

Simulation only, no QPU time. The comparison here is with shadow methods that are told nothing about the state. A single-copy
learner that knows the family closes the gap, see `docs/spin_chain_hardware.md`.

## Why this study

Every earlier study used the states of Huang et al. (Science 2022): rho = (I + a P)/2^n with a random Pauli P.
Those states are chosen to make the separation clean, and a fair objection is that we made the data. Here the copies
come from small physical experiments instead: ground states of spin chains and states after a quench, computed
exactly (statevector, up to 14 qubits). The learning tasks are posed on those states, and the labels come from the
physics, not from a planted Pauli.

The same learners are compared as before:

* **Two-copy (quantum memory).** Two copies, a Bell measurement on each qubit pair. Run noiseless, with T1 memory
  noise on the stored copy (amplitude damping, gamma = 0.1, 0.3, 0.5), and with the IBM Kingston gate, readout and
  idle model of study 3 (storage time 0, 50 and 100 us, plus all Kingston errors doubled, which brackets the ~2x
  extra loss we measured on the real chip on 2026-12-13).
* **Single-copy (no quantum memory), all noiseless**, which favours them: global random Clifford shadows, random
  local Pauli shadows, and for the entanglement task local randomized measurements (Brydges et al., Science 2019)
  with the number of shots per basis tuned for every copy budget.

A trained classifier makes every decision: a logistic-regression decoder on the measurement statistics, trained on
simulated experiments from one set of states and tested on a different set of states from the same physical family.

## Task A: find the strong correlator

The source prepares an unknown state from one of three families, with fresh random parameters for every state:

| Family | States |
|---|---|
| Transverse-field Ising ground states | H = -sum Z Z - h sum X, h ~ U[0.5, 1.5] (both phases and the critical point) |
| Disordered XXZ ground states | H = sum (X X + Y Y + Delta Z Z) + sum f_i Z_i, Delta ~ U[0.5, 1.5], f_i ~ U[-0.5, 0.5] |
| Chaotic Ising chain after a quench | \|+y>^n evolved under J sum Z Z + 0.9045 sum X + 0.809 sum Z for t ~ U[0.5, 2] |

The learner is shown two Pauli strings of the same weight. One is a strong correlation of the state (|<Q>| >= 0.5)
and the other is not (|<Q>| <= 0.1). It must say which is which. Matching the weights stops a learner from using
weight as a shortcut. 24 training states and 24 test states per family, 100 query pairs per state, 3 seeds.

**Copies needed for 70% test accuracy** (median of 3 seeds; Kingston runs stop at n = 8):

| Family | n | Bell noiseless | Bell Kingston, 0 us | Bell Kingston, 50 us | Bell Kingston x2, 0 us | Bell T1 gamma 0.3 | Clifford shadows | Pauli shadows |
|---|---|---|---|---|---|---|---|---|
| Ising ground | 4 | 3.3 | 3.7 | 16 | 3.8 | 7.7 | 20 | 11 |
| Ising ground | 6 | 4.4 | 5.1 | 37 | 6.0 | 14 | 98 | 39 |
| Ising ground | 8 | 5.3 | 6.2 | 86 | 7.6 | 25 | 425 | 108 |
| Ising ground | 10 | 7.4 | - | - | - | 44 | 1976 | 428 |
| XXZ ground | 4 | 2.0 | 2.4 | 13 | 2.6 | 7.8 | 28 | 56 |
| XXZ ground | 6 | 2.9 | 3.9 | 47 | 4.7 | 31 | 133 | 412 |
| XXZ ground | 8 | 4.8 | 5.5 | 163 | 8.7 | 87 | 703 | 1999 |
| XXZ ground | 10 | 6.8 | - | - | - | 366 | 3814 | 11121 |
| Quench | 4 | 9.6 | 13 | 61 | 16 | 38 | 75 | 101 |
| Quench | 6 | 10 | 12 | 50 | 17 | 34 | 280 | 164 |
| Quench | 8 | 9.8 | 11 | 46 | 14 | 31 | 1171 | 63 |
| Quench | 10 | 11 | - | - | - | 29 | 4414 | 58 |

Full table (90% too, every noise setting): `results/physical/taskA_summary.csv`. Figure:
`results/physical/taskA_copies_vs_n.png`.

What it shows:

1. **The advantage survives physical data.** On all three families the noiseless two-copy learner needs 2 to 11
   copies, and that number grows only slowly with n. Clifford shadows grow like 2^n (20 to 1976 copies on Ising
   ground states from n = 4 to 10, 28 to 3814 on XXZ). At n = 10 the two-copy learner needs 270x (Ising), 560x (XXZ)
   and 400x (quench) fewer copies than Clifford shadows.
2. **How much it wins over Pauli shadows depends on the physics.** Ground states carry strong correlations of high
   weight (mean weight 5.4 of 10 for Ising, 7.1 of 10 for XXZ, `results/physical/strong_correlators.csv`), such as
   long-range order and parity strings. Pauli shadows pay 3^weight for those, so they grow exponentially too (11121
   copies on XXZ at n = 10). After a short quench, correlations are confined to a light cone (mean weight 2.7), Pauli
   shadows stay flat at about 60 copies, and the two-copy advantage is a constant factor of about 5, not an
   exponential one. This is the honest answer to "does it matter on real states": the exponential gap appears when
   the property is non-local.
3. **Kingston noise without storage costs almost nothing.** The two-copy learner on the Kingston model needs 1.1 to
   1.4x the noiseless copies, and with every Kingston error doubled still under 2x. It stays far ahead of both
   single-copy learners at every n.
4. **Storage is the bottleneck again.** With 50 us of storage on Kingston the two-copy learner still beats both
   single-copy learners on every family and n (for example 86 vs 425 Clifford and 108 Pauli on Ising, 163 vs 703 on
   XXZ at n = 8), but the margin shrinks to 1.3x against Pauli shadows on the quench family. At 100 us it loses to
   Clifford shadows on both ground-state families at n = 8 (557 vs 425 Ising, 5884 vs 703 XXZ;
   `taskA_summary.csv`). This matches study 3: the limit is idle decoherence of the stored copy.
5. **T1 memory noise hits high-weight correlators hardest.** The stored-copy signal decays per qubit, so the XXZ
   family (heaviest correlators) breaks first: at gamma = 0.5 no seed reaches 70% for n >= 8, whereas the same
   gamma still works on the synthetic task (study 1 threshold ~0.5 to 0.57). With gamma = 0.3 the two-copy learner
   is still 10x better than Clifford shadows on XXZ at n = 10 (366 vs 3814 copies).

## Task B: area-law or volume-law?

The source prepares either a ground state (Ising or XXZ as above; area law, half-chain purity 0.49 to 0.94) or a
thermalized state (the chaotic Ising chain, \|+y>^n evolved for t ~ U[6, 12]; volume law, half-chain purity 0.02 to
0.06 at n = 14). The learner must say which. The label is a physical property: half-chain Renyi-2 entanglement.

* Two-copy: the swap test on the half chain, read off the same Bell measurement (each snapshot gives +-1 with mean
  tr(rho_A sigma_A)).
* Single-copy: local randomized measurements, the standard single-copy method for Renyi-2 entropy in experiments,
  noiseless, with shots per basis tuned among 2 to 64 for every copy budget.

20 training and 20 test states per class, 25 experiments per state, 3 seeds (1 seed at n = 14). Chain lengths
n = 4 to 14 (half chain k = 2 to 7).

**Copies needed for 70% / 90% test accuracy** (median; 4 copies is the smallest budget tried):

| k (n) | Bell noiseless | Bell Kingston, 0 us | Bell Kingston, 50 us | Bell T1 gamma 0.3 | Randomized meas. |
|---|---|---|---|---|---|
| 2 (4) | 5.7 / 55 | 8.5 / 66 | 35 / 213 | 21 / 170 | 35 / 256 |
| 3 (6) | 14 / 113 | 14 / 155 | 43 / 422 | 30 / 383 | 51 / 393 |
| 4 (8) | 4.0 / 33 | 4.0 / 39 | 25 / 141 | 17 / 132 | 44 / 283 |
| 5 (10) | 4.1 / 41 | 5.9 / 47 | 35 / 240 | 20 / 191 | 57 / 339 |
| 6 (12) | 4.0 / 25 | 4.0 / 31 | 30 / 221 | 22 / 181 | 81 / 525 |
| 7 (14) | 4.7 / 30 | 4.2 / 50 | 50 / 446 | 35 / 311 | 148 / 988 |

Figure: `results/physical/taskB_copies_vs_k.png`.

The two-copy learner stays at about 4 copies (70%) and 25 to 50 (90%) as the chain grows, and Kingston noise without
storage changes little. Randomized measurements grow from 35 to 148 copies (70%) and 256 to 988 (90%), so the gap is
30x at k = 7 and widening. The growth of the single-copy cost is milder here than in task A because telling purity
~0.5 from purity ~0.03 needs only coarse precision; it is still exponential in k (Elben et al. 2019). With 50 us of
storage the two-copy learner keeps a 1.6 to 3x lead at k >= 5, growing with k. Small chains (k = 2, 3) are harder for every learner
because the two classes' purities are closer there.

## Novelty check (December 2026)

* Huang et al. (Science 2022) and Chen et al. (FOCS 2021) prove and demonstrate the separation on synthetic states
  (random Pauli states, random dynamics). Measuring Renyi-2 entropy with two copies is itself old physics (Daley et
  al. 2012, Islam et al. Nature 2015, with a beam splitter on cold atoms), and randomized measurements are its
  single-copy alternative (Brydges et al. 2019).
* The 2025-2026 noisy-learning papers do not use physical many-body states: Cotler, Gong, Kannan (arXiv 2512.10929)
  is theory on noisy channels; Chen et al. (arXiv 2611.34474) learn a Pauli channel with Bell pairs on an 18-qubit
  processor under injected Pauli memory noise; Li, Ye, Deng (arXiv 2612.11662) use states from fixed-depth local
  circuits under depolarizing noise and list energy relaxation and memory decoherence as open.
* What we have not seen elsewhere: the quantum-memory learner run on ground and quench states of spin chains with
  T1 memory noise and a calibrated IBM device model, and the observation that the size of the advantage (exponential
  vs constant factor over Pauli shadows) follows the locality of the state's correlations, while memory noise does
  the most damage on exactly the states (high-weight correlators) where the advantage is largest. This is a
  simulation result and should be described as such.

## Caveats

* State preparation is ideal. Preparing an entangled ground state on hardware needs a deep circuit whose noise would
  hit both learners; only the Bell measurement and the storage are noisy here. Single-copy learners are noiseless.
* Up to 10 qubits for task A (8 with the Kingston model) and 14 for task B; exact statevector limits.
* The query distribution of task A (strong vs weak correlator of equal weight) is our choice. A learner that knows
  the family in advance could measure the relevant correlators directly; like the paper, the comparison is for
  learners that are not told which observables matter.
* Crosstalk, leakage and drift are not modelled (see study 3 and the 2x gap on the chip).

## Reproduce

```
python experiments/run_physical.py --task A --seeds 3 --ns 4 6 8 10   # ~45 min on 3 cores
python experiments/run_physical.py --task B --seeds 3 --ns 4 6 8 10 12 # ~45 min on 2 cores (n = 14: ~60 min, 1 seed)
python experiments/physical_state_stats.py
python experiments/analyze_physical.py
pytest tests/test_physical.py   # exact checks: Pauli vectors, noisy Bell moments vs density matrices, Clifford
                                # sampler vs explicit random Cliffords, unbiased purity estimator
```

Code: `src/qmem/physical.py`.
