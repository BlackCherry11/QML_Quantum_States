# Testing the energy-decay threshold on ibm_kingston

Sections "Question" to "Limits" were written and pushed before any data came back. The result follows them.

## Question

The threshold theorem says how much energy decay (T1) the stored copy may suffer before the two-copy learner loses its
exponential advantage: the copies needed grow as 2^(-r n), with r = log2(1 - gamma) per qubit, against 2^n for learners
without quantum memory. The advantage ends at gamma = 1/2. If every decay is flagged, the threshold moves to gamma = 6/7.
The theorem is proved. What the chip can test is whether its assumptions hold on a real device: independent pairs, a loss
that multiplies from site to site, and a flag that is good enough to use.

## Circuit

Eight lines of three neighbouring qubits A - B - E (fresh copy, stored copy, helper). Decay of strength gamma acts on B by
Ry(t) on E, CX(B, E), Ry(-t) on E, CX(B, E) with t = arccos(sqrt(1 - gamma)), then a flip of B if E reads 1, done in
software. This is exact amplitude damping (`tests/test_decay_run.py`). It uses 2 CZ, the Bell measurement one more. There
is no storage time, so the phase drift that limited the storage runs plays no part.

States are the product-state ensemble of rho = (I + aP)/2^n, a = +-0.95, as in the earlier runs.

## Fixed design

- gamma = 0, 0.2, 0.35, 0.5, 0.6, 0.7: parameters of one circuit, all rows in random order.
- Per gamma: n = 8, 150 tasks x 512 snapshots; n = 4, 200 x 128; n = 2, 200 x 64. In all 556,800 single shots.
- Control: 8,000 shots of the same circuit without the decay gates.
- Qubits: `decay_run.select_triples` on the calibration at preparation time (lowest expected error, no two lines adjacent),
  adding the extra error measured per coupler in the scaling run of 2026-12-26 (`results/decay_run/coupler_excess_20261226.json`;
  couplers it did not measure get its mean, 3.2%) and leaving out qubits whose measured readout error was above 2.5%. This rule was changed before submission, when those numbers arrived.
- Learner: likelihood ratio between the two candidate Paulis. The per-site tables it needs come from other tasks only
  (two folds). The same shots are decoded twice, ignoring E and using E.
- r(gamma) comes from known-answer shots (A and B prepared in the same basis), 95% intervals by bootstrap.
- Estimated 145 s of QPU time, about 175 s billed. One job, no repeat (changed after the job failed, see below).

## Prediction

Compiled circuits under the live noise model, at three levels of error (as reported; plus 0.8% of qubits starting in |1>;
plus 3% error per CZ). The last two bracket the unexplained loss of the 2026-12-13 runs.

| gamma | r - r(0) | n = 8 copies for 70%, flag ignored | n = 8, flag used |
|---|---|---|---|
| 0 | 0 | 2 / 3 / 6 | 2 / 3 / 5 |
| 0.2 | -0.32 | 11 / 15 / 26 | 3 / 4 / 7 |
| 0.35 | -0.62 | 46 / 99 / 223 | 5 / 7 / 13 |
| 0.5 | -1.00 | 225 / 431 / >1024 | 8 / 13 / 23 |
| 0.6 | -1.32 | 897 / >1024 / >1024 | 16 / 21 / 42 |
| 0.7 | -1.74 | >1024 | 24 / 38 / 70 |

r(0) = -0.10 / -0.20 / -0.32. Single-copy Clifford shadows need 416 copies at n = 8 and 26 at n = 4 (noiseless simulation).

1. The slope of r(gamma) - r(0) against log2(1 - gamma) is 1.
2. The learner's signal at n = 8 equals the product of the per-site contrasts.
3. With the flag ignored, the two-copy learner beats 416 copies at gamma = 0.35 and loses at 0.6.
4. With the flag used, it stays below 100 copies up to gamma = 0.7.

**What would count against it.** A slope more than 0.05 from 1 with an interval that excludes 1; a signal that differs
from the product by more than 3 standard errors at two or more settings; a loss to 416 copies at gamma = 0.35 or a win at
0.6 with the flag ignored; more than 416 copies at gamma = 0.6 with the flag used. **Inconclusive** if r(0) is below -0.5.

Added before submission: today's heralded readout puts the wrong-start rate near 0.06%, so the third column (3% per CZ) is now
the expected one. The control without decay gates measures what the two extra CZ cost.

## Change after a failed first job (before any data)

The first job (dco5o1kf4m3s73cleu0g, 2026-12-27) was cancelled by IBM with error 1305, "ran longer than maximum execution
time", after 116 s of circuits. It returned no data and was billed 139 s, so 215 s were left. IBM documents a limit of three hours, so the real cause is
unknown. The largest job that had finished that day ran 104 s. The run is therefore repeated as three separate jobs of about
38 s each, on the same qubits, 137 s billed expected. Each job holds all settings; together per gamma: n = 8, 120 tasks x 512; n = 4, 108 x 128; n = 2, 108 x 64;
control 8,100 shots. If a job fails, no replacement is sent and the finished ones are analysed.

Predicted copies for 70% at n = 8 for this smaller design (same three noise levels; `results/decay_run/kingston_20261227/prediction.json`):
flag ignored 71 / 119 / 298 at gamma = 0.35, 432 / 598 / >1024 at 0.5, >1024 at 0.6; flag used 17 / 26 / 38 at 0.6 and
30 / 47 / 74 at 0.7. The four predictions and the criteria above stay as they are.

## Limits

- The decay is applied by gates, not suffered in storage. This tests the rule, not the chip's own memory.
- The helper qubit is the environment that a naturally decaying qubit loses its photon to. Reading it stands in for an
  erasure code; the test shows what a flag is worth, not how to obtain one.
- Single-copy costs are simulated and noiseless, which favours the single-copy side.
- Eight sites do not show the large-n limit directly.
- "Threshold at 1/2" is for ideal gates. Gate error adds r(0) to every rate, so the raw crossing on the chip is earlier.

## Result (2026-12-27, three jobs, 45 s billed each)

Figure: `results/decay_run/kingston_20261227/decay_threshold.png`. Numbers: `analysis.json` beside it. 95% intervals in brackets.

| gamma | r - r(0), measured | theorem | n = 8 copies for 70%, flag ignored | n = 8, flag used |
|---|---|---|---|---|
| 0 | 0 | 0 | 2.7 [2, 3.1] | 2.9 [2.2, 3.4] |
| 0.2 | -0.310 | -0.322 | 17 [12, 19] | 4.3 [3.7, 5.0] |
| 0.35 | -0.602 | -0.621 | 85 [72, 106] | 6.6 [5.4, 7.8] |
| 0.5 | -0.966 | -1.000 | 243 [140, 438] | 11 [9, 15] |
| 0.6 | -1.286 | -1.322 | not reached with 1,024 [872, -] | 23 [18, 27] |
| 0.7 | -1.688 | -1.737 | not reached with 1,024 | 34 [29, 45] |

1. **Slope: 0.971 [0.966, 0.975].** Within the 0.05 allowed beforehand, so not a refutation, but the interval excludes 1: the measured loss is
   about 3% shallower than log2(1 - gamma). All eight sites are below 1 (0.955 to 0.990), and leaving out gamma = 0 changes nothing
   (0.974). The noise model does not predict it (0.998 to 1.003). A decay slightly weaker than the set gamma would do it; we have not
   identified the cause. (The follow-up at the end finds one: slightly less decay is applied than set.)
2. **Product rule: holds.** The n = 8 signal agrees with the product of the per-site contrasts at every gamma (largest gap 1.2
   standard errors). Over all 18 settings the largest gap is 2.7.
3. **Flag ignored: as predicted.** The two-copy learner beats the single-copy cost at gamma = 0.35 and loses at 0.6. At 0.5 the interval contains
   the single-copy cost, so the run brackets the crossing and does not pin it down.
4. **Flag used: as predicted.** 34 copies at gamma = 0.7, where the unflagged learner fails with 1,024.

With r(0) = -0.151, the measured rate crosses -1 near gamma = 0.46 instead of 0.5. That shift is the price of the gates.

**Single-copy reference.** The 416 copies fixed beforehand come from the earlier logistic decoder. The two-copy learner here uses a likelihood
decoder, so the fair reference is Clifford shadows with a likelihood decoder: 380 copies (simulated, noiseless; computed after the run). No
conclusion changes.

**Gate errors.** Adding the two decay CZ moves the rate from -0.104 to -0.151. A simulation with reported errors only (calibration
snapshot) gives a step of 0.043, close to the measured 0.047; an extra 3% per CZ would give 0.185. So on these couplers, chosen for low measured error, the CZ gate does
not carry the extra 3% per pair seen on typical couplers.

## What a January run needs

Two items, about 6 of the expected 20 minutes. Keep every job near 40 s of circuits: three such jobs finished in about 15 minutes each, one with
145 s was cancelled.

1. The same design on a second chip (ibm_fez) or another day, with gamma = 0.4 and 0.45 added: about 190 s billed. It pins the crossing
   down and shows whether the 3% slope deficit is the chip or the circuit.
2. (Replaced: the follow-up below measured the growth with n up to 16.)

Before either: calibrate the realised gamma per site with single-copy shots, which costs a few seconds and tests the explanation in
point 1.

## Follow-up: growth with size (fixed 2026-12-27, before submission)

**Question.** The first run compares learners at n = 8 only. The claim is about growth with n: does the flagged two-copy learner keep growing slowly
when half the energy is lost, up to 16 qubits, where a single-copy learner needs about 97,000 copies?

**Design.** 16 separate A-B-E lines on ibm_kingston (48 qubits, chosen as before). gamma = 0.2 and 0.5. Tasks of n = 16, 8 (60 per gamma, 512 snapshots),
4 (60, 128) and 2 (64, 64), all from the same circuit. Flag ignored and flag used come from the same shots. The job is sent twice with different random
tasks (seeds 2041 and 2042), 27 s of circuits each, about 65 s billed in total. Each job is a full experiment alone; a failed one is not replaced.
2,000 extra shots per job prepare the helper directly in |0> or |1>, to measure its readout error. That separates a decay
weaker than set from a helper that misses decays, the two readings of the 3% slope deficit.

**Predicted copies for 70%** (both jobs together, same three noise levels; `results/decay_run/kingston_20261227_size/prediction.json`). ">1024" means not reached.

| gamma, flag | n = 2 | n = 4 | n = 8 | n = 16 |
|---|---|---|---|---|
| 0.2, ignored | 2.2 / 2.6 / 3.0 | 3.6 / 4.9 / 7.6 | 13 / 21 / 40 | 130 / 417 / 783 |
| 0.2, used | 2 / 2 / 2 | 2.6 / 3.1 / 3.9 | 3.4 / 4.7 / 8.8 | 7.4 / 17 / 50 |
| 0.5, ignored | 6.7 / 7.3 / 7.9 | 24 / 28 / 34 | 458 / 649 / 1020 | >1024 at all three |
| 0.5, used | 2 / 2 / 2 | 3.4 / 4.0 / 5.3 | 8.2 / 12 / 25 | 62 / 176 / 591 |
| single copy (simulated, noiseless, likelihood decoder) | 7.5 | 25 | 380 | about 97,000 |

**What would count against the claim.**
1. At gamma = 0.5 with the flag, n = 16 not reached with 1,024 copies.
2. At gamma = 0.5 without the flag, n = 16 reached with 1,024 copies: the theorem's loss of advantage would then be wrong here.
3. At gamma = 0.2, n = 16 without the flag not reached with 1,024.
4. For the deficit: if the realised gamma, corrected for helper readout, equals the set value within its error, a weaker decay is not the cause.

### Result (2026-12-27, two jobs, 32 s billed each)

Figure: `results/decay_run/kingston_20261227_size/growth_with_size.png`; numbers in `analysis.json` beside it. Copies for 70%, 95% intervals in brackets.

| gamma, flag | n = 2 | n = 4 | n = 8 | n = 16 |
|---|---|---|---|---|
| 0.2, ignored | 2.6 [2, 3.3] | 3.7 [3.2, 5.1] | 18 [16, 23] | 363 [219, 681] |
| 0.2, used | 2 [2, 2] | 2.8 [2.4, 3.2] | 4.5 [3.6, 5.7] | 20 [17, 23] |
| 0.5, ignored | 6.2 [4.5, 7.5] | 27 [19, 37] | 589 [339, -] | not reached with 1,024 |
| 0.5, used | 2 [2, 2.5] | 4.2 [3.5, 5.2] | 12.5 [9.4, 14.5] | 203 [144, 277] |
| single copy (simulated, noiseless) | 7.5 | 25 | 380 | about 97,000 |
| proven minimum for any single-copy learner | - | 3.3 | 49 | 12,564 |

1. **The flagged advantage grows with size.** With half the energy lost, 16 qubits need 203 copies, about 480 times fewer than the noiseless single-copy
   learner (350 to 670 times over the interval); at 8 qubits the factor is about 30. From n = 8 to 16 the flagged cost doubles about every two qubits,
   the single-copy cost every qubit. The simulated learner is not the only possible one. Any single-copy learner, adaptive or not and with perfect copies, provably needs at
   least 0.192 (2^n + 1) copies (Huang et al. 2022, Theorem 7, extended to a = 0.95; computed after the run). At 16 qubits that is 12,564, so the proven factor is
   62 (45 to 87); at 8 qubits it is about 4.
2. **Without the flag there is no visible advantage at gamma = 0.5.** The cost is level with the single-copy one at n = 2, 4 and 8, and n = 16 stays at chance (50%) with 1,024 copies.
   The n = 16 point alone does not show that the advantage is lost, because a single-copy learner would also fail with 1,024 copies.
3. At gamma = 0.2 both versions win at 16 qubits.
4. None of the first three outcomes listed as counting against the claim occurred. The results lie within the range spanned by the three
   predictions, except n = 2 at gamma = 0.5 without the flag, slightly below it (6.2 against 6.7) and inside its interval.
5. **The product rule holds at n = 16:** signal 0.060 +- 0.004 against 0.064 from the product of the site contrasts at gamma = 0.2. At gamma = 0.5 the expected
   0.003 is below the resolution, so that setting tests nothing.

**The slope deficit.** It repeats on 16 lines: 0.974 [0.966, 0.982] between gamma = 0.2 and 0.5. The helper misses 1.44% of |1> and reports 0.73% of |0> as |1>.
Corrected for this, the decay actually applied is 0.2024 [0.2009, 0.2040] for 0.2 and 0.4925 [0.4907, 0.4944] for 0.5, which implies a slope of
0.962 [0.955, 0.969]. The noise model expects 0.4999 at 0.5 (0.496 with 0.8% wrong starts), so missed readouts are not the explanation: at 0.5 the gates apply slightly less decay than set, by enough to
account for the deficit. Why the gates do so (for example a small systematic angle error) is not established. In the first run no helper calibration was taken, so there this
explanation is an inference. (`experiments/realised_decay.py`)

**What this does not show.**
- The decay is applied by gates and the flag comes from reading the helper qubit. A stored qubit that decays by itself gives no such flag unless it is encoded.
- The 16-qubit states are random Pauli states made as mixtures of product states, not entangled states.
- The single-copy cost is simulated for random Clifford shadows (`experiments/single_copy_reference.py`), not measured on the chip. The proven minimum needs no simulation.
- The two-copy decoder is calibrated with known-answer data from the same jobs. Those shots are not counted as copies.
- One chip, one day, 16 lines chosen for low error.
