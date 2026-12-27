# Two-copy learning with energy-relaxation (T1) noise on the stored copy

Study 1 of the noise programme. Task, learners and decoder are those of the noiseless reproduction (see the README):
the state is `rho = (I + a P)/2^n`, `|a| = 0.95`, and the learner must pick the true Pauli `P` out of a pair. The two-copy learner
keeps one copy in memory while the second arrives, then does a Bell measurement across the pair. Here the stored copy
relaxes before that measurement. The single-copy learners (Clifford and Pauli shadows) measure each copy at once, so they
get no memory noise. That is the most favourable setting for the classical side.

## Noise models

Per-qubit channels in Pauli-transfer-matrix form (`src/qmem/noise.py`), applied to every qubit of the stored copy:

| mode | channel | unital? |
|---|---|---|
| `ad_stored` | amplitude damping, decay probability `gamma = 1 - exp(-t/T1)` (T2 = 2 T1) | no |
| `ad_stored_twirled` | its Pauli twirl (same PTM diagonal, the `I -> gamma Z` term removed) | yes |
| `ad_both` / `ad_both_twirled` | same, but both copies decayed | no / yes |
| `relax_t2_eq_t1_stored` | T1 relaxation plus extra dephasing so that T2 = T1, closer to typical transmons | no |

## Method and exactness

For a Bell snapshot on `rho_A x rho_B`, the +-1 value `v_Q` (the eigenvalue of `Q x Q`) has `E[v_Q] = tr(rho_A Q) tr(rho_B Q)`.
The learner only uses `v_P` and `v_R`, so each snapshot is one of four outcomes whose probabilities are fixed by
`E[v_P]`, `E[v_R]` and `E[v_P v_R] = (-1)^(anticommuting positions) E[v_{PR}]`. `NoisyBellTwoCopy` computes these from the PTM
and draws N snapshots as one multinomial sample. That is exact in distribution for the learner's data and costs the same
for any N, which is what makes 10^7-copy points at n = 10 cheap.

`tests/test_noise.py` checks this against a brute-force simulation (Kraus operators on the density matrix, explicit 4^n
Bell projectors) at n = 2 and 3. It checks every one of the four outcome probabilities to 1e-10 for amplitude damping (gamma = 0.3, 0.8)
and T1+T2 relaxation (T2/T1 = 1, 0.5), for stored-only and both-copies noise, including Z-type and overlapping Paulis where the
non-unital term matters. It also checks the PTM against the Kraus form and the sampler's means.

Sweep: n = 2 to 10, gamma = 0 to 0.7 in steps of 0.025, 5 seeds, 2000 training and 3000 test experiments per point, trained logistic decoder
(same as the reproduction). The noisy learner's decoder is retrained at every noise level. "Advantage gone" means the two-copy learner
needs at least as many copies as the best single-copy learner (Clifford shadows at every n) for the same accuracy.

Run: `python experiments/run_noise_sweep.py` (about 45 min on 4 cores), `python experiments/run_ztype.py`, `python experiments/analyze_noise.py`.

## Results

![threshold vs n](../results/noise/threshold_vs_n.png)

Noise level `gamma*` where the advantage disappears (mean of 5 seeds; seed std is 0.001 to 0.02, see `results/noise/threshold_summary.csv`):

| n | AD stored, 70% | AD stored, 90% | T2 = T1 stored, 70% | T2 = T1 stored, 90% | AD both, 70% | AD both, 90% |
|---|---|---|---|---|---|---|
| 2 | 0.572 | 0.348 | 0.429 | 0.261 | 0.350 | 0.192 |
| 4 | 0.542 | 0.400 | 0.399 | 0.294 | 0.322 | 0.226 |
| 6 | 0.535 | 0.423 | 0.393 | 0.308 | 0.317 | 0.239 |
| 8 | 0.529 | 0.439 | 0.387 | 0.322 | 0.313 | 0.252 |
| 10 | 0.522 | 0.446 | 0.385 | 0.328 | 0.311 | 0.255 |

![copies vs gamma](../results/noise/copies_vs_gamma_70.png)

1. **The advantage survives a lot of T1 decay.** With amplitude damping on the stored copy, the two-copy learner keeps its
   advantage up to gamma of about 0.52 to 0.57 (70% accuracy) or 0.35 to 0.45 (90%). At n = 10 and gamma = 0.05 the gap is still
   about 660x (70%) and 360x (90%), against about 800x and 670x without noise.

2. **The thresholds converge to gamma = 0.5, not to the twirled estimate of 0.586.** The 70% thresholds fall and the 90% thresholds rise
   towards 0.5 as n grows. The growth rate of the copies needed (fit over n = 6 to 10, `results/noise/growth_rate.csv`) equals the
   single-copy rate of 1 bit per qubit at gamma of about 0.50. The reason: the Bell signal for a Pauli P is `a^2 prod_k lambda_{P_k}`,
   and at a fixed accuracy what counts is the typical random Pauli, so the threshold is where the *geometric* mean of the squared PTM
   eigenvalues `(1, lambda_X^2, lambda_Y^2, lambda_Z^2)` is 1/2. For amplitude damping that is `(1-gamma) = 1/2`. The
   `sum lambda^2 = 1` rule is the same condition for the *arithmetic* mean, which is dominated by rare low-weight Paulis and gives 0.586.
   The same geometric-mean rule predicts the other two models: T2 = T1 gives `(1-gamma)^(3/2) = 1/2`, so gamma = 0.37 (measured slope
   crosses 1 at about 0.37, thresholds 0.385 and 0.328 at n = 10), and noise on both copies squares the signal, so `(1-gamma)^2 = 1/2`,
   gamma = 0.29 (measured slope crosses 1 at about 0.31, thresholds 0.311 and 0.255 at n = 10). This is a simple predictive rule that the simulation supports; it is our reading, not a proof.

3. **For random Paulis the non-unital part does not matter.** The untwirled and twirled curves agree within seed spread at every n
   from 4 up. The `I -> gamma Z` term only changes the signal when P is Z-type (I and Z only), and those are a fraction
   `(2^n - 1)/(4^n - 1)` of all Paulis. So for this task the Pauli-twirled model is accurate, and that is a negative result worth stating.

4. **For Z-type (diagonal) observables the non-unital part changes the picture completely** (`results/noise/ztype_nonunital.png`).
   For a Z-type P of weight w, `E[v_P] = a (a (1-gamma)^w + gamma^w)`. When `a > 0` the decay *boosts* the signal. When `a < 0` the signal
   vanishes near gamma = 0.49 (no number of copies helps there), then changes sign. The twirled model predicts a smooth decay instead.
   At n = 3 with 64 copies and `a < 0`, accuracy is about 52% at gamma = 0.5 (twirled model: 86%), and the hand-written mean
   estimator falls to 0% at large gamma because it is confidently wrong. The trained decoder learns to use |mean| and recovers to
   nearly 100%. The physics: a fully decayed stored copy is the known state |0...0>, so the Bell measurement turns into a direct
   measurement of Z-type observables on the fresh copy. Caveat: Z-type observables are easy for single-copy learners anyway, so this
   does not create an advantage. It does show that (a) twirled noise models can get specific observables badly wrong under T1, and
   (b) a trained decoder is needed once the noise is non-unital. That is a useful hook for study 2.

5. **On IBM hardware, T1 storage is not the bottleneck.** `gamma* ~ 0.5` corresponds to a memory time of about `0.7 T1`
   (`results/noise/ibm_time_mapping.csv`): about 75 us, 185 us and 295 us for T1 = 100, 250 and 400 us at n = 10, 70% accuracy.
   In a hardware run the "stored" copy only waits while the other copy is prepared (a few gate layers, around 1 us, or a few us
   with mid-circuit measurement and reset), so gamma is about 0.005 to 0.03. The advantage loss from T1 there is small.
   Gate and readout errors in the Bell measurement are the more likely limit, and they are not modelled here. Check the calibration
   data of the specific backend before quoting a T1.

## Honest summary

- The quantum-memory advantage is robust to energy relaxation of the stored copy, up to a decay probability of about 0.5.
- The non-unital character of T1 noise does not change the average-case threshold. The Pauli-twirled model predicts it well,
  and the threshold follows a simple geometric-mean rule (0.5 for pure T1, 0.37 for T2 = T1, 0.29 if both copies decay).
- What is new compared with the Pauli-noise papers: the untwirled T1 study itself, the geometric-mean threshold (vs the
  arithmetic `sum lambda^2` rule) for a fixed-accuracy task, and the sign-dependent blind spot for diagonal observables.
- Not covered: gate and readout noise in the Bell measurement, crosstalk, finite-temperature relaxation (decay towards a thermal state rather
  than |0>), and state-preparation errors. These matter more for a hardware run than idle T1.

## Next (study 2)

`NoisyBellTwoCopy` takes any PTM channel, so an encoder `U` before storage and a decoder `U^dag` after it is a change of channel,
`T -> T_{U^dag} T T_U`. A trained Clifford or small parametrised encoder can then be scored by the same sweep. Point 4 suggests what an
encoder can and cannot do: a single-qubit frame change cannot raise the geometric mean of the PTM eigenvalues for random Paulis
(it only permutes X, Y, Z; corrected in study 2: a general rotation gives a small gain, threshold 0.510), so a real gain needs multi-qubit encoding or using the non-unital fixed point.
