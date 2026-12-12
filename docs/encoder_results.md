# Trained encoders for the stored copy (study 2)

Study 1 (`docs/noise_results.md`) found that energy relaxation (amplitude damping, decay probability `gamma` per qubit) on the
stored copy ends the two-copy advantage at `gamma* -> 0.5`. This study asks whether a **trained encoder** (applied to the
stored copy before it waits in memory) and a **trained decoder** (applied before the Bell measurement) can push that threshold
higher, and what it costs in extra qubits.

Short answer: yes, by a lot, and the training finds the reason by itself. With one ancilla per stored qubit, training recovers
the known dual-rail (erasure-flag) encoding, `gamma* = 0.60`. With 2-qubit blocks and 2 ancillas, the **same qubit cost**, it finds a
better code: the two logical qubits stored as a single excitation spread over 4 physical qubits ("one-hot"). That raises the
threshold to `gamma* = 0.76` at n = 10 (0.77 predicted for large n), and at `gamma = 0.5` it needs 51 copies instead of 931 for
70% accuracy. Every gain comes from encoders that use ancillas and a flag read from them. Encoders without ancillas gain almost nothing,
and the standard small codes (repetition, [[4,2,2]]) are *worse* than no encoding.

## Setting and what is counted

Task and learners as in the README: `rho = (I + a P)/2^n`, `|a| = 0.95`, pick the true Pauli out of a pair, 70% and 90%
accuracy. The two-copy learner stores one copy, the other arrives fresh, then a Bell measurement across the pair.

- The stored copy is split into blocks of `k` logical qubits. Each block gets `m` ancillas in `|0>` and an encoder unitary `U`
  on the `k + m` qubits. **Every physical qubit, ancillas included, then decays** with the same `gamma`. Then a decoder
  unitary `V`, a computational-basis measurement of the ancillas (the *flag*, which the learner sees), and the Bell measurement of
  the `k` data qubits against the fresh copy.
- The fresh copy, the encoder/decoder gates and the Bell measurement are noiseless, except in the gate-noise check below.
- **Copies** are copies of `rho`, as before (2 per Bell snapshot). Encoding does not use extra copies. It uses extra
  **qubits**: the stored copy needs `n (k + m)/k` physical qubits, listed for every scheme. The single-copy learners need only `n` qubits and
  no memory, and they get no noise. That is the most favourable setting for the classical side.
- Baselines: no encoding (study 1), the 2-qubit repetition code (flag = parity), the [[4,2,2]] error-detection code (flag =
  syndrome), dual-rail, and [[4,2,2]] on top of dual-rail. Single-copy comparison: the best of Clifford and Pauli shadows
  (Clifford at every n).

## Method

**Exact model** (`src/qmem/encoding.py`, `protocols.FlaggedBellTwoCopy`). For each block and flag `f` the encoder, decay and decoder
form a map with transfer table `T_f[Q, Q'] = tr(Q N_f(Q'))/2^k`. Because the fresh copy is noiseless, the learner's data per snapshot
(flags of all blocks, `v_P`, `v_R`) has the closed-form law `P(f, x, y) = (prob(f) + x m_P(f))/4`, with `prob` and `m_P` products of
table entries over blocks. N snapshots are one multinomial draw, exact in distribution, including the non-unital parts.
`tests/test_encoding.py` checks every outcome probability to 1e-10 against a brute-force density-matrix simulation (Kraus operators on
each physical qubit, explicit encoder/decoder matrices, explicit ancilla and Bell projectors) for dual-rail, repetition, [[4,2,2]] and
random encoders with 1-qubit and 2-qubit blocks, at gamma = 0.25 and 0.6, both signs of `a`, Z-type and general Paulis.

**Training objective.** Given flag `f`, a snapshot carries signal `c_f(Q) = T_f[Q,Q]/T_f[0,0]` about Pauli `Q`, which is worth
`p_f c_f(Q)^2` in information for small signals. Summing over flags gives `mu_Q = sum_f T_f[Q,Q]^2 / T_f[0,0]`. For a random n-qubit Pauli these factors multiply,
so the copies needed grow like `2^(-r n)` with the per-qubit **rate**

    r = (1/k) * mean over all 4^k block Paulis Q of log2 mu_Q.

The single-copy learners need about `2^n` copies, so the advantage survives while `r > -1`. For no encoding `r = log2(1 - gamma)`,
which gives study 1's `gamma* = 0.5` (the geometric-mean rule). `U` and `V` are fully general unitaries (exponential of a Hermitian
generator, `2 * 4^(k+m)` real parameters) trained to maximise `r` with exact gradients (JAX) and L-BFGS from several random starts,
separately at every gamma from 0 to 0.85 (`src/qmem/train_jax.py`, `experiments/train_encoders.py`). Nothing about codes,
excitations or erasures is built in.

**Learning sweep.** The trained encoders are then used in the full learning simulation (`experiments/run_encoder_sweep.py`): n = 2 to 10,
gamma = 0 to 0.85 in steps of 0.05, 3 seeds, 2000 training and 3000 test experiments per point. The logistic decoder from the earlier
studies is retrained at every point. Per query it sees the plain mean of `v_Q` and the flag-weighted mean `sum_i c_{f_i}(Q) v_Q,i / N`.
Copy budgets go up to `128 x 2^n`, far past the single-copy learners. Points that never reach the accuracy count as "worse than classical".

## Results

### Rate and predicted threshold of every scheme

![rate vs gamma](../results/encoder/rate_vs_gamma.png)

| scheme | physical qubits per logical | predicted `gamma*` (r = -1) | measured `gamma*`, n = 10, 70% | measured, n = 10, 90% |
|---|---|---|---|---|
| no encoding | 1 | 0.500 | 0.524 | 0.447 |
| trained, 1-qubit frame, no ancilla | 1 | 0.510 | 0.526 | 0.434 |
| trained, 2-qubit block, no ancilla | 1 | 0.524 | 0.536 | 0.464 |
| repetition code | 2 | 0.454 | 0.465 | 0.394 |
| [[4,2,2]] detection code | 2 | 0.498 | 0.511 | 0.436 |
| dual-rail (= trained, 1-qubit block + 1 or 2 ancillas) | 2 | 0.603 | 0.608 | 0.525 |
| [[4,2,2]] on dual-rail | 4 | 0.610 | (rate only) | |
| trained, 3-qubit block + 1 ancilla | 1.33 | 0.635 | (rate only) | |
| trained, 2-qubit block + 1 ancilla | 1.5 | 0.663 | 0.678 | 0.595 |
| **trained, 2-qubit block + 2 ancillas (one-hot)** | **2** | **0.772** | **0.759** | **0.716** |
| one-hot, 3 logical in 8 qubits (closed form, not trained) | 2.67 | 0.879 | (rate only) | |

Seed spread of the measured thresholds is 0.001 to 0.01 (`results/encoder/threshold_summary.csv`). The rate prediction matches the full
learning simulation to within 0.02 at n = 10 for every scheme simulated, so the rate is a reliable training objective.

### Thresholds against n

![threshold vs n](../results/encoder/threshold_vs_n.png)

As in study 1, the 70% thresholds approach the predicted large-n value from above, and the 90% thresholds approach it from below.

### Copies needed at n = 10

![copies vs gamma](../results/encoder/copies_vs_gamma_70.png)

Copies of `rho` to reach 70% (90%) at n = 10, mean of 3 seeds. Best single-copy learner: 1630 (4106).

| scheme | gamma = 0.3 | gamma = 0.5 | gamma = 0.6 | gamma = 0.7 |
|---|---|---|---|---|
| no encoding | 45 (318) | 931 (13208) | 7600 (not reached) | 117584 (not reached) |
| dual-rail | 23 (128) | 271 (2516) | 1381 (18608) | 11708 (not reached) |
| trained, 2-qubit block + 1 ancilla | 16 (105) | 132 (1075) | 561 (4465) | 2504 (26581) |
| trained, 2-qubit block + 2 ancillas | 10 (39) | 51 (224) | 144 (710) | 572 (3002) |

At `gamma = 0.6`, where the unprotected learner is already worse than classical shadows, the one-hot encoder still needs about
11x fewer copies than classical shadows for 70%, and 6x fewer for 90%.

## What the training found

1. **Single-qubit blocks: dual-rail, every time.** With one ancilla, and also with two, every random start of the training converges
   to the rate of the dual-rail encoding `|0> -> |01>`, `|1> -> |10>` (1 ancilla: every gamma; 2 ancillas: checked at gamma = 0.3, 0.5, 0.6). A decay leaves `|00>`, outside the code, so the
   decoder flags it and the learner ignores that snapshot. Amplitude damping becomes a *flagged erasure*. Dual-rail is a known
   hardware idea (erasure conversion), so this is a rediscovery. That is a useful check that the training works, and evidence (numerical, not a
   proof) that nothing better exists for single-qubit blocks with up to 2 ancillas.

2. **2-qubit blocks with 2 ancillas: a one-hot code.** The trained encoder puts the 4 logical basis states into the 4 single-excitation
   states `|1000>, |0100>, |0010>, |0001>` (checked: all codeword weight sits in Hamming weight 1). Its rate equals the closed form
   `(15/32) log2(1 - gamma)` to 1e-7 at every gamma (`tests/test_encoding.py`). Why it beats dual-rail at the same qubit cost: the
   whole block is lost or kept *together* (probability `gamma`), while dual-rail loses each logical qubit separately. A weight-2 Pauli then survives
   with probability `1 - gamma` instead of `(1 - gamma)^2`. The trained parameters are the same whichever gamma they were trained at
   (robustness panel a), so this is one fixed code, not a noise-tuned one. The pattern generalises by hand to k logical qubits in
   `2^k` physical qubits, with `r = (1 - 4^-k) log2(1 - gamma)/k` (3 in 8 gives `gamma* = 0.88`), but the qubit cost grows like `2^k/k`.

3. **2-qubit blocks with 1 ancilla: a mixed vacuum/one-excitation code.** With 3 physical qubits for 2 logical ones, the encoder puts
   about 70 to 85% of each codeword in the single-excitation sector and the rest in the vacuum, and one flag outcome marks "probably decayed".
   It beats dual-rail with fewer qubits (1.5 per logical instead of 2). This is not a textbook code, so here the training found something
   we would not have written down.

4. **No ancilla, no flag, little gain.** A trained single-qubit frame change with a mismatched decoder (`V != U^dag`) balances the X, Y and Z
   signals and moves the predicted threshold from 0.500 to 0.510. A trained entangling 2-qubit encoder reaches 0.524. This corrects a
   remark in study 1: frame changes with the *matched* decoder cannot help, but a mismatched one can, by a small amount. Training
   ancilla encoders without the flag (decoder must discard the ancillas) gives the same small gain as no ancilla at all. **The flag is what
   matters.** The gain comes from turning decay into a *detected* event.

5. **Standard small codes are worse than nothing here.** The repetition code (0.45) and [[4,2,2]] (0.50) put more qubits in the
   decaying excited state and only detect some of the decays. Generic stabiliser codes are not tuned to the excitation structure of T1
   noise.

6. **The trained decoder is needed.** For most encoded schemes the plain mean of `v_Q` (the study-1 estimator) fails or needs far more copies.
   For example, dual-rail at `gamma = 0.5`, n = 10 never reaches 70% with the plain mean. The logistic decoder learns to weight snapshots by their
   flags, and matches the hand-built matched filter (`results/encoder/copies_needed_by_seed.csv`, columns `copies_plain`, `copies_weighted`).

## Robustness

![robustness](../results/encoder/robustness.png)

- **Calibration drift**: the one-hot code is the optimum at every gamma, so a wrong gamma estimate costs nothing. The 1-ancilla code depends on
  gamma, but only weakly: trained at 0.3 and used at 0.7, the rate is -1.19 instead of -1.09.
- **Noisy encoding and decoding** (depolarizing error `p` on every physical qubit after the encoder and after the decoder, rate level): at
  `gamma = 0.5` the one-hot code goes from r = -0.47 to -0.52 at p = 1% and -0.74 at p = 5%. It stays far above both no encoding (-1.0) and the
  classical line. Dual-rail drops below no encoding at about p = 4%. Retraining with the gate noise in the loss helps only a little (-0.74 against -0.77
  at 5%). Caveat: a single lumped error per qubit is optimistic for a general 4-qubit unitary, which compiles to many two-qubit gates. The
  one-hot encoder is a permutation of basis states, so it is cheaper than a generic unitary, but we have not compiled it.

## Honest assessment

- **What the ML step contributes.** The encoder training is real optimisation over all unitaries on 2 to 4 qubits, with no code structure built in. It
  (a) rediscovers dual-rail, (b) finds the one-hot block code, which roughly doubles the noise margin of dual-rail at equal qubit cost, and (c) finds a
  non-standard 1.5-qubit-per-logical code. Once found, (a) and (b) can be written down by hand and explained, and the doc does that. The decoder training is
  needed to use the flags.
- **What it costs.** The stored copy needs 2n physical qubits (one-hot) or 1.5n (1-ancilla code) instead of n. The two-copy learner already needs 2n
  qubits for the two copies, so the total is 3n or 2.5n, against n for a single-copy learner.
- **Model limits.** Same `gamma` for all physical qubits, noiseless Bell measurement and fresh copy, zero-temperature decay, and gate noise only as the
  lumped check above. The thresholds are for the copies-of-`rho` count, not wall-clock time.
- **Relevance to hardware.** Study 1 estimated `gamma ~ 0.005 to 0.03` for a short wait on IBM hardware. There T1 is not the limit, and encoding would cost more in
  gate errors than it saves. The encoders matter when the stored copy must wait a long time compared with T1, such as for states arriving from an
  experiment, or on platforms with short T1 and good gates. At `gamma = 0.3` the one-hot code still cuts copies by 4.5x (n = 10, 70%).
- **Novelty, to be checked against the literature before claiming it.** Erasure conversion (dual-rail) and single-excitation encodings are known in
  hardware and bosonic-code work. What we have not seen is (i) their use to protect the quantum memory of a two-copy learner, (ii) the rate criterion
  that predicts the learning threshold from the encoder alone, and (iii) training that finds these codes from scratch, including the 1.5-qubit one.

## Reproduce

```
pip install numpy scipy scikit-learn pandas matplotlib jax
python experiments/train_encoders.py                                     # ~25 min, writes rates_main.csv, trained_main.npz
python experiments/train_encoders.py --configs 3,1 --step 0.05 --restarts 2 --tag k3
python experiments/run_encoder_sweep.py --tag _part1 --schemes none dual_rail repetition code_422 trained_k1m0 trained_k2m0
python experiments/run_encoder_sweep.py --tag _part2 --no-baselines --schemes trained_k2m1 trained_k2m2
python experiments/encoder_robustness.py
python experiments/analyze_encoder.py
PYTHONPATH=src python -m pytest tests
```

The two sweep parts took about 50 min and 25 min on 2 cores each. Run them detached (`setsid nohup ... &`).
Files in `results/encoder/`: `rates_*.csv` (rate of every scheme at every gamma), `predicted_thresholds.csv`, `sweep_encoder_part*.csv` (raw
accuracy curves), `copies_needed_by_seed.csv`, `advantage_summary.csv`, `threshold_by_seed.csv`, `threshold_summary.csv`, `robust_*.csv`,
`trained_*.npz` (encoder and decoder parameters), and the figures above.
