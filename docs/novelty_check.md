# Novelty check: trained encoders for the stored copy (study 2)

Checked December 2026, corrected 2026-12-27 after reading Chen et al. (main text and methods) and section S14 of Li, Ye, Deng, against the literature on quantum-memory learning, erasure (dual-rail) qubits,
amplitude-damping codes and learned or variational error correction.

**Bottom line.** The new part is an exact threshold for energy relaxation of the stored copy, with proofs
(`docs/threshold_theorem.md`), and the proof that Bell sampling is optimal in the exponent for a given Pauli or erasure memory. As far as we found, no one has given
a threshold for energy relaxation of a learner's stored copy. Li, Ye and Deng do treat amplitude damping in two-copy learning, but on every delivered copy, at very
weak damping and without a threshold; they leave memory decoherence open. The flagged rate rule is already in Chen et al. for Pauli noise with syndromes. The codes are not new (dual-rail and one-hot are
known), training codes against amplitude damping is an established method, and the geometric-mean rule for Bell
sampling under Pauli noise is already in Chen et al. Frame the work as a learning-theory
and physics result, with training as the search tool, not as "machine learning discovers new codes".

## What is known and what is new

| Claim from `encoder_results.md` | Status | Closest prior work |
|---|---|---|
| Dual-rail turns T1 decay into a detectable erasure | Known | Kubica et al. 2022 ([2208.05461](https://arxiv.org/abs/2208.05461)); Levine et al. 2023 ([2307.08737](https://arxiv.org/abs/2307.08737)) |
| One-hot (single-excitation, multi-rail) code detects a decay | Known code | [Error Correction Zoo: one-hot code](https://errorcorrectionzoo.org/c/one_hot_quantum), a Chuang-Leung-Yamamoto family member |
| Training finds codes adapted to amplitude damping | Known method | Reimpell, Werner 2005 ([quant-ph/0307138](https://arxiv.org/abs/quant-ph/0307138)); QVECTOR 2017 ([1711.02249](https://arxiv.org/abs/1711.02249)); Meyer et al. 2025 ([2506.11552](https://arxiv.org/abs/2506.11552)); Liu et al. 2025 ([2503.11783](https://arxiv.org/abs/2503.11783)) |
| Standard small codes can be worse than no encoding under T1 | Known in spirit | QVECTOR: the 5-qubit code stops helping after about 3.5 us |
| Error-correcting codes in a quantum learner's memory | Known for Pauli noise | Chen et al. Dec 2026 ([2611.34474](https://arxiv.org/abs/2611.34474)): repetition, random stabiliser and [[32,20,4]] codes, fixed syndrome-aware decoding |
| Geometric-mean rule for Bell sampling; arithmetic-mean bound `lX^2 + lY^2 + lZ^2 <= 1` for any entangled probe | Known for Pauli noise | Chen et al. Dec 2026, Eq. 2; the two rules do not conflict |
| Rate rule with matching upper and lower bounds for non-unital memories and non-Pauli flags, two-copy state learning | New, proved | Extends Chen et al. beyond Pauli noise |
| Rate rule for flagged Pauli memories, including the dual-rail and one-hot thresholds 0.603 and 0.772 | Largely known | Chen et al. Eq. 17 (codes with syndromes), once an erasure is written as a flagged Pauli error |
| Explicit lower bound for single-copy learners, adaptive or not, on this task | Known | Huang et al. 2022 ([2112.00778](https://arxiv.org/abs/2112.00778)), Theorem 7 |
| Two-copy advantage on hardware at 16 qubits with unentangled states | Known | Huang et al. 2022, up to 20 system qubits |
| Chip test of the energy-decay rule, with and without flags | New as far as we found | Chen et al. tested their rule with injected Pauli noise on nine pairs |
| Bound over any fixed two-copy measurement: Bell sampling is optimal in the exponent for a given Pauli, dual-rail or one-hot memory, so gamma* 0.603 and 0.772 are exact for those codes | New, proved (non-adaptive protocols) | None found |
| Bare amplitude damping of the stored copy: Bell threshold gamma* = 0.5; no fixed pair measurement has an exponential advantage for gamma >= 0.6. With a rotation before storage: 0.510 and 0.625 | New, proved | Chen et al. list amplitude damping as a next step. Li, Ye, Deng ([2612.11662](https://arxiv.org/abs/2612.11662), S14) treat weak damping of delivered copies and leave memory decoherence open |
| Erasure flags as the mechanism, and optimality of erasure codes for this task | Mechanism partly known, optimality new as far as we found | Chen et al. use syndrome flags for Pauli noise; they do not mention erasure or dual-rail |
| Block-level erasure (one-hot) beats per-qubit erasure for learning at equal qubit cost | New observation, known code | None found |
| 1.5-qubit-per-logical vacuum/single-excitation code (gamma* 0.68) | Possibly new | Not found; check against amplitude-damping code tables before claiming |

## Recommended framing

Suggested title: *Erasure conversion keeps the quantum-memory learning advantage under energy relaxation.*

1. A threshold theorem for two-copy learning with non-unital memories, extending Chen et al.'s Pauli-noise rule.
2. Exact amplitude-damping numbers for a qubit stored as it is: 0.5 for Bell sampling, and no fixed pair measurement beyond 0.6.
3. Erasure flags are what matter: encoders without a flag gain almost nothing; with a flag the threshold moves from 0.52 to 0.76,
   and the dual-rail and one-hot thresholds are proved exact among fixed two-copy measurements.
4. A trained search under the rate criterion that rediscovers dual-rail and singles out block-level erasure (one-hot) at equal qubit cost.

Credit Chen et al. for the geometric-mean rule under Pauli noise, with and without syndromes, and Huang et al. for the single-copy bound. Say plainly that dual-rail and one-hot are known codes, and cite
the learned-QEC papers above.

## Risks

- Chen et al. name amplitude damping as their next step, so this could be scooped.
- The optimality result covers measurements fixed in advance. Adaptive protocols, and the window between 0.5 and 0.6 for bare
  amplitude damping, are still open.
- At realistic IBM wait times (gamma about 0.005 to 0.03) the gate cost of encoding exceeds the gain. The result matters for
  long storage or short-T1 platforms.
- Read in full text on 2026-12-27: Chen et al. (main text and methods, not the supplement) and section S14 of 2612.11662. Cotler, Gong, Kannan and Seif et al. were
  read only in part. Re-check all four before submission.
