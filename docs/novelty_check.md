# Novelty check: trained encoders for the stored copy (study 2)

Checked December 2026 against the literature on quantum-memory learning, erasure (dual-rail) qubits,
amplitude-damping codes and learned or variational error correction.

**Bottom line.** The new part is the extension to energy-relaxation and flagged (encoded) memories, with proofs
(`docs/threshold_theorem.md` on `exp/threshold-proof`). As far as we found, nobody has studied energy relaxation on a
learner's quantum memory, or used erasure flags to protect it. The codes are not new (dual-rail and one-hot are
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
| Rate rule with matching upper and lower bounds for non-unital and flagged (encoded) memories, two-copy state learning | New, proved | Extends Chen et al. beyond Pauli noise |
| Bound over any fixed two-copy measurement: Bell sampling is optimal for Pauli, dual-rail and one-hot memories, so gamma* 0.603 and 0.772 are exact | New, proved (non-adaptive protocols) | None found |
| Bare amplitude damping: Bell threshold gamma* = 0.5; no two-copy protocol beats single-copy learners for gamma >= 0.6; numerical limit near 0.57 | New; first two proved, last heuristic | Chen et al. and Li, Ye, Deng ([2612.11662](https://arxiv.org/abs/2612.11662)) list amplitude damping as open |
| Erasure flags as the mechanism, and optimality of erasure codes for this task | New as far as we found | Chen et al. never mention erasure, dual-rail or flags |
| Block-level erasure (one-hot) beats per-qubit erasure for learning at equal qubit cost | New observation, known code | None found |
| 1.5-qubit-per-logical vacuum/single-excitation code (gamma* 0.68) | Possibly new | Not found; check against amplitude-damping code tables before claiming |

## Recommended framing

Suggested title: *Erasure conversion keeps the quantum-memory learning advantage under energy relaxation.*

1. A threshold theorem for two-copy learning with non-unital and flagged memories, extending Chen et al.'s Pauli-noise rule.
2. Exact amplitude-damping numbers: 0.5 for Bell sampling, and no two-copy protocol beyond 0.6.
3. Erasure flags are what matter: encoders without a flag gain almost nothing; with a flag the threshold moves from 0.52 to 0.76,
   and the dual-rail and one-hot thresholds are proved exact among fixed two-copy measurements.
4. A trained search under the rate criterion that rediscovers dual-rail and singles out block-level erasure (one-hot) at equal qubit cost.

Credit Chen et al. for the geometric-mean rule under Pauli noise. Say plainly that dual-rail and one-hot are known codes, and cite
the learned-QEC papers above.

## Risks

- Chen et al. name amplitude damping as their next step, so this could be scooped.
- The optimality result covers measurements fixed in advance. Adaptive protocols, and the window between 0.5 and 0.6 for bare
  amplitude damping, are still open.
- At realistic IBM wait times (gamma about 0.005 to 0.03) the gate cost of encoding exceeds the gain. The result matters for
  long storage or short-T1 platforms.
- The full text of 2612.11662 could not be retrieved; its listing says it treats noise on the source state and leaves energy
  relaxation and memory decoherence open. Re-check the full text before submission.
