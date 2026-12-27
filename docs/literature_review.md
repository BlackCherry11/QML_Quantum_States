# Literature review: learning with quantum memory

Status: December 2026. Scope: the result we reproduce, what has been done since, and where a novel contribution can still fit.

## 1. Core result we reproduce

**Huang, Broughton, Cotler, Chen, Li, Mohseni, Neven, Babbush, Kueng, Preskill, McClean, "Quantum advantage in learning from experiments", Science 376, 1182 (2022), arXiv:2112.00778.**

- Setting: a learner receives copies of an unknown quantum state (or uses an unknown process). A *conventional* learner measures one copy at a time and stores only classical outcomes. A *quantum-enhanced* learner can store copies in quantum memory and measure them jointly.
- Task used in their Fig. 2: state rho = (I + a P) / 2^n with a = +-0.95 and P an unknown n-qubit Pauli. The learner is shown two Paulis and must say which one has the larger |tr(Q rho)|.
- Conventional learners (any single-copy strategy, including adaptive ones) need Omega(2^n) copies. The quantum-enhanced learner does a Bell-basis measurement on two copies and needs O(n)-independent copies (a few).
- Learning step: a recurrent neural network trained on simulated measurement records, then applied to hardware data. Hardware: up to 40 qubits (20 + 20 for two copies) on Google Sycamore. They report >10^5 fewer experiments for the quantum-enhanced learner.
- The underlying theory: Huang, Kueng, Preskill, PRL 126, 190505 (2021) and Chen, Cotler, Huang, Li, FOCS 2021 (exponential separations with and without quantum memory).

## 2. Work since 2022 (relevant to our next steps)

| Paper | What it shows | Consequence for us |
|---|---|---|
| Chen, Gong, Ye, "Optimal tradeoffs for estimating Pauli observables" (arXiv:2404.19105, 2024) | With k qubits of quantum memory, estimating all Pauli observables needs Theta~(min{2^n/eps^2, 2^(n-k)/eps^4}) copies. Purity testing with k memory qubits: Theta(min{2^(n-k), 2^(n/2)}); memory below n/2 gives nothing. | The limited-memory curve is already known in theory. A simulation that maps it numerically is a check, not a new result. |
| Cotler, Gong, Kannan, "Noisy quantum learning theory" (arXiv:2512.10929, Dec 2025; Nat. Commun. 2026) | Two-copy (Bell / SWAP) advantages are fragile. Purity testing loses its exponential advantage under one layer of depolarizing noise. For Pauli shadow tomography with noise rate lambda, single-copy and limited-memory protocols need a number of samples exponential in n (scaling like (1-lambda)^(-n)); the noisy two-copy protocol keeps an advantage, but it is only polynomial in the noise and vanishes as lambda -> 1. They name noise-robust structure and restricted-resource models as open problems. | Noise kills the clean exponential gap. Any claim must state the noise level. |
| Chen et al., "Noise threshold for learning with quantum memory" (arXiv:2611.34474, Nov 2026) | For Pauli memory noise with eigenvalues (lx, ly, lz), no exponential advantage is possible when lx^2 + ly^2 + lz^2 <= 1. Coded memories get within 1% of this threshold. Superconducting experiment with 9 Bell pairs; a 3-qubit repetition code turns a shrinking advantage into a growing one. | The "noise + memory + hardware" study we had in mind has very recently been done, including error-corrected memory on hardware. We should not present that as novel. |
| "Absence and presence of noise-robust quantum learning advantage" (arXiv:2612.11662, Dec 2026) | In one dimension, fixed depolarizing noise on every copy removes the advantage; in two and three dimensions specially built states keep it. Section S14 treats weak amplitude damping of every delivered copy, without a threshold. Memory decoherence is left open. | Energy relaxation in two-copy learning is not untouched. A threshold for decay of the stored copy is still open there. |
| "Entanglement-induced provable and robust quantum learning advantages" (arXiv:2410.03094) | Robust learning advantage based on entanglement. | Related; check against our framing. |

## 3. Where a novel angle can still fit

The theory side (limits with noise and finite memory) is now crowded. The open space is on the **learning** side, which also keeps the work clearly in QML:

1. **Learned, noise-aware decoders.** The theory papers use fixed estimators (sample means of Bell outcomes). On a noisy device the optimal post-processing depends on the unknown noise. A model trained on the measurement records (logistic regression up to a small neural network) can learn the noise-aware estimator. Question: how much of the advantage does a learned decoder recover close to the threshold of arXiv:2611.34474, compared with the fixed estimator? This is testable in simulation and on IBM hardware.
2. **Unsupervised structure discovery.** Use PCA or clustering on Bell-sample records to find the hidden Pauli or to group states without labels, and compare the copies this needs with and without quantum memory.
3. **Realistic device noise rather than ideal Pauli channels.** Run the protocol on IBM hardware with its calibrated noise and compare the observed sample complexity curve to the theoretical threshold.

Recommendation: angle 1, with the memory noise modelled as amplitude damping (energy relaxation, the dominant T1 noise on superconducting memories) rather than the Pauli channels the threshold paper treats. Use angle 1 as the main contribution, with 2 as the QML-central analysis in the reproduction and 3 as the hardware validation. Before committing, read arXiv:2612.11662 in full to make sure it does not already cover learned decoders.

## 4. Plan for the reproduction (this repo)

- Exact numpy simulation, n = 2 to 10 qubits.
- Conventional learner: random Clifford classical shadows (single copy). Also random Pauli-basis shadows as a second baseline.
- Quantum-enhanced learner: Bell measurement on two copies.
- Learning step: a classifier trained on features of the measurement records chooses which Pauli is the hidden one, compared with the fixed estimator.
- Output: copies needed for 70% and 90% accuracy against n, with seed spread.

## References

- H.-Y. Huang et al., Science 376, 1182 (2022), arXiv:2112.00778.
- H.-Y. Huang, R. Kueng, J. Preskill, PRL 126, 190505 (2021), arXiv:2101.02464.
- S. Chen, J. Cotler, H.-Y. Huang, J. Li, FOCS 2021, arXiv:2111.05881.
- S. Chen, W. Gong, Q. Ye, arXiv:2404.19105 (2024).
- J. Cotler, W. Gong, I. Kannan, arXiv:2512.10929 (2025).
- M. Chen et al., arXiv:2611.34474 (2026).
- arXiv:2612.11662 (2026).
- arXiv:2410.03094 (2024).
