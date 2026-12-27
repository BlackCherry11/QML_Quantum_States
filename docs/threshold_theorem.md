# A threshold theorem for two-copy learning with a noisy, possibly non-unital and flagged, memory

This note states and proves the rule that studies 1 and 2 found numerically: the two-copy (Bell) learner keeps its exponential
advantage exactly when the per-qubit rate $r_\mu = \tfrac1k\,\mathbb E_Q \log_2 \mu(Q)$ of the stored-copy channel is above $-1$. It
also proves a weaker bound that holds for every measurement on the stored and fresh copies, compares both with Chen et al.
(arXiv:2611.34474), and checks every statement against the simulations. Anything that is not proved is marked **heuristic** or
**open**.

## 0. Summary

| statement | status |
|---|---|
| **Theorem 1.** For the Bell learner with any flagged, non-unital block memory, the copies needed grow as $2^{(-r_\mu+o(1))n}$ when $r_\mu>-1$, and as at least $2^{(1-o(1))n}$ when $r_\mu\le -1$. Upper and lower bounds match. The advantage over single-copy learners survives **iff** $r_\mu>-1$. | proved |
| **Lemma 3.** The two extra information channels that non-unital and flagged memories open (flag statistics alone, and the decayed copy acting as a known reference) always have rate $\le -1$. They can never carry an exponential advantage. | proved |
| **Theorem 2.** For a fixed memory channel, *any* pair measurement chosen in advance (not only Bell) needs at least $2^{(\min(1,-r_{1/2})-o(1))n}$ copies, where $r_{1/2}\ge r_\mu$ is built from the quantum $\chi^2_{1/2}$ divergence. | proved (non-adaptive protocols) |
| **Corollary 3.** For Pauli memories, and for perfect erasure memories (dual-rail, one-hot), $r_{1/2}=r_\mu$, so Bell sampling is exponent-optimal and the threshold $r_\mu=-1$ is exact among all such protocols. | proved |
| Bare amplitude damping: Bell threshold $\gamma^*=1/2$. No pair protocol can beat single-copy learners for $\gamma\ge 3/5$. The window $[0.5,0.6)$ is open. Both numbers are for a qubit stored without rotation; rotating it first moves them to 0.510 and 0.625 (section 6.4). | proved |
| Finite $n$: $r^*(n)\approx -1 - z_\alpha\sigma/\sqrt n$ explains why 70% thresholds approach the limit from above and 90% thresholds from below. It matches the measured thresholds to within 0.017 at $n\ge4$. A semi-analytic model matches them to within 0.005. | heuristic (CLT), checked |
| Chen et al.'s $\lambda_X^2+\lambda_Y^2+\lambda_Z^2\le1$ is a P-averaged converse (an arithmetic mean). The geometric mean for Bell sampling is **already in Chen et al.** (their Eq. 2) for Pauli noise and channel learning. | reconciled, see section 8 |

Important correction to earlier notes. We had read Chen et al.'s rule as conflicting with ours. It does not. Chen et al. state
both means for Pauli memory noise: the geometric mean for what Bell sampling achieves, and the arithmetic mean for what no
entangled-probe protocol can beat. So the geometric-mean rule itself is **not new**. What is new here is (i) its extension, with
matching upper and lower bounds, to non-unital memories and to flags that do not come from Pauli noise, in the two-copy *state*-learning task (their Eq. (17) is already
the flagged rule for Pauli noise with syndromes), (ii) Theorem 2,
a typical-Pauli converse over all pair measurements for a fixed memory, which for Pauli memories shows that Bell sampling cannot be
beaten without changing the memory channel (encoding, frame) or adapting, and (iii) the amplitude-damping numbers $1/2$ and $3/5$
and the optimality of erasure encodings.

## 1. Setting

**Task** (Huang et al., Science 2022). Unknown state $\rho_P=(I+aP)/2^n$ with $P$ a uniformly random non-identity $n$-qubit Pauli,
$a\in\{\pm a_0\}$, $a_0\in(0,1]$ known (0.95 in the simulations), sign unknown. After collecting data the learner gets a pair
$\{Q_1,Q_2\}$ in random order, one of which is $P$ and the other uniform among the other non-identity Paulis. It must say which is
$P$. Accuracy is averaged over $P$, the decoy, the sign and the data. $N_\alpha(n)$ is the smallest number of copies of $\rho_P$
that reaches average accuracy $\alpha\in(1/2,1)$.

**Memory.** The qubits are split into $n/k$ blocks of $k$. In each round one copy is stored. Each block goes through the same
*flagged instrument* $\{\mathcal N_f\}_{f\in F}$, a set of completely positive maps from $k$ qubits to $k$ qubits with
$\sum_f\mathcal N_f$ trace preserving. This covers an encoder, noise on all physical qubits, a decoder and an ancilla readout giving the
flag $f$ (study 2). With $|F|=1$ it is a plain channel (study 1). Transfer tables, with Pauli strings $\sigma_i$ on a block:

$$T_f[i,j]=2^{-k}\,\mathrm{tr}\big(\sigma_i\,\mathcal N_f(\sigma_j)\big),\qquad \textstyle\sum_f T_f[0,0]=1 .$$

**Bell learner.** The fresh copy is noiseless. The stored copy and the fresh copy are measured in the Bell basis $\{|\beta_b\rangle\}$,
the joint eigenbasis of all $Q\otimes Q$. The eigenvalue is $s_Q(b)=\pm1$, and $\Pi_b=4^{-n}\sum_Q s_Q(b)\,Q\otimes Q$. One round uses
2 copies and returns $(f,b)$, with $f$ the vector of block flags. The learner keeps all of $b$ (all $s_Q$ at once), which is at least as
much as the $v_P,v_R$ the simulations use.

**Letter factors.** For a block Pauli $Q$ (index 0 = identity), with $p_f=T_f[0,0]$ and flags with $p_f=0$ dropped:

$$\mu(Q)=\sum_f\frac{T_f[Q,Q]^2}{p_f},\quad \alpha(Q)=\sum_f\frac{T_f[0,Q]^2}{p_f},\quad \beta(Q)=\sum_f\frac{T_f[Q,0]^2}{p_f},\quad \xi(Q)=\sum_f\frac{T_f[Q,0]\,T_f[Q,Q]}{p_f}.$$

All four equal 1 at $Q=I$. $\mu$ is the factor of studies 1 and 2. $\alpha\neq0$ only if the flag statistics depend on the stored state,
and $\beta\neq0$ only if the channel is non-unital. The per-qubit **rates** are
$r_x=\tfrac1k\mathbb E_{Q}\log_2 x(Q)$ with $Q$ uniform over all $4^k$ block Paulis, identity included, and $\log_2 0=-\infty$.

For an $n$-qubit Pauli $Q=\bigotimes_b Q_b$ write $M(Q)=\prod_b\mu(Q_b)$, and $A,B,C$ for the products of $\alpha,\beta,\xi$.

**Assumptions.** (A1) i.i.d. identical blocks (same $\gamma$ on every physical qubit). (A2) Noiseless fresh copy, Bell measurement and
readout. (A3) The learner knows the instrument and $a_0$ (the trained decoder of the simulations approximates this). (A4) For
Theorem 2, the pair measurements are fixed in advance (non-adaptive). (A5) Single-copy baseline: see Proposition 0.

## 2. Single-copy baseline

**Proposition 0.** (a) Clifford classical shadows reach any fixed accuracy with $O(2^n)$ copies (Huang, Kueng, Preskill 2020;
our simulations give about $1.5\cdot2^n$). (b) Any single-copy learner whose measurements are fixed in advance needs
$N_\alpha\ge 2^{(1-o(1))n}$.

*Proof of (b).* For a POVM $\{M_x\}$ on one copy, $p_P(x)-p_0(x)=a\,2^{-n}\mathrm{tr}(M_xP)$ and $p_0(x)=2^{-n}\mathrm{tr}M_x$. Using
$\sum_P \mathrm{tr}(M_xP)^2=2^n\mathrm{tr}M_x^2\le 2^n(\mathrm{tr}M_x)^2$ (sum over all $4^n$ Paulis),
$\sum_{P\ne I}\chi^2(p_P\|p_0)\le a^2\sum_x\mathrm{tr}M_x=a^2 2^n$, so $\mathbb E_{P\ne I}\chi^2\le a^2 2^n/(4^n-1)$. The rest is the
argument of step (C) below with $\theta=2^{-n(1-\delta/2)}$. $\square$

Adaptive single-copy learners also need $\Omega(2^n)$ (Huang et al. 2022, Chen–Cotler–Huang–Li 2021, Chen–Gong–Ye 2024). For exactly this pair task,
Theorem 7 of Huang et al. gives an explicit bound at $a_0=0.9$. The same argument for general $a_0$ gives
$N_\alpha\ge\frac{2^n+1}{\kappa}\ln\frac{1}{3/2-\alpha}$ with $\kappa=-\tfrac12\ln(1-a_0^2)$. At $a_0=0.95$ and 70% accuracy that is $0.192\,(2^n+1)$: 49 copies
at $n=8$ and 12,564 at $n=16$ (`experiments/single_copy_reference.py`).

## 3. The exact law of the Bell data, and its $\chi^2$

**Lemma 1 (data law).** Under $(P,a)$,

$$p_{P,a}(f,b)=4^{-n}\big[\pi_f(P)+m_f(P)\,s_P(b)\big],\quad \pi_f(P)=T_f[0,0]+aT_f[0,P],\quad m_f(P)=a\big(T_f[P,0]+aT_f[P,P]\big),$$

where $T_f=\bigotimes_bT_{f_b}$ on $n$ qubits. Given $f$, every $s_Q$ with $Q\notin\{I,P\}$ is an unbiased coin, and $s_Q$ is
uncorrelated with $s_P$.

*Proof.* $p(f,b)=\mathrm{tr}[(\mathcal N_f(\rho_P)\otimes\rho_P)\Pi_b]=4^{-n}\sum_Qs_Q(b)\,\mathrm{tr}(Q\mathcal N_f(\rho_P))\,\mathrm{tr}(Q\rho_P)$, and
$\mathrm{tr}(Q\rho_P)=\delta_{Q,I}+a\delta_{Q,P}$. Then $\mathrm{tr}\,\mathcal N_f(\rho_P)=\pi_f$ and
$\mathrm{tr}(P\mathcal N_f(\rho_P))=T_f[P,0]+aT_f[P,P]$. For the second claim, $4^{-n}\sum_b s_Q(b)=\delta_{Q,I}$ and
$s_Ps_Q=\pm s_{PQ}$ with $PQ\ne\pm I$. $\square$

**Lemma 2 ($\chi^2$ identity).** With $p_0$ the law under $\rho=I/2^n$,

$$\chi^2(p_{P,a}\,\|\,p_0)=a^2\big[A(P)+B(P)+2a\,C(P)+a^2M(P)\big].$$

*Proof.* $p_0(f,b)=4^{-n}T_f[0,0]$ and $p-p_0=4^{-n}[aT_f[0,P]+m_f s_P]$. Summing over $b$ kills the cross term:
$\chi^2=\sum_f[a^2T_f[0,P]^2+m_f^2]/T_f[0,0]$. Expanding $m_f^2$ and using the product form of $T_f$ and of $T_f[0,0]$ over blocks,
each of the four sums over $f=(f_1,\dots,f_{n/k})$ factorises into the block letter factors. $\square$

Checked against brute-force density matrices and explicit Bell projectors (72 cases: bare AD, T2 = T1, dual-rail, repetition, a trained
1.5-qubit code, both signs of $a$): maximum error $7\times10^{-16}$ (`results/theorem/chi2_identity_check.csv`).

**Lemma 3 (the extra channels are classical-rate).** For every flagged instrument, $r_\alpha\le-1$, $r_\beta\le-1$ and
$|\xi(Q)|\le\sqrt{\beta(Q)\mu(Q)}$.

*Proof.* Let $E_f=\mathcal N_f^\dagger(I)$, so $0\le E_f$ and $\sum_fE_f=I$. Then $T_f[0,Q]=2^{-k}\mathrm{tr}(E_fQ)$ and
$\sum_Q T_f[0,Q]^2=2^{-k}\mathrm{tr}E_f^2$. In the eigenbasis $E_f=\sum_ie_{fi}|i\rangle\langle i|$,
$\mathrm{tr}E_f^2/\mathrm{tr}E_f\le\sum_ie_{fi}$, so $\sum_Q\alpha(Q)\le\sum_{f,i}e_{fi}=\mathrm{tr}I=2^k$. Similarly, with
$\omega_f=2^{-k}\mathcal N_f(I)\ge0$, $T_f[Q,0]=\mathrm{tr}(Q\omega_f)$ and $\sum_QT_f[Q,0]^2=2^k\mathrm{tr}\omega_f^2\le2^kp_f^2$,
so $\sum_Q\beta(Q)\le2^k$. By Jensen (concavity of $\log$), $k\,r_\alpha=\mathbb E_Q\log_2\alpha(Q)\le\log_2(2^k/4^k)=-k$, and the same
for $\beta$. The last claim is Cauchy–Schwarz over $f$. $\square$

Physical reading: $\alpha$ is what reading the flags alone reveals (a single-copy measurement of the stored copy), and $\beta$ is the
"decayed copy is the known state $|0\dots0\rangle$" effect of study 1 point 4 (a single-copy measurement of the fresh copy). Lemma 3
says that both channels are at best as good as a single-copy learner on typical Paulis. This is why the non-unital part did not change
the threshold in study 1.

**Lemma 4 (typical Paulis).** Let $Q$ be uniform over non-identity $n$-qubit Paulis and $x\in\{\alpha,\beta,\mu\}$. For every
$\delta>0$, $\Pr\big[\tfrac1n\log_2X(Q)>r_x+\delta\big]\to0$, and if $r_x>-\infty$ also
$\Pr\big[\tfrac1n\log_2X(Q)<r_x-\delta\big]\to0$.

*Proof.* Up to total-variation distance $4^{-n}$, the blocks $Q_b$ are i.i.d. uniform over $4^k$ letters, and $\log_2X=\sum_b\log_2x(Q_b)$ is
a sum of $n/k$ i.i.d. terms that are bounded above. The weak law of large numbers applies, with truncation from below when the mean is
$-\infty$. $\square$

## 4. Theorem 1: Bell learner, matching bounds

**Theorem 1.** Under (A1)–(A3), for every $\alpha\in(1/2,1)$ the best Bell+flag learner satisfies:

1. if $r_\mu>-1$: $\displaystyle\lim_{n\to\infty}\tfrac1n\log_2N^{\rm Bell}_\alpha(n)=-r_\mu$;
2. if $r_\mu\le-1$: $\displaystyle\liminf_{n\to\infty}\tfrac1n\log_2N^{\rm Bell}_\alpha(n)\ge-\max(r_\mu,r_\alpha,r_\beta)\ge1$.

With Proposition 0, the Bell learner has an exponential advantage over single-copy learners **if and only if $r_\mu>-1$**. At
$r_\mu=-1$ exactly, the exponents tie and subexponential factors decide. The rate does not depend on $a_0$.

*Proof of the upper bound (achievability) in 1.* Run maximum likelihood over the four simple hypotheses $(Q_i,\pm a_0)$ and output
the Pauli. By the union and Bhattacharyya bounds, $\Pr[\text{wrong}\mid Q_1,a]\le\sum_{a'}\mathrm{BC}(p_{Q_1,a},p_{Q_2,a'})^{N/2}\le 2e^{-(N/2)\min_{a'}H^2}$,
with $H^2=1-\mathrm{BC}$. Lower-bound $H^2$: $H^2=\tfrac12\sum(\sqrt p-\sqrt q)^2\ge\tfrac14\sum(p-q)^2/(p+q)$. By Lemma 1 and
$|aT_f[0,P]|\le T_f[0,0]$ (because $|\mathrm{tr}(E_fP)|\le\mathrm{tr}E_f$), $p+q\le8\cdot4^{-n}T_f[0,0]$. Expanding $(p-q)^2$ and summing over $b$ (all
cross terms average to 0 because $Q_1\ne Q_2$, both $\ne I$):

$$H^2(p_{Q_1,a},p_{Q_2,a'})\ \ge\ \frac1{32}\sum_f\frac{m_f(Q_1)^2}{T_f[0,0]}=\frac{a^2}{32}\big[B+2aC+a^2M\big](Q_1)\ \ge\ \frac{a^4}{32}M(Q_1)\Big(1-\tfrac2{|a|}\sqrt{B/M}\Big).$$

Since $r_\beta\le-1<r_\mu$ (Lemma 3), Lemma 4 applied to $\log_2(B/M)$ (i.i.d. terms with negative mean) gives $B/M\to0$ and
$M\ge2^{n(r_\mu-\delta/2)}$ for all but a vanishing fraction of $Q_1$. With $N=2^{n(-r_\mu+\delta)}$ the error is then
$\le2\exp(-c\,2^{n\delta/2})$ on typical pairs, so the accuracy tends to 1. $\square$

*Proof of the lower bounds (converse) in 1 and 2.* (C) Any decision rule satisfies
$\Pr[\text{correct}\mid Q_1,Q_2,a]\le\tfrac12+\tfrac12\mathrm{TV}(p^{N/2}_{Q_1,a},p^{N/2}_{Q_2,a})$. The triangle inequality through
$p_0$, then Pinsker and $\mathrm{KL}\le\chi^2$ per round, give $\mathrm{TV}(p_Q^{N/2},p_0^{N/2})\le\sqrt{N\chi^2(Q)/4}$. Both elements of the
pair are marginally uniform, so

$$\text{accuracy}\le\tfrac12+\mathbb E_Q\min\big(1,\sqrt{N\chi^2(Q)/4}\big).$$

By Lemma 2 and $2|a||C|\le B+a^2M$, $\chi^2\le a^2(A+2B+2a^2M)$. By Lemma 4 this is $\le5\cdot2^{n(r_{\max}+\delta/2)}$ for typical $Q$,
with $r_{\max}=\max(r_\mu,r_\alpha,r_\beta)$. With $N=2^{n(-r_{\max}-\delta)}$ the accuracy tends to $1/2$. In case 1, $r_{\max}=r_\mu$ by Lemma 3.
In case 2, $r_{\max}\le-1$. $\square$

## 5. Theorem 2: any pair measurement, fixed memory channel

Now let the stored copy go through any CPTP map $\mathcal N$ (encoder, noise, any output system, flags included), and let round $t$ apply
any POVM $M^{(t)}$, fixed in advance, to $\mathcal N(\rho)\otimes\rho$. Write $\tau=\mathcal N(I)/2^n$ and $D_P=\mathcal N(P)/2^n$. The
quantum $\chi^2_{1/2}$ factor is

$$\mu_{1/2}(P)=\mathrm{tr}\big(D_P\,\tau^{-1/2}D_P\,\tau^{-1/2}\big),$$

with the inverse taken on the support of $\tau$, which contains the range of $\mathcal N(P)$. For a block-product memory it factorises,
$\mu_{1/2}(P)=\prod_b\mu_{1/2}(P_b)$, and gives the rate $r_{1/2}$.

**Lemma 5 (measured $\chi^2$ is at most SLD, which is at most $\chi^2_{1/2}$).** For $\sigma\ge0$, Hermitian $X$ supported in $\mathrm{supp}\,\sigma$
and any POVM: $\sum_x\mathrm{tr}(M_xX)^2/\mathrm{tr}(M_x\sigma)\le\mathrm{tr}(XL)\le\mathrm{tr}(X\sigma^{-1/2}X\sigma^{-1/2})$, where
$(\sigma L+L\sigma)/2=X$.

*Proof.* $\mathrm{tr}(M_xX)=\mathrm{Re}\,\mathrm{tr}(M_x\sigma L)$, and Cauchy–Schwarz gives
$|\mathrm{tr}(M_x\sigma L)|^2\le\mathrm{tr}(M_x\sigma)\,\mathrm{tr}(M_xL\sigma L)$. Summing, $\sum_x\mathrm{tr}(M_xL\sigma L)=\mathrm{tr}(\sigma L^2)=\mathrm{tr}(XL)$.
In the eigenbasis of $\sigma$, $\mathrm{tr}(XL)=\sum_{ij}2|X_{ij}|^2/(t_i+t_j)\le\sum_{ij}|X_{ij}|^2/\sqrt{t_it_j}$ (AM–GM). $\square$

**Lemma 6 (single-copy terms vanish on average).** Write
$\mathcal N(\rho_P)\otimes\rho_P=\sigma+aX_1+aX_2+a^2X_3$, with $\sigma=\tau\otimes\tfrac I{2^n}$, $X_1=D_P\otimes\tfrac I{2^n}$,
$X_2=\tau\otimes\tfrac P{2^n}$, $X_3=D_P\otimes\tfrac P{2^n}$. Write $c_i(P)$ for the measured $\chi^2$ of $X_i$. Then for any POVM,
$\sum_P[c_1(P)+c_2(P)]\le2\cdot2^n$ (sum over all $4^n$ Paulis), and $c_3(P)\le\mu_{1/2}(P)$.

*Proof.* With $A_x=\mathrm{tr}_1[(\tau^{1/2}\otimes I)M_x(\tau^{1/2}\otimes I)]\ge0$, $c_2=\sum_x\mathrm{tr}(A_xP)^2/(2^n\mathrm{tr}A_x)$ and
$\sum_P\mathrm{tr}(A_xP)^2=2^n\mathrm{tr}A_x^2\le2^n(\mathrm{tr}A_x)^2$. So $\sum_Pc_2\le\sum_x\mathrm{tr}A_x=2^n$. For $c_1$ use
$Y_x=\mathcal N^\dagger(\mathrm{tr}_2M_x)/2^n\ge0$ in the same way, with $\sum_x\mathrm{tr}Y_x=\mathrm{tr}\,\mathcal N(I)=2^n$. For $c_3$, Lemma 5 with
$\sigma=\tau\otimes I/2^n$ gives $\mathrm{tr}(X_3\sigma^{-1/2}X_3\sigma^{-1/2})=\mu_{1/2}(P)\cdot2^n\mathrm{tr}(P^2)/4^n=\mu_{1/2}(P)$. $\square$

**Theorem 2.** Under (A1), (A2), (A4), every such protocol has
$\liminf_n\tfrac1n\log_2N_\alpha\ge\min(1,-r_{1/2})$ for every $\alpha\in(1/2,1)$. Since $\mu\le\mu_{\rm SLD}\le\mu_{1/2}$ (Lemma 5 applied to the
Bell+flag measurement), $r_\mu\le r_{1/2}$.

*Proof.* Rounds are independent, so $\mathrm{KL}=\sum_t\mathrm{KL}_t\le\sum_t\chi^2_t$, and
$\chi^2_t\le3a^2(c_1+c_2)_t+3a^4\mu_{1/2}(P)$. By Lemma 6 and Markov's inequality, $\sum_t(c_1+c_2)_t\le N2^{-n(1-\delta/2)}$ except
on a fraction $\lesssim2^{-n\delta/2}$ of Paulis. Lemma 4 bounds $\mu_{1/2}$ on typical Paulis. Then argue as in (C) with
$N=2^{n(\min(1,-r_{1/2})-\delta)}$. $\square$

**Corollary 3 (when Bell sampling is optimal).**
(a) *Pauli memories* (study 1's twirled models, Chen et al.'s setting): $\tau=I/2^n$ and $D_P=\lambda_PP/2^n$, so
$\mu_{1/2}=\lambda_P^2=\mu$. For a fixed Pauli memory, no non-adaptive pair measurement beats Bell sampling in the exponent, and the
geometric-mean threshold $\prod_{\ell\in\{I,X,Y,Z\}}\lambda_\ell^{2}=2^{-4}$, i.e. $\big(\lambda_X\lambda_Y\lambda_Z\big)^{1/2}=1/2$, is exact.
(b) *Perfect erasure memories*: an isometric encoding $\mathcal E$ into a code space $\mathcal C$ with
$\mathcal N(\mathcal E X\mathcal E^\dagger)=(1-\gamma)\mathcal EX\mathcal E^\dagger+\gamma\,\mathrm{tr}(X)\,\omega$ and $\omega\perp\mathcal C$. Then
$\tau=\tfrac{1-\gamma}{2^k}\Pi_{\mathcal C}+\gamma\omega$ and $D_Q=\tfrac{1-\gamma}{2^k}\mathcal EQ\mathcal E^\dagger$, so $\mu_{1/2}(Q)=1-\gamma=\mu(Q)$ for
$Q\ne I$. Any encoding into the single-excitation subspace is of this type under amplitude damping: on that subspace the no-jump Kraus
operator is $\sqrt{1-\gamma}\,I$, and every jump goes to the vacuum. This covers dual-rail ($k=1$) and the one-hot code study 2's training found
($k=2$), so their thresholds $1-2^{-k/(1-4^{-k})}$ (0.603 and 0.772) are exact among all pair measurements for that memory.

*Proof.* Direct substitution. $\square$

## 6. Amplitude damping, closed forms

Per qubit, $T=\begin{psmallmatrix}1&0&0&0\\0&\sqrt{1-\gamma}&0&0\\0&0&\sqrt{1-\gamma}&0\\\gamma&0&0&1-\gamma\end{psmallmatrix}$ and
$\tau=\mathrm{diag}(1+\gamma,1-\gamma)/2$.

| letters $(I,X,Y,Z)$ | factor | per-qubit rate | threshold ($r=-1$) |
|---|---|---|---|
| Bell, $\mu$ | $1,\ 1-\gamma,\ 1-\gamma,\ (1-\gamma)^2$ | $\log_2(1-\gamma)$ | $\gamma^*=1/2$ |
| any pair protocol, $\mu_{1/2}$ | $1,\ q,\ q,\ q^2$ with $q=\sqrt{\tfrac{1-\gamma}{1+\gamma}}$ | $\tfrac12\log_2\tfrac{1-\gamma}{1+\gamma}$ | $\gamma=3/5$ |
| $\alpha$, $\beta$ | $\alpha$: $1,0,0,0$; $\beta$: $1,0,0,\gamma^2$ | $-\infty$ | (never) |
| Chen-type arithmetic mean of the twirl | $\tfrac14\sum_\ell\mu_\ell$ | $\log_2\tfrac{(2-\gamma)^2}{4}$ | $\gamma=2-\sqrt2\approx0.586$ |

**6.3 The open window (heuristic).** Between $\gamma=0.5$ and $0.6$, Theorem 2 does not rule out a measurement that beats Bell sampling
by using the non-unital part. As a tighter estimate we computed the exact per-Pauli SLD value $\mathrm{tr}(X_3L)$ (the best $\chi^2$ of a
measurement tailored to that one Pauli, which upper-bounds every fixed measurement) for random Paulis up to $n=9$
(`experiments/sld_rate_ad.py`). Fitted per-qubit slopes at these sizes are $-0.85$ ($\gamma=0.5$), $-0.95$ (0.55), $-1.00$ (0.57) and $-1.08$ (0.6).

**Correction (2026-12-27).** An earlier version read these slopes as a limit near $\gamma=0.57$. That was a small-size effect. For a Pauli with $m$ letters X or Y,
the SLD value is $\mu_{1/2}(P)$ times $\mathbb E\,\mathrm{sech}(LW_m/2)$, with $L=\ln\frac{1+\gamma}{1-\gamma}$ and $W_m$ a simple random walk of $m$ steps. That
factor falls only like $m^{-1/2}$, so the exponent is $r_{1/2}$ and the limit is again $\gamma=0.6$. The script now evaluates this exactly at large $n$.

Whether anything beats Bell sampling for $\gamma\in(0.5,0.6)$ is **open**. A measurement that does would have to use the
$I\to I+\gamma Z$ part on typical, mostly non-Z-type, Paulis.

**6.4 Rotating the qubit before storage.** A rotation before storage changes the memory channel, so it has its own thresholds. With $u=\sqrt{1-\gamma}$, the three
Bell contrasts have a sum of at most $2u+u^2$ (the sum of the singular values of the Bloch matrix) for any rotations before and after storage. Their product is
largest when each is $(2u+u^2)/3$, which moves the Bell threshold from 0.500 to 0.510, the value training found in study 2. The three values of $\mu_{1/2}$ always sum to
$2q+q^2$, so the limit for any pair measurement moves from 0.600 to 0.625.

## 7. Checks against the numerics

**7.1 Rates and thresholds** (`experiments/check_threshold_theorem.py`, `results/theorem/thresholds_theorem.csv`). Every inequality of Lemmas
3, 5 and 6 holds for every scheme and every $\gamma$ on the grid (assertions in the script). $r_\alpha$ and $r_\beta$ are $\le-1$ everywhere.

| memory | Bell $\gamma^*$ (Thm 1) | measured, n = 10, 70% / 90% | any pair protocol, bound (Thm 2) |
|---|---|---|---|
| bare AD | 0.500 | 0.522 / 0.446 | 0.600 |
| T2 = T1 | 0.370 | 0.385 / 0.328 | 0.407 |
| repetition | 0.454 | 0.465 / 0.394 | 0.586 |
| [[4,2,2]] | 0.498 | 0.511 / 0.436 | 0.612 |
| dual-rail | 0.603 | 0.608 / 0.525 | **0.603 (tight)** |
| trained 2+1 ancilla | 0.663 | 0.678 / 0.595 | 0.775 |
| one-hot (= trained 2+2) | 0.772 | 0.759 / 0.716 | **0.772 (tight)** |

For the trained 1.5-qubit code, $r_{1/2}$ is well above $r_\mu$. A better decoder or measurement for that encoder might exist. It is worth a
look before the paper claims that code is optimal.

**7.2 Lemmas 5 and 6 with random measurements.** 80 random rank-one two-copy POVMs (bare AD $n=1,2$, dual-rail, T2 = T1 $n=2$): the measured
$\chi^2$ of $X_3$ is at most $0.47\,\mu_{1/2}$, and $\sum_P(c_1+c_2)$ reaches at most $0.78$ of the bound $2\cdot2^n$
(`results/theorem/converse_lemma_check.csv`).

**7.3 Finite $n$ (heuristic, CLT).** For a fixed accuracy $\alpha$, a fraction $2\alpha-1$ of the Paulis must be visible, so what counts is
the $(2\alpha-1)$-upper quantile of $\log_2M(P)$, not its mean. Writing $\log_2M(P)\approx nr+\sigma\sqrt n\,Z$ (with $\sigma$ the per-qubit standard
deviation of $\log_2\mu$) and comparing with $\approx2^n$ classical copies gives

$$r^*(n)\approx-1-\frac{z_\alpha\,\sigma}{\sqrt n},\qquad z_\alpha=\Phi^{-1}(2-2\alpha)\quad(z_{0.7}=+0.25,\ z_{0.9}=-0.84).$$

So 70% thresholds lie above the limit and 90% thresholds below, both converging like $n^{-1/2}$, as seen in studies 1 and 2. A
semi-analytic model (the exact binomial law of the Bell statistic per Pauli weight class, with the signed-mean decision and the measured
Clifford copies as baseline) reproduces the measured thresholds as well (`results/theorem/finite_n_check.csv`):

| model | n | 70%: measured / semi-analytic / CLT | 90%: measured / semi-analytic / CLT |
|---|---|---|---|
| AD stored | 4 | 0.542 / 0.540 / 0.533 | 0.400 / 0.395 / 0.414 |
| AD stored | 10 | 0.522 / 0.524 / 0.520 | 0.446 / 0.445 / 0.442 |
| T2 = T1 | 10 | 0.385 / 0.385 / 0.384 | 0.328 / 0.328 / 0.330 |
| AD both copies | 10 | 0.311 / 0.310 / 0.307 | 0.255 / 0.255 / 0.253 |

At $n\ge4$, all 24 (model, n, accuracy) points agree within about 0.005 (semi-analytic) and 0.017 (CLT). At $n=2$ the CLT is off by up to 0.04, as expected.

## 8. Relation to Chen et al. (arXiv:2611.34474)

What they do (read in full, v2): **channel** learning. The unknown channel is $\Lambda_P(\rho)=(I+\mathrm{tr}(P\rho)P)/2^n$, and the memory holds the
reference half of an entangled probe under per-qubit **Pauli** noise. They allow adaptive rounds, any probe and any encoding. Their Eq. (2) and Fig. 1 state that Bell
sampling achieves the **geometric** mean $\mu=(G_IG_XG_YG_Z)^{1/4}$ of the letter factors $G_\ell=\lambda_\ell^2$, with advantage iff $\mu>1/2$. Their
converse bounds the $P$-averaged $\chi^2$, $\mathbb E_P\chi^2\le(2^nK-1)/(4^n-1)$, with $K=\kappa^m$ and $\kappa=(1+\sum\lambda^2)/2$ for maximally
mixed memory marginals. This is an **arithmetic** mean of the same letter factors, so no entangled-probe protocol gains when
$\sum\lambda^2\le1$. They conjecture this for all protocols (Rényi-2 coherent-information additivity) and show that frames and codes move towards it.
Amplitude damping is listed as future work. For stabilizer codes their letter factor is $\sum_sq_s\lambda_{\ell,s}^2$ over syndromes $s$ (their Eq. (17)). This is our $\mu$
for a Pauli memory with flags, and it gives the dual-rail and one-hot thresholds too once an erasure is written as a flagged Pauli error.

How it fits with this note:

1. **Same rule for Bell sampling.** Our $r_\mu=-1$ is their $\mu=1/2$ for Pauli noise, transferred from channel learning to the two-copy state
   task. Theorem 1 extends it, with a matching converse for the Bell+flag learner, to non-unital memories and non-Pauli flags.
2. **Why their converse is the arithmetic mean.** Bounding $\mathbb E_P\chi^2(P)$ weights each Pauli by its signal. That average is dominated by
   exponentially rare low-weight Paulis ($\mathbb E_P\lambda_P^2=((1+\sum\lambda^2)/4)^n$, while a typical Pauli has $\lambda_P^2\approx2^{n\,\mathbb E\log_2\lambda^2}$).
   A fixed-accuracy task needs a constant fraction of *typical* Paulis, which is why the geometric mean appears. By Jensen the arithmetic
   threshold is the more permissive one (0.586 against 0.5 for twirled AD).
3. **What Theorem 2 adds.** For a *fixed* memory channel and non-adaptive pair measurements, a typical-Pauli bound (instead of the $P$-average)
   closes the gap completely for a given Pauli memory: nothing beats Bell sampling in the exponent (Corollary 3a). In their language, the beige region of their Fig. 1b
   (advantage possible but not with Bell sampling) can only be reached by changing the memory channel (frames, codes, which is exactly what they
   do), or possibly by adaptivity or by storing several copies. This is consistent with their findings, and it is a sharper statement than theirs about
   unencoded memories. Caveat: their task and ours differ (channel vs state learning). The same argument carries over to their Bell-probe setting
   because $\omega_0=I/d\otimes I/d$ there, but we have not written that version out.
4. **The open part is the same in both.** An encoder-independent converse (the best over all encodings of the memory) is their Conjecture 1 for Pauli
   noise, and is open here for amplitude damping. Theorem 2 bounds one encoder at a time.

## 9. Assumptions, limits, open problems

- **Proved:** Lemmas 1–6, Theorems 1–2, Corollary 3, Proposition 0(b), and the closed forms of section 6.
- **Cited:** the lower bound for *adaptive* single-copy learners on this exact pair task (Huang et al., Theorem 7), and the $O(2^n)$ Clifford-shadow upper bound.
- **Heuristic:** the finite-$n$ CLT formula (7.3).
- **Open:** (i) adaptive pair protocols and protocols that store several copies (Theorem 2 needs non-adaptivity). (ii) An encoder-independent converse for
  amplitude damping (analogue of Chen et al.'s conjecture). (iii) Whether any measurement beats Bell sampling for bare AD in $\gamma\in(0.5,0.6)$, and
  whether the trained 1.5-qubit code admits a better decoder (its $r_{1/2}$ is well above $r_\mu$). (iv) Noise on both copies: the Bell rate
  $\log_2$ of the squared factors ($\gamma^*=1-2^{-1/2}=0.293$) is supported by the semi-analytic check. The converse of Theorem 2
  still holds with a noisy fresh copy, since that noise only turns one POVM into another, but it need not be tight. With both copies noisy, non-unital Z-type decoys also carry signal (a fraction $\approx2^{-n}$), and we have not
  bounded this formally. (v) Gate and readout noise in the Bell measurement (A2), and unequal $\gamma$ across qubits (A1).
- **Learner knowledge (A3):** achievability uses maximum likelihood with the known instrument. The trained logistic decoder reaches the same
  thresholds in simulation, which section 7 checks, but we have not proved that the trained decoder does.

## Reproduce

```
pip install numpy scipy pandas pytest
PYTHONPATH=src python experiments/check_threshold_theorem.py     # parts a, b, c, about 4 minutes; writes results/theorem/
python experiments/sld_rate_ad.py                                # section 6.3, about 5 minutes (exact large-n part first)
PYTHONPATH=src python -m pytest tests/test_threshold_theorem.py
```

## References

- H.-Y. Huang, M. Broughton et al., *Quantum advantage in learning from experiments*, Science 376, 1182 (2022), arXiv:2112.00778.
- S. Chen, J. Cotler, H.-Y. Huang, J. Li, *Exponential separations between learning with and without quantum memory*, FOCS 2021, arXiv:2111.05881.
- S. Chen, W. Gong, Q. Ye, *Optimal tradeoffs for estimating Pauli observables*, arXiv:2404.19105 (2024).
- H.-Y. Huang, R. Kueng, J. Preskill, *Predicting many properties of a quantum system from very few measurements*, Nat. Phys. 16, 1050 (2020).
- M. Chen et al., *Noise threshold for learning with quantum memory*, arXiv:2611.34474 (2026).
- S. L. Braunstein, C. M. Caves, *Statistical distance and the geometry of quantum states*, PRL 72, 3439 (1994) (measured Fisher information is at most the SLD value).
- K. Temme et al., *The χ²-divergence and mixing times of quantum Markov processes*, J. Math. Phys. 51, 122201 (2010) (the $\chi^2_{1/2}$ family).
