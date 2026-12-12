"""Numerical checks of the threshold theorem in docs/threshold_theorem.md.

Part A  (rates): for every memory scheme and decay probability gamma, the five per-qubit rates of the theorem
         r_mu (Bell+flag rate), r_alpha (flag-only term), r_beta (fixed-point term), r_cross, and the
         any-measurement converse rate r_half, plus the per-block SLD value. Checks the inequalities
         r_alpha <= -1, r_beta <= -1, mu <= mu_SLD <= mu_half, and finds the thresholds r = -1.
Part B  (exact identities, small n): brute-force Bell+flag distributions from density matrices and explicit Bell
         projectors; checks chi^2(p_Q || p_0) = a^2 [A + B + 2 a C + a^2 M] to 1e-10. Random two-copy POVMs:
         checks the converse lemma chi^2_M(X3) <= mu_SLD <= mu_half and sum_P [chi^2_M(X1) + chi^2_M(X2)] <= 2 * 2^n.
Part C  (finite n): semi-analytic copies-needed model (exact law of the Bell statistic per Pauli weight class) and
         the CLT correction r*(n) = -1 - z sigma / sqrt(n), compared with the measured thresholds of studies 1 and 2.

Run: PYTHONPATH=src python experiments/check_threshold_theorem.py   (about 2 minutes, writes results/theorem/)
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

from qmem import encoding as E

OUT = "results/theorem"
PM = E.PM


# ---------------------------------------------------------------------------------------------------------------
# block channels: physical output of encoder + amplitude damping (before any decoder / flag readout)
# ---------------------------------------------------------------------------------------------------------------

def physical_map(U, k, m, kraus):
    """Return a function X (2^k x 2^k) -> N(X) on k + m physical qubits: encoder U with ancillas in |0>, then noise."""
    da = 2 ** m
    anc0 = np.zeros((da, da), complex)
    anc0[0, 0] = 1

    def N(X):
        x = U @ np.kron(X, anc0) @ U.conj().T
        return sum(K @ x @ K.conj().T for K in kraus)
    return N


def ptm_map(T):
    """Single-qubit channel from its PTM T[out, in]."""
    def N(X):
        c = np.array([np.trace(PM[j] @ X).real / 2 for j in range(4)])
        out = T @ c
        return sum(out[i] * PM[i] for i in range(4))
    return N


def thermal_ptm(g, t2_over_t1):
    lam = (1 - g) ** (1 / t2_over_t1)
    T = np.zeros((4, 4))
    T[0, 0] = 1
    T[1, 1] = T[2, 2] = lam
    T[3, 3] = 1 - g
    T[3, 0] = g
    return T


def quantum_factors(N, k):
    """mu_SLD(P) and mu_half(P) for every block Pauli P (4^k values; P = I gives 1)."""
    paulis = E.pauli_strings(k)
    tau = N(np.eye(2 ** k)) / 2 ** k
    t, W = np.linalg.eigh(tau)
    keep = t > 1e-13
    t, W = t[keep], W[:, keep]
    sld, half = [], []
    for P in paulis:
        D = W.conj().T @ (N(P) / 2 ** k) @ W
        a2 = np.abs(D) ** 2
        sld.append(float(np.sum(2 * a2 / (t[:, None] + t[None, :]))))
        half.append(float(np.sum(a2 / np.sqrt(t[:, None] * t[None, :]))))
    return np.array(sld), np.array(half)


def table_factors(T):
    """alpha, beta, cross, mu per block Pauli from flagged transfer tables T[f, Q, Q']."""
    p0 = T[:, 0, 0]
    use = p0 > 1e-14
    T, p0 = T[use], p0[use][:, None]
    diag = np.einsum("fqq->fq", T)
    alpha = (T[:, 0, :] ** 2 / p0).sum(0)
    beta = (T[:, :, 0] ** 2 / p0).sum(0)
    cross = (T[:, :, 0] * diag / p0).sum(0)
    mu = (diag ** 2 / p0).sum(0)
    return alpha, beta, cross, mu


def rate(x, k):
    with np.errstate(divide="ignore"):
        return float(np.mean(np.log2(np.clip(np.abs(x), 0, None))) / k)


def scheme(name, g, trained=None):
    """(instrument tables T, block size k, physical map N) for a scheme at decay probability g."""
    kr = lambda q: E.ad_all_qubits(q, g)
    if name == "none":
        ins = E.bare(g)
        return ins.T, 1, physical_map(np.eye(2), 1, 0, kr(1))
    if name == "relax_t2_eq_t1":
        T = thermal_ptm(g, 1.0)
        return T[None], 1, ptm_map(T)
    if name == "dual_rail":
        Xa = np.kron(np.eye(2), PM[1])
        U = E._cnot(2, 0, 1) @ Xa
        return E.dual_rail(g).T, 1, physical_map(U, 1, 1, kr(2))
    if name == "repetition":
        U = E._cnot(2, 0, 1)
        return E.repetition(g).T, 1, physical_map(U, 1, 1, kr(2))
    if name == "code_422":
        U = E.code_422_unitary()
        return E.code_422(g).T, 2, physical_map(U, 2, 2, kr(4))
    if name == "one_hot":
        U, m = E.one_hot_unitary(2)
        return E.one_hot(g, 2).T, 2, physical_map(U, 2, m, kr(4))
    if name.startswith("trained_"):
        tag = name.split("_")[1]                      # e.g. k2m1
        k, m = int(tag[1]), int(tag[3])
        th = trained[f"{tag}_g{g:.4f}"]
        d = 2 ** (k + m)
        U = E.unitary_from_params(th[:d * d], d)
        ins = E.trained_instrument(th, g, m, k)
        return ins.T, k, physical_map(U, k, m, kr(k + m))
    raise ValueError(name)


def part_a():
    trained = np.load("results/encoder/trained_main.npz")
    fine = np.round(np.arange(0.0, 0.951, 0.025), 4)
    train_grid = sorted({float(key.split("_g")[1]) for key in trained.files})
    rows, bad = [], []
    plan = [(s, fine) for s in ("none", "relax_t2_eq_t1", "dual_rail", "repetition", "code_422", "one_hot")]
    plan += [(s, [g for g in train_grid if g <= 0.85]) for s in ("trained_k1m0", "trained_k2m0", "trained_k1m1",
                                                                  "trained_k2m1", "trained_k2m2")]
    for name, grid in plan:
        for g in grid:
            if name.startswith("trained") and f"{name.split('_')[1]}_g{g:.4f}" not in trained.files:
                continue
            T, k, N = scheme(name, g, trained)
            al, be, cr, mu = table_factors(T)
            sld, half = quantum_factors(N, k)
            # converse inequalities of the theorem
            if np.any(mu > sld + 1e-9) or np.any(sld > half + 1e-9):
                bad.append((name, g, "mu<=sld<=half"))
            if np.any(np.abs(cr) > np.sqrt(be * mu) + 1e-12):
                bad.append((name, g, "|cross|<=sqrt(beta mu)"))
            if (1 + al[1:].sum()) > 2 ** k + 1e-9 or (1 + be[1:].sum()) > 2 ** k + 1e-9:
                bad.append((name, g, "sum alpha, sum beta <= 2^k"))
            rows.append(dict(scheme=name, gamma=g, k=k, r_mu=rate(mu, k), r_alpha=rate(al, k), r_beta=rate(be, k),
                             r_cross=rate(cr, k), r_sld_block=rate(sld, k), r_half=rate(half, k),
                             sum_alpha=al[1:].sum(), sum_beta=be[1:].sum(), mean_mu=mu.mean(), mean_half=half.mean()))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/rates_theorem.csv", index=False)
    assert not bad, bad
    assert (df.r_alpha <= -1 + 1e-9).all() and (df.r_beta <= -1 + 1e-9).all()

    def crossing(sub, col, level=-1.0):
        sub = sub.sort_values("gamma")
        x, y = sub.gamma.values, sub[col].values
        for i in range(len(x) - 1):
            if y[i] >= level > y[i + 1]:
                return x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
        return np.nan
    thr = []
    for name, sub in df.groupby("scheme", sort=False):
        thr.append(dict(scheme=name, gamma_bell=crossing(sub, "r_mu"), gamma_any_pair_protocol=crossing(sub, "r_half"),
                        gamma_arith_mean=crossing(sub.assign(am=np.log2(sub.mean_mu) / sub.k), "am")))
    thr = pd.DataFrame(thr)
    thr.to_csv(f"{OUT}/thresholds_theorem.csv", index=False)
    print(thr.round(3).to_string(index=False))
    return df, thr


# ---------------------------------------------------------------------------------------------------------------
# Part B: exact identities at small n
# ---------------------------------------------------------------------------------------------------------------

def bell_projectors(n):
    """Rank-one Bell projectors on 2n qubits ordered (A_1..A_n, B_1..B_n), pairs (A_i, B_i)."""
    phi = [np.array([1, 0, 0, 1]) / np.sqrt(2), np.array([0, 1, 1, 0]) / np.sqrt(2),
           np.array([0, 1, -1, 0]) / np.sqrt(2), np.array([1, 0, 0, -1]) / np.sqrt(2)]
    perm = [i for p in range(n) for i in (p, n + p)]          # (A1,B1,A2,B2,...) -> positions
    out = []
    for idx in itertools.product(range(4), repeat=n):
        v = np.ones(1)
        for i in idx:
            v = np.kron(v, phi[i])
        v = v.reshape([2] * (2 * n))
        v = np.transpose(v, np.argsort(perm)).reshape(-1)  # reorder to A..., B...
        out.append(np.outer(v, v.conj()))
    return out


def block_apply(Tf, k, nb, X):
    """N_f(X) for a product of nb block tables Tf (list, one per block) acting on 2^(k nb) operator X."""
    paulis = E.pauli_strings(k)
    full = [E.kron_all(c) for c in itertools.product(paulis, repeat=nb)]
    d = 2 ** (k * nb)
    coeff = np.array([np.trace(P @ X).real / d for P in full])
    T = Tf[0]
    for t in Tf[1:]:
        T = np.kron(T, t)
    out = T @ coeff
    return sum(c * P for c, P in zip(out, full))


def part_b(rng):
    a = 0.95
    log = []
    for name, g, nb in (("none", 0.3, 2), ("none", 0.7, 2), ("dual_rail", 0.5, 2), ("trained_k2m1", 0.5, 1),
                        ("repetition", 0.4, 2), ("relax_t2_eq_t1", 0.4, 2)):
        trained = np.load("results/encoder/trained_main.npz")
        T, k, _ = scheme(name, g, trained)
        n = k * nb
        d = 2 ** n
        projs = bell_projectors(n)
        paulis = E.pauli_strings(k)
        full = list(itertools.product(range(4 ** k), repeat=nb))
        al, be, cr, mu = table_factors(T)
        F = T.shape[0]
        flags = list(itertools.product(range(F), repeat=nb))

        def dist(Qidx, amp):
            Q = E.kron_all([paulis[i] for i in Qidx])
            rho = (np.eye(d) + amp * Q) / d
            p = []
            for f in flags:
                Nr = block_apply([T[fi] for fi in f], k, nb, rho)
                st = np.kron(Nr, rho)
                p.append([np.trace(st @ B).real for B in projs])
            return np.array(p)
        p0 = dist(full[0], 0.0)
        for Qidx in [full[i] for i in rng.choice(np.arange(1, len(full)), size=min(6, len(full) - 1), replace=False)]:
            for amp in (a, -a):
                p = dist(Qidx, amp)
                m = p0 > 1e-15
                chi = float(np.sum((p[m] - p0[m]) ** 2 / p0[m]))
                A = np.prod([al[i] for i in Qidx]); B = np.prod([be[i] for i in Qidx])
                C = np.prod([cr[i] for i in Qidx]); M = np.prod([mu[i] for i in Qidx])
                pred = amp ** 2 * (A + B + 2 * amp * C + amp ** 2 * M)
                log.append(dict(scheme=name, gamma=g, n=n, Q=str(Qidx), a=amp, chi2_bruteforce=chi, chi2_formula=pred,
                                err=abs(chi - pred)))
    df = pd.DataFrame(log)
    df.to_csv(f"{OUT}/chi2_identity_check.csv", index=False)
    print("chi^2 identity: max abs error", df.err.max(), "over", len(df), "cases")
    assert df.err.max() < 1e-10

    # converse lemma with random two-copy POVMs (rank-one, random orthonormal bases + random Naimark-free POVMs)
    rows = []
    for name, g, nb in (("none", 0.5, 1), ("none", 0.5, 2), ("dual_rail", 0.6, 1), ("relax_t2_eq_t1", 0.4, 2)):
        T, k, Nb = scheme(name, g, None)
        n = k * nb
        dn = 2 ** n

        def N(X):  # product over blocks of the physical map, built through Pauli expansion of X
            paulis = E.pauli_strings(k)
            full = list(itertools.product(range(4 ** k), repeat=nb))
            out = 0
            for idx in full:
                P = E.kron_all([paulis[i] for i in idx])
                c = np.trace(P @ X) / dn
                if abs(c) > 1e-14:
                    out = out + c * E.kron_all([Nb(paulis[i]) for i in idx])
            return out
        tau = N(np.eye(dn)) / dn
        dout = tau.shape[0]
        pauli_all = E.pauli_strings(n)
        sld_b, half_b = quantum_factors(Nb, k)
        codes = list(itertools.product(range(4 ** k), repeat=nb))
        for trial in range(20):
            D = dout * dn
            Z = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
            Uq, _ = np.linalg.qr(Z)
            Ms = [np.outer(Uq[:, i], Uq[:, i].conj()) for i in range(D)]
            sig = np.kron(tau, np.eye(dn) / dn)
            p0 = np.array([np.trace(M @ sig).real for M in Ms])
            s12 = 0.0
            worst = 0.0
            for code, P in zip(codes, pauli_all):
                DP = N(P) / dn
                X1 = np.kron(DP, np.eye(dn) / dn)
                X2 = np.kron(tau, P / dn)
                X3 = np.kron(DP, P / dn)
                c = lambda X: float(np.sum(np.array([np.trace(M @ X).real for M in Ms]) ** 2 / p0))
                s12 += c(X1) + c(X2)
                if code != codes[0]:
                    sld_P = np.prod([sld_b[i] for i in code]) if nb == 1 else None
                    half_P = np.prod([half_b[i] for i in code])
                    v3 = c(X3)
                    worst = max(worst, v3 / half_P)
                    if sld_P is not None:
                        assert v3 <= sld_P + 1e-9
            rows.append(dict(scheme=name, gamma=g, n=n, trial=trial, sum_P_single_copy_terms=s12, bound=2 * dn,
                             max_ratio_X3_to_mu_half=worst))
    df2 = pd.DataFrame(rows)
    df2.to_csv(f"{OUT}/converse_lemma_check.csv", index=False)
    assert (df2.sum_P_single_copy_terms <= df2.bound + 1e-9).all()
    assert (df2.max_ratio_X3_to_mu_half <= 1 + 1e-9).all()
    print("converse lemma: max single-copy sum / bound",
          float((df2.sum_P_single_copy_terms / df2.bound).max()), "; max X3 / mu_half", float(df2.max_ratio_X3_to_mu_half.max()))


# ---------------------------------------------------------------------------------------------------------------
# Part C: finite-n prediction
# ---------------------------------------------------------------------------------------------------------------

def acc_pair(m1, m2, S):
    """P(mean v_1 > mean v_2) + half the ties, for S snapshots, v_i = +-1 independent with means m1, m2.

    The Bell signal of the true Pauli is a (a lambda_P + Z-type term), which is positive for either sign of a
    except on Z-type Paulis, so the decision is the signed comparison of the two sample means."""
    S = int(max(1, round(S)))
    if S <= 2000:
        x = np.arange(S + 1)
        p1 = binom.pmf(x, S, (1 + m1) / 2)
        p2 = binom.pmf(x, S, (1 + m2) / 2)
        c2 = np.cumsum(p2)
        less = np.concatenate([[0], c2[:-1]])
        return float(np.sum(p1 * (less + 0.5 * p2)))
    d = (m1 - m2) / np.sqrt((2 - m1 ** 2 - m2 ** 2) / S)
    return float(norm.cdf(d))


def classes(n):
    """Weight classes of non-identity Paulis: (number with u X/Y factors and w Z factors, u, w)."""
    out = []
    from math import comb
    for u in range(n + 1):
        for w in range(n + 1 - u):
            if u + w == 0:
                continue
            cnt = comb(n, u) * comb(n - u, w) * 2 ** u
            out.append((cnt, u, w))
    return out


def mean_accuracy(n, g, N, model, a=0.95):
    """Average accuracy over P (weight classes) and the sign of a, with N copies (N/2 Bell snapshots).

    The decoy R is a fair coin (exact for stored-copy noise). For noise on both copies a Z-type decoy has a small
    nonzero mean; decoys are Z-type with probability about 2^-n, which we neglect here."""
    S = N / 2
    lam_xy = (1 - g) ** (0.5 if model != "relax_t2_eq_t1" else 1.0)
    lam_z = 1 - g
    cnt, m1 = [], []
    for c, u, w in classes(n):
        lamP = lam_xy ** u * lam_z ** w
        fp = g ** w if u == 0 else 0.0
        for s in (a, -a):
            cnt.append(c / 2)
            m1.append((fp + s * lamP) ** 2 if model == "both" else s * (fp + s * lamP))
    cnt, m1 = np.array(cnt), np.array(m1)
    vals = np.array([acc_pair(m, 0.0, S) for m in m1])
    return float(np.sum(cnt * vals) / np.sum(cnt))


def copies_needed(n, g, model, target):
    lo, hi = 2.0, 2.0 ** 40
    if mean_accuracy(n, g, hi, model) < target:
        return np.inf
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        if mean_accuracy(n, g, mid, model) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def part_c():
    summ = pd.read_csv("results/copies_needed_summary.csv")
    cl = summ[summ.protocol == "clifford_shadow"].groupby(["n", "threshold"])["mean"].min()
    meas = pd.read_csv("results/noise/threshold_summary.csv")
    mode_map = {"ad_stored": "none", "relax_t2_eq_t1_stored": "relax_t2_eq_t1", "ad_both": "both"}
    rows = []
    for mode, model in mode_map.items():
        for n in (2, 4, 6, 8, 10):
            for target in (0.7, 0.9):
                Ncl = cl.loc[(n, target)]
                lo, hi = 0.05, 0.95
                for _ in range(16):
                    mid = (lo + hi) / 2
                    if copies_needed(n, mid, model, target) <= Ncl:
                        lo = mid
                    else:
                        hi = mid
                # CLT formula: per-qubit log2 signal^2 X has mean r and std sigma (stored: m ~ lambda_P; both: lambda_P^2)
                z = norm.ppf(1 - (2 * target - 1))          # fraction 2*acc-1 of Paulis must be visible
                pw = 2 if model == "both" else 1
                e = {"none": np.array([0, 1, 1, 2]), "relax_t2_eq_t1": np.array([0, 2, 2, 2]),
                     "both": np.array([0, 2, 2, 4])}[model]     # log2 mu_q in units of log2(1-gamma)
                # threshold: mean(e) L + z std(e) |L| / sqrt(n) = -1 with L = log2(1-gamma) < 0
                L = -1 / (e.mean() - z * e.std() / np.sqrt(n))
                g_clt = 1 - 2 ** L
                L_inf = -1 / e.mean()
                mrow = meas[(meas["mode"] == mode) & (meas.n == n) & (np.isclose(meas.threshold, target))]
                rows.append(dict(mode=mode, n=n, accuracy=target, measured=float(mrow["mean"].iloc[0]) if len(mrow) else np.nan,
                                 semi_analytic=(lo + hi) / 2, clt_formula=g_clt, asymptotic=1 - 2 ** L_inf))
                print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/finite_n_check.csv", index=False)
    return df


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(7)
    parts = sys.argv[1:] or ["a", "b", "c"]
    if "a" in parts:
        part_a()
    if "b" in parts:
        part_b(rng)
    if "c" in parts:
        part_c()
