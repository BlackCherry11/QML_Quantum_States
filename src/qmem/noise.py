"""Single-qubit memory-noise channels in Pauli-transfer-matrix (PTM) form.

A channel E acts on Pauli operators as E(P_in) = sum_out T[out, in] P_out, with indices 0=I, 1=X, 2=Y, 3=Z.
Applied to every qubit of rho = (I + a P) / 2^n it gives

    E(rho) = (1/2^n) sum_Q s_Q Q,   s_Q = prod_k T[Q_k, I] + a prod_k T[Q_k, P_k],

which is all the Bell-measurement learner needs (see protocols.NoisyBellTwoCopy).

Amplitude damping with decay probability gamma (T1 relaxation towards |0>):
    I -> I + gamma Z     (the non-unital part)
    X -> sqrt(1-gamma) X,  Y -> sqrt(1-gamma) Y,  Z -> (1-gamma) Z.
Its Pauli twirl keeps only the diagonal of the PTM, so it drops the I -> Z term.

Thermal relaxation over an idle time t: gamma = 1 - exp(-t/T1), and X, Y decay as exp(-t/T2) (T2 <= 2 T1).
With T2 = 2 T1 this is pure amplitude damping.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PauliChannel:
    """A single-qubit channel given by its 4x4 PTM, applied identically to every qubit."""
    ptm: np.ndarray
    label: str = "channel"

    def twirled(self):
        return PauliChannel(np.diag(np.diag(self.ptm)), self.label + "_twirled")

    @property
    def unital(self):
        return bool(np.allclose(self.ptm[1:, 0], 0))


def identity():
    return PauliChannel(np.eye(4), "identity")


def thermal_relaxation(gamma, t2_over_t1=2.0):
    """Relaxation with decay probability gamma = 1 - exp(-t/T1) and T2 = t2_over_t1 * T1."""
    if not 0 < t2_over_t1 <= 2:
        raise ValueError("need 0 < T2/T1 <= 2")
    g = float(gamma)
    lam = (1 - g) ** (1 / t2_over_t1) if g < 1 else 0.0
    T = np.zeros((4, 4))
    T[0, 0] = 1.0
    T[1, 1] = T[2, 2] = lam
    T[3, 3] = 1 - g
    T[3, 0] = g
    return PauliChannel(T, f"relax(g={g:.3f},T2/T1={t2_over_t1:g})")


def amplitude_damping(gamma):
    return thermal_relaxation(gamma, 2.0)


def kraus_amplitude_damping(gamma):
    """Kraus operators, used only by the exact density-matrix tests."""
    return [np.array([[1, 0], [0, np.sqrt(1 - gamma)]]), np.array([[0, np.sqrt(gamma)], [0, 0]])]


def gamma_from_time(t, t1):
    return 1 - np.exp(-np.asarray(t, float) / t1)


def time_from_gamma(gamma, t1):
    return -t1 * np.log(1 - np.asarray(gamma, float))
