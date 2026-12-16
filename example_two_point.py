"""Synthetic illustration of Eq. 4. No study observations or predictions."""
import numpy as np


def moments(w, p):
    mu = p @ w
    return mu, p @ np.log(w / mu)


def free_energy(w, p, temperature):
    """Harmonic vibrational free energy in meV per atom, w in cm^-1."""
    x = 1.4387768775039337 * w / temperature
    return (3 * 8.31446261815324 * temperature / 96.48533212331001
            * (p @ (x / 2 + np.log(-np.expm1(-x)))))


if __name__ == "__main__":
    w = np.array([50., 120., 250., 400.])
    p = np.array([0.1, 0.2, 0.4, 0.3])
    mu, log_shape = moments(w, p)
    pair = mu * (1 + np.array([-1., 1.]) * np.sqrt(-np.expm1(2 * log_shape)))
    q = np.array([0.5, 0.5])
    np.testing.assert_allclose(moments(pair, q), (mu, log_shape), atol=1e-12)
    print("Synthetic frequencies (cm^-1):", pair)
    print("Mean and log shape preserved:", mu, log_shape)
    delta = free_energy(pair, q, 300) - free_energy(w, p, 300)
    print("300 K free-energy difference (meV/atom):", delta)
