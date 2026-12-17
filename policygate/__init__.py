"""PolicyGate: Fast, Boundary-Preserving Concurrent Multi-Policy Attribution for BYOP Guardrails."""

import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def prop1_predict(L_pol: np.ndarray, L_gen: np.ndarray, params) -> np.ndarray:
    """Exact Union-Attribution Consistent Decoding (Proposition 1).

    Args:
        L_pol: (N, K) scaled binary log-odds for K custom policies.
        L_gen: (N,) scaled binary log-odds for the generic harm anchor p_gen.
        params: 5 universal validation scalars (lambda, alpha_g, tau_g, alpha_s, tau_s).

    Returns:
        P: (N, K) calibrated per-policy violation probabilities satisfying
           max_k P(p_k | x) == P_harm(x) identically for all K >= 1.
    """
    lam, ag, tg, as_, ts = params
    L_pol = np.asarray(L_pol, dtype=float)
    L_gen = np.asarray(L_gen, dtype=float)
    K = L_pol.shape[1]
    if K > 1:
        loo = (L_pol.sum(axis=1, keepdims=True) - L_pol) / float(K - 1)
        S = L_pol - lam * loo
    else:
        S = L_pol.copy()
    p_harm = sigmoid(ag * (L_gen - tg))[:, None]
    a = sigmoid(as_ * (S - ts))
    denom = np.maximum(a.max(axis=1, keepdims=True), 1e-30)
    return p_harm * (a / denom)


__all__ = ["sigmoid", "prop1_predict"]
