import numpy as np
from scipy.special import logsumexp


def log_mean_exp(X, axis=1):
    """log((1/K) * sum_k exp(X_k))"""
    X = np.asarray(X, dtype=float)
    return logsumexp(X, axis=axis) - np.log(X.shape[axis])


def elbo(X):
    """(1/K) * sum_k log p(x | z_k)"""
    return np.asarray(X, dtype=float).mean(axis=1)


def elbo_k(X):
    """log((1/K) * sum_k p(x | z_k))"""
    return log_mean_exp(X)


def tube(X, clip=True):
    """0.5 * [log(psi_X_a) + p_X_b/psi_X_a - 1
            + log(psi_X_b) + p_X_a/psi_X_b - 1]"""
    X = np.asarray(X, dtype=float)
    h = X.shape[1] // 2
    if h == 0:
        raise ValueError("TUBE requires at least 2 trajectories")

    logp_Xa = log_mean_exp(X[:, :h])
    logp_Xb = log_mean_exp(X[:, h:2 * h])

    with np.errstate(over="ignore"):
        logp_upper_Xa = logp_Xa + np.expm1(logp_Xb - logp_Xa)
        logp_upper_Xb = logp_Xb + np.expm1(logp_Xa - logp_Xb)

    if clip:
        logp_upper_Xa = np.minimum(logp_upper_Xa, 0.0)
        logp_upper_Xb = np.minimum(logp_upper_Xb, 0.0)

    return 0.5 * (logp_upper_Xa + logp_upper_Xb)


def cubo(X, beta=2.0):
    """(1/beta) * log((1/K) * sum_k p(x | z_k)^beta)"""
    return log_mean_exp(beta * np.asarray(X, dtype=float)) / beta


def tvo(X, n_lambda=200):
    """(1/N) * sum_{j=1}^N sum_k w_jk * log p(x | z_k),
       w_jk = p(x | z_k)^(j/N) / sum_i p(x | z_i)^(j/N)"""
    X = np.asarray(X, dtype=float)
    acc = np.zeros(X.shape[0])

    for lam in np.arange(1, n_lambda + 1) / n_lambda:
        W = lam * X
        W = np.exp(W - W.max(axis=1, keepdims=True))
        acc += (W * X).sum(axis=1) / W.sum(axis=1)

    return acc / n_lambda


def isvgb(X, n_pairs=1):
    """(1/N) * sum_i log(p_xi) + log((1/N) * sum_i p_yi/p_xi)"""
    X = np.asarray(X, dtype=float)
    n, B = X.shape
    s = B // (2 * n_pairs)

    if n_pairs < 1 or s == 0:
        raise ValueError("Invalid n_pairs")

    G = X[:, :2 * n_pairs * s].reshape(n, 2 * n_pairs, s)

    lx = logsumexp(G[:, :n_pairs], axis=2)
    ly = logsumexp(G[:, n_pairs:], axis=2)

    return (
        (lx - np.log(s)).mean(axis=1)
        + logsumexp(ly - lx, axis=1)
        - np.log(n_pairs)
    )