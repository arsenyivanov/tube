import math
import numpy as np
from scipy.special import gammaln, logsumexp


########## Shared utilities ##########

def _unrevealed(state, block_size):
    """Indices of masked positions in a bitmask state."""
    return [
        i for i in range(block_size)
        if not (state & (1 << i))
    ]


########## Exact AO-ARM likelihood ##########

def _log_reveal_probs(shape, log_conf, gamma):
    """Log-probabilities of revealing each masked position."""
    m = shape[-1]

    if gamma == 0:
        # Uniform policy
        return np.full(shape, -np.log(m))

    if np.isinf(gamma):
        # Deterministic greedy policy
        out = np.full(log_conf.shape, -np.inf)
        idx = np.argmax(log_conf, axis=-1)[..., None]
        np.put_along_axis(out, idx, 0.0, axis=-1)
        return out

    # Confidence-based policy
    z = gamma * log_conf
    return z - logsumexp(z, axis=-1, keepdims=True)


def exact_ao(cond, log_conf=None, gamma=0.0, init=0):
    """Exact block log-likelihood under the AO-ARM reveal policy."""
    cond = np.asarray(cond, dtype=float)
    K = cond.shape[-1]
    full = (1 << K) - 1

    if cond.shape[-2] != full + 1:
        raise ValueError(f"cond must have shape (..., {full + 1}, {K})")

    if gamma != 0 and log_conf is None:
        raise ValueError("log_conf is required for gamma != 0")

    if log_conf is not None:
        log_conf = np.asarray(log_conf, dtype=float)

    logV = np.full(cond.shape[:-1], -np.inf)
    logV[..., full] = 0.0

    for S in range(full - 1, -1, -1):
        if (S & init) != init:
            continue

        U = _unrevealed(S, K)
        c = cond[..., S, U]

        log_q = _log_reveal_probs(
            c.shape,
            None if log_conf is None else log_conf[..., S, U],
            gamma,
        )

        next_states = [S | (1 << i) for i in U]

        logV[..., S] = logsumexp(
            log_q + c + logV[..., next_states],
            axis=-1,
        )

    return logV[..., init]


########## Exact NFE (MDM) likelihood ##########

def _log_binom(n, k):
    """Log binomial coefficient: log C(n, k)."""
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def _subset_sums(v):
    """Sums over all subsets of the last axis."""
    m = v.shape[-1]
    out = np.zeros(v.shape[:-1] + (1 << m,))

    size = 1
    for i in range(m):
        out[..., size:2 * size] = out[..., :size] + v[..., i, None]
        size *= 2

    return out


def _log_weighted_subset_probs(log_w):
    """Log-probabilities of subsets under weighted sampling without replacement."""
    m = log_w.shape[-1]
    full = (1 << m) - 1
    shape = log_w.shape[:-1] + (1 << m,)

    # Total weight of each subset
    log_W = np.full(shape, -np.inf)
    size = 1

    for i in range(m):
        log_W[..., size:2 * size] = np.logaddexp(
            log_W[..., :size], log_w[..., i, None]
        )
        size *= 2

    # Probability of selecting each subset
    log_probs = np.full(shape, -np.inf)
    log_probs[..., 0] = 0.0

    for g in range(1, 1 << m):
        terms = []

        for i in range(m):
            if g & (1 << i):
                prev = g ^ (1 << i)
                remaining = full ^ prev

                terms.append(
                    log_probs[..., prev]
                    + log_w[..., i]
                    - log_W[..., remaining]
                )

        log_probs[..., g] = logsumexp(
            np.stack(terms, axis=-1), axis=-1
        )

    return log_probs


def _log_subset_probs(log_conf, m, gamma, batch_shape):
    """Log-probabilities of revealing each subset under the policy."""
    sizes = np.array([bin(g).count("1") for g in range(1 << m)])

    if gamma == 0:
        # Uniform policy
        return np.broadcast_to(
            -_log_binom(m, sizes),
            batch_shape + (1 << m,),
        )

    if np.isinf(gamma):
        # Deterministic greedy policy
        order = np.argsort(-log_conf, axis=-1, kind="stable")
        out = np.full(batch_shape + (1 << m,), -np.inf)
        selected = np.zeros(batch_shape, dtype=np.int64)
        out[..., 0] = 0.0

        for i in range(m):
            selected |= 1 << order[..., i]
            np.put_along_axis(
                out, selected[..., None], 0.0, axis=-1
            )

        return out

    # Confidence-based policy
    return _log_weighted_subset_probs(gamma * log_conf)


def exact_nfe(cond, nfe, log_conf=None, gamma=0.0, init=0):
    """Exact block log-likelihood under the NFE reveal policy."""
    cond = np.asarray(cond, dtype=float)
    K = cond.shape[-1]
    full = (1 << K) - 1

    if gamma != 0 and log_conf is None:
        raise ValueError("log_conf is required for gamma != 0")

    # Precompute transitions for each state
    states = {}

    for S in range(full):
        if (S & init) != init:
            continue

        U = _unrevealed(S, K)
        m = len(U)
        subsets = range(1 << m)

        counts = np.array([bin(g).count("1") for g in subsets])
        targets = np.array([
            S | sum(1 << U[i] for i in range(m) if g & (1 << i))
            for g in subsets
        ])

        conf = None if log_conf is None else log_conf[..., S, U]

        states[S] = (
            m, counts, targets,
            _subset_sums(cond[..., S, U]),
            _log_subset_probs(conf, m, gamma, cond.shape[:-2]),
        )

    # Dynamic programming over NFE steps
    V = np.full(cond.shape[:-1], -np.inf)
    V[..., full] = 0.0

    for step in range(1, nfe + 1):
        a = 1.0 / step
        next_V = np.full_like(V, -np.inf)
        next_V[..., full] = 0.0

        for S, (m, counts, targets, gain, log_q) in states.items():
            log_count = (
                np.where(counts == m, 0.0, -np.inf)
                if step == 1 else
                _log_binom(m, counts)
                + counts * np.log(a)
                + (m - counts) * np.log1p(-a)
            )

            next_V[..., S] = logsumexp(
                log_count + log_q + gain + V[..., targets],
                axis=-1,
            )

        V = next_V

    return V[..., init]



########## Monte Carlo trajectory sampling ##########

def sample_logp(cond, conf, init, sampler, nfe, gamma, n_traj, rng, chunk=8192):
    """Sample block log-likelihoods under AO-ARM or NFE reveal policies."""
    n_blocks, _, K = cond.shape
    n_steps = K if sampler == "ao" else nfe
    bits = 1 << np.arange(K)
    result = np.empty((n_blocks, n_traj))

    for start in range(0, n_blocks, chunk):
        end = min(start + chunk, n_blocks)

        block_ids = np.repeat(np.arange(start, end), n_traj)
        states = np.repeat(np.asarray(init[start:end], dtype=np.int64), n_traj)
        logp = np.zeros(len(block_ids))

        for step in range(n_steps):
            masked = (states[:, None] & bits) == 0
            if not masked.any():
                break

            # Reveal policy
            if np.isinf(gamma):
                scores = conf[block_ids, states].copy()
            else:
                noise = rng.gumbel(size=masked.shape)
                scores = noise if gamma == 0 else gamma * conf[block_ids, states] + noise

            scores[~masked] = -np.inf

            # Number of positions revealed at this step
            if sampler == "ao":
                count = masked.any(axis=1).astype(int)
            else:
                p = 1.0 / (nfe - step)
                count = (
                    masked.sum(axis=1) if p == 1
                    else ((rng.random(masked.shape) < p) & masked).sum(axis=1)
                )

            # Select positions and update states
            order = np.argsort(-scores, axis=1, kind="stable")
            ranks = np.argsort(order, axis=1)
            revealed = (ranks < count[:, None]) & masked

            logp += np.where(
                revealed, cond[block_ids, states], 0.0
            ).sum(axis=1)

            states |= (revealed * bits).sum(axis=1)

        result[start:end] = logp.reshape(end - start, n_traj)

    return result
