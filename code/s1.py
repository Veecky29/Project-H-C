"""Harmful channels, stage 1: does injecting a channel that is not part of the data
generating process hurt a channel-mixing model while leaving a channel-independent
one untouched?

Design (pre-registered in docs/HARMFUL_CHANNELS_PREREG.md):
  * synthetic base with a KNOWN factor structure, so "clean" is a fact and not a guess;
  * four injection types (noise / dup / shift / surrogate);
  * two closed-form ridge models that differ ONLY in whether they look at other
    channels: `ci` (per-channel) and `mix` (all channels -> target);
  * the score is computed on the clean target channels only -- the injected columns
    are inputs, never targets, otherwise the injected noise would trivially inflate
    the error of every model.

Everything is numpy: no torch, no GPU, runs in seconds per cell.
"""
from __future__ import annotations

import numpy as np

L = 96          # look-back
H = 96          # horizon
LAM = 1.0       # ridge; features are standardised first


# --------------------------------------------------------------- synthetic base
def synthetic(T=24000, C=10, K=3, noise=0.3, seed=0):
    """x = A f + eps, f is a K-dim AR(1); a few channels are near-duplicates."""
    rng = np.random.default_rng(seed)
    f = np.zeros((T, K))
    for t in range(1, T):
        f[t] = 0.95 * f[t - 1] + rng.normal(0, 1, K)
    A = rng.normal(0, 1, (C, K))
    # make channels 8 and 9 near-copies of channels 0 and 1 (collinearity on purpose)
    A[8] = A[0] * 1.02 + rng.normal(0, 0.01, K)
    A[9] = A[1] * 0.98 + rng.normal(0, 0.01, K)
    eps = rng.normal(0, noise, (T, C))
    return f @ A.T + eps                       # (T, C)


# --------------------------------------------------------------------- injectors
def inject(x, kind, k, rng):
    """Append k columns of the given corruption type. Returns (x_new, injected_idx)."""
    T, C = x.shape
    idx = list(range(C, C + k))
    if kind == 'noise':
        add = rng.normal(0, x.std(), (T, k))
    elif kind == 'dup':                      # PARTIAL copy: correlated with a real channel,
        src = rng.choice(C, k, replace=True)  # not a near-exact duplicate
        add = (0.6 * x[:, src] / (x[:, src].std(0) + 1e-9) * x.std()
               + 0.8 * x.std() * rng.normal(0, 1, (T, k)))
    elif kind == 'shift':                    # real channel, mildly misaligned
        src = rng.choice(C, k, replace=True)
        add = (0.7 * np.roll(x[:, src], shift=8, axis=0)
               + 0.7 * x.std() * rng.normal(0, 1, (T, k)))
    elif kind == 'surrogate':                # same marginal distribution, no time structure
        src = rng.choice(C, k, replace=True)
        add = np.empty((T, k))
        for j in range(k):
            add[:, j] = rng.permutation(x[:, src[j]])
    else:
        raise ValueError(kind)
    return np.concatenate([x, add], axis=1), idx


# ----------------------------------------------------------------------- windows
def make_windows(x, n_train, stride_train=4):
    def win(lo, hi, stride):
        st = np.arange(lo, hi - L - H + 1, stride)
        xi = st[:, None] + np.arange(L)[None, :]
        yi = st[:, None] + L + np.arange(H)[None, :]
        return x[xi], x[yi]
    n = len(x)
    tr = win(0, n_train, stride_train)
    te = win(n_train, n, 1)
    return tr, te


# ------------------------------------------------------------------------ models
def fit_ridge(X, Y, lam=LAM):
    """X (N,F), Y (N,H) -> W (F,H). Features are standardised on the training rows."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    return (mu, sd, np.linalg.solve(A, Z.T @ Y))


def predict(model, X):
    mu, sd, W = model
    return ((X - mu) / sd) @ W


def run_cell(xtr, ytr, xte, yte, clean_idx):
    """Fit `ci` (per channel) and `mix` (all channels -> each target); score clean targets only."""
    n_tr, _, C = xtr.shape
    out = {}
    # channel-independent: one model per channel, input is that channel only
    se_ci = 0.0
    for c in clean_idx:
        W = fit_ridge(xtr[:, :, c], ytr[:, :, c])
        p = predict(W, xte[:, :, c])
        se_ci += float(((p - yte[:, :, c]) ** 2).sum())
    out['ci'] = se_ci / (len(clean_idx) * len(xte) * H)
    # channel-mixing: input is the flattened window of ALL channels
    F = np.concatenate([xtr[:, :, c] for c in range(C)], axis=1)
    Fe = np.concatenate([xte[:, :, c] for c in range(C)], axis=1)
    se_mix = 0.0
    for c in clean_idx:
        W = fit_ridge(F, ytr[:, :, c])
        p = predict(W, Fe)
        se_mix += float(((p - yte[:, :, c]) ** 2).sum())
    out['mix'] = se_mix / (len(clean_idx) * len(xte) * H)
    return out


# --------------------------------------------------------------------- detectors
def auroc(scores, labels):
    """Rank-based AUROC; labels True for injected. Ties get the average rank."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    order = np.argsort(scores, kind='mergesort')
    s = scores[order]
    ranks = np.empty(len(scores))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def detector_scores(x, y_target):
    """Per-channel scores. Higher = more suspicious for every detector."""
    C = x.shape[1]
    var = x.var(0)
    zero = (x == 0).mean(0)
    corr = np.array([abs(np.corrcoef(x[:, c], y_target)[0, 1]) for c in range(C)])
    # max |corr| with any other channel (collinearity)
    R = np.corrcoef(x.T)
    np.fill_diagonal(R, 0.0)
    coll = np.nanmax(np.abs(R), axis=1)
    # lag-1 autocorrelation: low = time structure destroyed
    ac = np.array([np.corrcoef(x[:-1, c], x[1:, c])[0, 1] for c in range(C)])
    return {'low_var': -var, 'zero_frac': zero, 'corr_target': corr,
            'collinear': coll, 'low_autocorr': -ac}


# ------------------------------------------------------------------------- sweep
def main():
    base = synthetic()
    n_tr = int(len(base) * 0.7)
    clean = list(range(base.shape[1]))
    print(f"synthetic base: T={len(base)} C={base.shape[1]}  "
          f"train windows (stride 4) / test windows = ", end='')
    (xtr, ytr), (xte, yte) = make_windows(base, n_tr, stride_train=4)
    print(f"{len(xtr)} / {len(xte)}")
    rng = np.random.default_rng(7)

    print("\n=== H1: degradation vs injected fraction (score on clean targets only) ===")
    print(f"{'kind':10s} {'k':>3s} {'frac':>5s} {'ci':>9s} {'mix':>9s} "
          f"{'ci rel':>8s} {'mix rel':>8s}")
    base_scores = run_cell(xtr, ytr, xte, yte, clean)
    print(f"{'none':10s} {0:3d} {0.0:5.1%} {base_scores['ci']:9.4f} {base_scores['mix']:9.4f}"
          f" {0.0:7.1%} {0.0:7.1%}")
    for kind in ('noise', 'dup', 'shift', 'surrogate'):
        for k in (2, 5, 10):
            x2, inj = inject(base, kind, k, rng)
            (xtr2, ytr2), (xte2, yte2) = make_windows(x2, n_tr, stride_train=4)
            s = run_cell(xtr2, ytr2, xte2, yte2, clean)
            frac = k / (base.shape[1] + k)
            print(f"{kind:10s} {k:3d} {frac:5.1%} {s['ci']:9.4f} {s['mix']:9.4f} "
                  f"{s['ci']/base_scores['ci']-1:7.1%} {s['mix']/base_scores['mix']-1:7.1%}")

    print("\n=== H3: can detectors separate injected from clean? (AUROC, dup/shift are the verdict) ===")
    print(f"{'kind':10s} " + " ".join(f"{d:>12s}" for d in
          ('low_var', 'zero_frac', 'corr_target', 'collinear', 'low_autocorr')))
    for kind in ('noise', 'surrogate', 'dup', 'shift'):
        x2, inj = inject(base, kind, 5, rng)
        y_t = x2[:, 0]                      # target channel for the correlation detector
        ds = detector_scores(x2, y_t)
        labels = np.zeros(x2.shape[1], bool)
        labels[inj] = True
        row = " ".join(f"{auroc(ds[d], labels):12.3f}" for d in
                       ('low_var', 'zero_frac', 'corr_target', 'collinear', 'low_autocorr'))
        print(f"{kind:10s} {row}")


if __name__ == '__main__':
    main()

