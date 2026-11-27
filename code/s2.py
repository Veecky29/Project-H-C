"""H-C stage 1, revision 2 鈥?fix the two defects in the first sweep.

Defect 1 (fatal): the mixing model was already 21% WORSE than the channel-independent
one on the CLEAN base (50.04 vs 41.17). Injecting features then degraded it further,
but that measures parameter-estimation variance, not harmful channels. A mixing model
that does not exploit cross-channel structure cannot be used to study what happens
when that structure is poisoned.

Fix: shorter windows (L=H=24) and stride 1, so the mixing model has 24*C=240 features
against ~16.8k training windows instead of 960 features against 4.2k. Ridge lambda is
chosen on a held-out slice. Gate: mix must beat ci on the clean base, otherwise stop.

Defect 2: detector direction. A relevance-based selector removes LOW-relevance channels
first, so its decision score is -|corr|, not +|corr|. AUROC is computed on the removal
order so that a useful selector scores > 0.5.

Also: dup/shift are now exactly aligned (no white noise), so the only cue is structural.
"""
from __future__ import annotations

import numpy as np

L = H = 24
NOISY = 3      # channels 0..NOISY-1 are the noisy targets
LAMS = (0.1, 1.0, 10.0, 100.0)


def synthetic(T=20000, C=10, K=3, seed=0):
    """Heteroscedastic channels: the first NOISY channels observe the same factors but
    with high measurement noise, the rest are clean. Cross-channel mixing can only help
    if the target's own window is worse than its neighbours -- that is the premise this
    whole study needs, and the first sweep did not have it."""
    rng = np.random.default_rng(seed)
    f = np.zeros((T, K))
    for t in range(1, T):
        f[t] = 0.95 * f[t - 1] + rng.normal(0, 1, K)
    A = rng.normal(0, 1, (C, K))
    A[8] = A[0] * 1.02 + rng.normal(0, 0.01, K)
    A[9] = A[1] * 0.98 + rng.normal(0, 0.01, K)
    sig = np.full(C, 0.05)          # clean neighbours
    sig[:NOISY] = 5.0               # noisy targets: borrowing from neighbours pays
    return f @ A.T + rng.normal(0, 1, (T, C)) * sig


def inject(x, kind, k, rng):
    """Exact-alignment injections: no white noise, so autocorrelation stays plausible."""
    T, C = x.shape
    idx = list(range(C, C + k))
    if kind == 'noise':
        s = x.std()
        add = rng.normal(0, s, (T, k))
    elif kind == 'dup_exact':                 # perfect copy, rescaled: relevance = 1, info = 0
        src = rng.choice(C, k, replace=False)
        add = x[:, src] * rng.uniform(0.8, 1.2, k)
    elif kind == 'shift_exact':               # exact copy, moved by one window
        src = rng.choice(C, k, replace=False)
        add = np.stack([np.roll(x[:, s], L) for s in src], axis=1)
    elif kind == 'surrogate':                 # real marginal, shuffled in time
        src = rng.choice(C, k, replace=False)
        add = np.stack([rng.permutation(x[:, s]) for s in src], axis=1)
    else:
        raise ValueError(kind)
    return np.concatenate([x, add], axis=1), idx


def windows(x, lo, hi, stride):
    st = np.arange(lo, hi - L - H + 1, stride)
    xi = st[:, None] + np.arange(L)[None, :]
    yi = st[:, None] + L + np.arange(H)[None, :]
    return x[xi], x[yi]


def ridge_fit(X, Y, lam):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    Z = (X - mu) / sd
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ Y)
    return mu, sd, W


def ridge_pred(m, X):
    mu, sd, W = m
    return ((X - mu) / sd) @ W


def pick_lambda(Xtr, Ytr, Xva, Yva, lams=LAMS):
    best, best_lam = np.inf, None
    for lam in lams:
        m = ridge_fit(Xtr, Ytr, lam)
        e = float(((ridge_pred(m, Xva) - Yva) ** 2).mean())
        if e < best:
            best, best_lam = e, lam
    return best_lam, best


def fit_eval(xtr, ytr, xva, yva, xte, yte, clean, mixing):
    """Return (test MSE on clean targets, chosen lambda)."""
    if mixing:
        def feats(x):
            return np.concatenate([x[:, :, c] for c in range(x.shape[2])], axis=1)
    else:
        def feats(x):
            return x
    se, lams_used = 0.0, []
    for c in clean:
        if mixing:
            Xtr, Xva, Xte = feats(xtr), feats(xva), feats(xte)
            Ytr, Yva, Yte = ytr[:, :, c], yva[:, :, c], yte[:, :, c]
        else:
            Xtr, Xva, Xte = xtr[:, :, c], xva[:, :, c], xte[:, :, c]
            Ytr, Yva, Yte = ytr[:, :, c], yva[:, :, c], yte[:, :, c]
        lam, _ = pick_lambda(Xtr, Ytr, Xva, Yva)
        lams_used.append(lam)
        m = ridge_fit(Xtr, Ytr, lam)
        se += float(((ridge_pred(m, Xte) - Yte) ** 2).sum())
    return se / (len(clean) * len(xte) * H), lams_used


def auroc(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    order = np.argsort(s, kind='mergesort')
    ss = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float('nan')


def detectors(x, y_t):
    """Every score is 'how removable this channel looks', higher = removed first.
    A relevance selector removes LOW-correlation channels, so its score is -|corr|;
    a collinearity selector removes HIGH-collinearity ones, so its score is +coll.
    With this orientation AUROC > 0.5 means the selector would in fact remove the
    injected channels."""
    C = x.shape[1]
    corr = np.array([abs(np.corrcoef(x[:, c], y_t)[0, 1]) for c in range(C)])
    R = np.corrcoef(x.T)
    np.fill_diagonal(R, 0.0)
    coll = np.nanmax(np.abs(R), axis=1)
    ac1 = np.array([np.corrcoef(x[:-1, c], x[1:, c])[0, 1] for c in range(C)])
    var = x.var(0)
    return {'-relevance': -corr, '+collinearity': coll,
            '-autocorr': -ac1, '-variance': -var}


def main():
    base = synthetic()
    n_tr, n_va = int(len(base) * 0.6), int(len(base) * 0.75)
    clean = list(range(NOISY))      # score the noisy targets only
    xtr, ytr = windows(base, 0, n_tr, 1)
    xva, yva = windows(base, n_tr, n_va, 2)
    xte, yte = windows(base, n_va, len(base), 2)
    print(f"base C={base.shape[1]}  windows tr/va/te = {len(xtr)}/{len(xva)}/{len(xte)}  L=H={L}")

    ci0, _ = fit_eval(xtr, ytr, xva, yva, xte, yte, clean, mixing=False)
    mix0, _ = fit_eval(xtr, ytr, xva, yva, xte, yte, clean, mixing=True)
    print(f"\n=== GATE: clean base ===\n  ci={ci0:.4f}  mix={mix0:.4f}  "
          f"mix vs ci = {mix0/ci0-1:+.1%}")
    if mix0 >= ci0:
        print("  -> mixing model does NOT beat CI on clean data; stop, do not interpret H1.")
        return
    print("  -> gate passed: the mixing model does exploit cross-channel structure.")

    rng = np.random.default_rng(11)
    print(f"\n=== H1: does injection eat the clean-base gain? ===")
    print(f"{'kind':13s} {'k':>2s} {'ci':>8s} {'mix':>8s} {'mix vs ci':>10s} {'mix rel':>8s}")
    for kind in ('noise', 'dup_exact', 'shift_exact', 'surrogate'):
        for k in (2, 5):
            x2, inj = inject(base, kind, k, rng)
            a, b = windows(x2, 0, n_tr, 1)
            c, d = windows(x2, n_tr, n_va, 2)
            e, f = windows(x2, n_va, len(base), 2)
            ci, _ = fit_eval(a, b, c, d, e, f, clean, mixing=False)
            mx, _ = fit_eval(a, b, c, d, e, f, clean, mixing=True)
            print(f"{kind:13s} {k:2d} {ci:8.4f} {mx:8.4f} {mx/ci:10.3f} {mx/mix0-1:7.1%}")

    print("\n=== H2/H3: relevance vs harm, and can a selector find the harmful channel? ===")
    print(f"{'kind':13s} " + " ".join(f"{d:>18s}" for d in
          ('-relevance', '+collinearity', '-autocorr', '-variance')))
    for kind in ('noise', 'dup_exact', 'shift_exact', 'surrogate'):
        x2, inj = inject(base, kind, 3, rng)
        ds = detectors(x2, x2[:, 0])
        labels = np.zeros(x2.shape[1], bool)
        labels[inj] = True
        row = " ".join(f"{auroc(ds[d], labels):18.3f}" for d in ds)
        print(f"{kind:13s} {row}")


if __name__ == '__main__':
    main()


