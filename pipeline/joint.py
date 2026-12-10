"""Joint all-history fits (1950 on), random walk across a driver's seasons with loose early-career links."""
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def rw_links(keys, lam_smooth, early=(0.2, 0.5), gapdiv=True):
    """Return (rows, cols, vals) of the random-walk penalty. keys: list of (driver, season)."""
    by = {}
    for i, (d, s) in enumerate(keys):
        by.setdefault(d, []).append((s, i))
    r2, c2, v2 = [], [], []
    for d, lst in by.items():
        lst.sort()
        for k, ((s0, i0), (s1, i1)) in enumerate(zip(lst, lst[1:])):
            lam = lam_smooth / ((s1 - s0) if gapdiv else 1)
            if k < len(early):
                lam *= early[k]
            r2 += [i0, i1, i0, i1]; c2 += [i0, i1, i1, i0]; v2 += [lam, lam, -lam, -lam]
    return r2, c2, v2


def ls_pairs(ia, ib, y, w, n, keys, lam_level, lam_smooth, early=(0.2, 0.5)):
    """Gaussian: y = th[a] - th[b]."""
    rows = np.concatenate([ia, ib, ia, ib]); cols = np.concatenate([ia, ib, ib, ia])
    vals = np.concatenate([w, w, -w, -w])
    H = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr() + diags(np.full(n, lam_level))
    r2, c2, v2 = rw_links(keys, lam_smooth, early)
    H = H + coo_matrix((v2, (r2, c2)), shape=(n, n)).tocsr()
    g = np.zeros(n); np.add.at(g, ia, w * y); np.add.at(g, ib, -w * y)
    return spsolve(H.tocsc(), g)


def logit_pairs(A, B, w, n, keys, lam_level, lam_smooth, early=(0.2, 0.5), x0=None, iters=30, extra=None):
    """Bradley-Terry with random-walk prior, by Newton (IRLS) on sparse system.
    A, B: index arrays of winner/loser (each may be sum of several params via extra design: list of (Aidx, Bidx) arrays)."""
    x = np.zeros(n) if x0 is None else x0.copy()
    r2, c2, v2 = rw_links(keys, lam_smooth, early)
    Pm = coo_matrix((v2, (r2, c2)), shape=(n, n)).tocsr() + diags(np.full(n, lam_level))
    # design: z = sum x[A_j] - sum x[B_j]
    As = A if isinstance(A, list) else [A]; Bs = B if isinstance(B, list) else [B]
    m = len(w)
    ri = np.concatenate([np.arange(m)] * (len(As) + len(Bs)))
    ci = np.concatenate(As + Bs)
    vv = np.concatenate([np.ones(m)] * len(As) + [-np.ones(m)] * len(Bs))
    X = coo_matrix((vv, (ri, ci)), shape=(m, n)).tocsr()
    for it in range(iters):
        z = X @ x
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (w * (1 - p)) - Pm @ x
        Wd = w * p * (1 - p)
        H = (X.T @ diags(Wd) @ X) + Pm
        dx = spsolve(H.tocsc(), g)
        x = x + dx
        if np.max(np.abs(dx)) < 1e-6:
            break
    return x


def within_corr(df, est, target):
    d = df[[est, target, 'season']].dropna()
    a = d[est] - d.groupby('season')[est].transform('mean')
    b = d[target] - d.groupby('season')[target].transform('mean')
    return float(np.corrcoef(a, b)[0, 1]), len(d)
