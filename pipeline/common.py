import os, math
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def results():
    R = pd.read_csv(f'{HERE}/results.csv', low_memory=False)
    R['car'] = np.where(R.engine.notna() & (R.engine != R.team), R.team + '|' + R.engine.astype(str), R.team)
    return R


def exclusions():
    ex = pd.read_csv(f'{HERE}/exclusions.csv')
    ex['kind'] = ex['kind'].str.strip().str.lower()
    ex['session'] = ex['session'].fillna('*').astype(str)
    return ex


def excl_set(ex, sessions, kinds=None):
    """(season, round, driver) for exclusions covering any of `sessions`."""
    out = set()
    for s, r, ss, d, k in zip(ex.season, ex['round'], ex.session, ex.driver, ex.kind):
        if (ss in sessions or ss == '*') and (kinds is None or k in kinds):
            out.add((int(s), int(r), d))
    return out


def solve_rw(ia, ib, y, w, keys, lam_level, lam_smooth, extra_diag=None):
    """Weighted least squares for y = th[a]-th[b], random walk across seasons per driver.
    keys: list of (driver, season)."""
    n = len(keys)
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    rows = np.concatenate([ia, ib, ia, ib]); cols = np.concatenate([ia, ib, ib, ia])
    vals = np.concatenate([w, w, -w, -w])
    H = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    g = np.zeros(n)
    np.add.at(g, ia, w * y); np.add.at(g, ib, -w * y)
    d = np.full(n, lam_level, float)
    if extra_diag is not None:
        d += extra_diag
    H = H + diags(d)
    by = {}
    for i, (dr, s) in enumerate(keys):
        by.setdefault(dr, []).append((s, i))
    r2, c2, v2 = [], [], []
    for dr, lst in by.items():
        lst.sort()
        for (s0, i0), (s1, i1) in zip(lst, lst[1:]):
            lam = lam_smooth / (s1 - s0)
            r2 += [i0, i1, i0, i1]; c2 += [i0, i1, i1, i0]; v2 += [lam, lam, -lam, -lam]
    H = H + coo_matrix((v2, (r2, c2)), shape=(n, n)).tocsr()
    return spsolve(H.tocsc(), g)
