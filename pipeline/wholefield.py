"""Whole-field model: every pair of drivers in a race, P(A ahead of B) = sigmoid((d_A + c_A) - (d_B + c_B)).

In-season update: driver priors from the previous rated season (sheet values, frozen),
car priors from last season's car for the same team times a carry-over factor.
"""
import numpy as np, pandas as pd
from scipy.optimize import minimize

DRIVER_ERR = {'Accident', 'Spun off', 'Spin', 'Accident damage', 'Collision', 'Collision damage',
              'Ignored red light', 'Driver error'}


def race_orders(R, ex, season, kinds=('R',), drop_excl=True):
    """List of (round, [driver order], {driver: car}) with mechanical DNFs and excluded drivers removed."""
    X = R[(R.season == season) & R.kind.isin(kinds)].copy()
    exr = {(int(r), d) for s, r, d, ss in zip(ex.season, ex['round'], ex.driver, ex.session)
           if int(s) == season and ss in ('R', '*')}
    out = []
    for (rnd, k), g in X.groupby(['round', 'kind']):
        g = g.sort_values('order' if g.order.notna().any() else 'pos')
        keep = []
        for _, x in g.iterrows():
            if drop_excl and (int(rnd), x.driver) in exr:
                continue
            reason = x.reason if isinstance(x.reason, str) else ''
            if reason and reason not in DRIVER_ERR and pd.isna(x.pos):
                continue  # mechanical / non-driver retirement
            if reason in ('Did not start', 'DNS', 'Withdrew'):
                continue
            keep.append(x)
        if len(keep) < 2:
            continue
        out.append((int(rnd), k, [x.driver for x in keep], {x.driver: x.team for x in keep}))
    return out


def fit(orders, dprior, cprior, lam_d=4.0, lam_c=4.0, lam_d_new=0.5, lam_c_new=0.5,
        d_new=0.0, c_new=0.0, pair_w='inv'):
    drivers = sorted({d for o in orders for d in o[2]})
    teams = sorted({t for o in orders for t in o[3].values()})
    di = {d: i for i, d in enumerate(drivers)}; ti = {t: i for i, t in enumerate(teams)}
    A, B, W = [], [], []
    for rnd, k, order, car in orders:
        n = len(order)
        w = 1.0 / (n - 1) if pair_w == 'inv' else 1.0
        if k == 'SR':
            w *= 0.5
        for i in range(n):
            for j in range(i + 1, n):
                A.append((di[order[i]], ti[car[order[i]]])); B.append((di[order[j]], ti[car[order[j]]])); W.append(w)
    A = np.array(A); B = np.array(B); W = np.array(W)
    nd, nt = len(drivers), len(teams)
    md = np.array([dprior.get(d, d_new) for d in drivers]); ld = np.array([lam_d if d in dprior else lam_d_new for d in drivers])
    mc = np.array([cprior.get(t, c_new) for t in teams]); lc = np.array([lam_c if t in cprior else lam_c_new for t in teams])

    def f(x):
        d, c = x[:nd], x[nd:]
        z = d[A[:, 0]] + c[A[:, 1]] - d[B[:, 0]] - c[B[:, 1]]
        p = 1 / (1 + np.exp(-z))
        ll = np.sum(W * np.log(np.clip(p, 1e-12, None)))
        pen = 0.5 * np.sum(ld * (d - md) ** 2) + 0.5 * np.sum(lc * (c - mc) ** 2)
        gz = W * (1 - p)
        gd = np.zeros(nd); gc = np.zeros(nt)
        np.add.at(gd, A[:, 0], gz); np.add.at(gd, B[:, 0], -gz)
        np.add.at(gc, A[:, 1], gz); np.add.at(gc, B[:, 1], -gz)
        gd = -gd + ld * (d - md); gc = -gc + lc * (c - mc)
        return -ll + pen, np.concatenate([gd, gc])

    x0 = np.concatenate([md, mc])
    r = minimize(f, x0, jac=True, method='L-BFGS-B')
    d, c = r.x[:nd], r.x[nd:]
    races = {}
    for rnd, k, order, car in orders:
        if k == 'R':
            for x in order:
                races[x] = races.get(x, 0) + 1
    D = pd.DataFrame({'driver': drivers, 'rating': d, 'races': [races.get(x, 0) for x in drivers],
                      'team': [None] * nd})
    C = pd.DataFrame({'team': teams, 'car': c})
    return D, C
