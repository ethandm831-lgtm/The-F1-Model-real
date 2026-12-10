"""Racecraft (1994 on, field version): finishing order vs what race pace, grid slot and car predict.

P(A ahead of B) = sigmoid(b_pace*(pace_B - pace_A) + b_grid*(log grid_B - log grid_A) + b_car*(car_A - car_B) + rc_A - rc_B)
pace = driver's median clean green lap that race, as % over the race's fastest median.
Mechanical failures and not-his-fault collision retirements are left out; excluded races are left out.
rc is per driver-season with a ridge pull to 0 (lam).
"""
import itertools
import numpy as np, pandas as pd
from scipy.optimize import minimize
from wholefield import DRIVER_ERR


def build(R, ex, season, L, carv):
    X = R[(R.season == season) & (R.kind == 'R')]
    exs = {(int(r), d) for s, r, d, ss, k, fa in zip(ex.season, ex['round'], ex.driver, ex.session, ex.kind, ex.fault)
           if int(s) == season and ss in ('R', '*') and not (k == 'incident' and fa == 'his fault')}
    ok = (L.lap > 1) & ~L.pin.astype(bool) & ~L.pout.astype(bool) & (L.status.astype(str) == '1') & ~L.deleted.astype(bool)
    Lc = L[ok]
    med = Lc.groupby(['round', 'driver']).t.median()
    rows = []
    for rnd, g in X.groupby('round'):
        g = g.sort_values('order' if g.order.notna().any() else 'pos')
        keep = []
        for _, x in g.iterrows():
            if (int(rnd), x.driver) in exs:
                continue
            reason = x.reason if isinstance(x.reason, str) else ''
            if reason and reason not in DRIVER_ERR and pd.isna(x.pos):
                continue
            if (rnd, x.driver) not in med.index:
                continue
            gnum = pd.to_numeric(x.grid, errors='coerce')
            x = x.copy(); x['g'] = float(gnum) if pd.notna(gnum) and gnum > 0 else float(len(g))
            keep.append(x)
        if len(keep) < 4:
            continue
        best = min(med[(rnd, x.driver)] for x in keep)
        for i, j in itertools.combinations(range(len(keep)), 2):
            a, b = keep[i], keep[j]
            pa = 100 * (med[(rnd, a.driver)] / best - 1); pb = 100 * (med[(rnd, b.driver)] / best - 1)
            rows.append(dict(round=rnd, a=a.driver, b=b.driver, dpace=pb - pa,
                             dgrid=np.log(b.g) - np.log(a.g),
                             dcar=carv.get(a.team, 0) - carv.get(b.team, 0), w=1.0 / (len(keep) - 1)))
    return pd.DataFrame(rows)


def fit(D, lam=4.0, beta=None):
    drivers = sorted(set(D.a) | set(D.b)); ix = {d: i for i, d in enumerate(drivers)}
    a = D.a.map(ix).to_numpy(); b = D.b.map(ix).to_numpy(); w = D.w.to_numpy()
    F = D[['dpace', 'dgrid', 'dcar']].to_numpy()
    nb = 3; n = len(drivers)
    fixb = beta is not None

    def f(x):
        bb = np.array(beta) if fixb else x[:nb]; rc = x[nb:] if not fixb else x
        z = F @ bb + rc[a] - rc[b]; p = 1 / (1 + np.exp(-z))
        gz = w * (1 - p)
        grc = np.zeros(n); np.add.at(grc, a, -gz); np.add.at(grc, b, gz); grc += lam * rc
        val = -np.sum(w * np.log(p)) + 0.5 * lam * np.sum(rc ** 2)
        if fixb:
            return val, grc
        gb = -(F * gz[:, None]).sum(0)
        return val, np.concatenate([gb, grc])
    x0 = np.zeros(n if fixb else n + nb)
    r = minimize(f, x0, jac=True, method='L-BFGS-B')
    bb = np.array(beta) if fixb else r.x[:nb]; rc = r.x if fixb else r.x[nb:]
    cnt = pd.concat([D.drop_duplicates(['round', 'a']).a, D.drop_duplicates(['round', 'b']).b]).groupby(level=0).size()
    races = D.melt(id_vars=['round'], value_vars=['a', 'b']).drop_duplicates(['round', 'value']).value.value_counts()
    return pd.DataFrame({'driver': drivers, 'racecraft': rc, 'races': [races.get(d, 0) for d in drivers]}), bb
