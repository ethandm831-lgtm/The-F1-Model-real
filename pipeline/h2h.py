"""Team-mate head-to-head ratings (log-odds of beating the team-mate), quali and race.
In-season update with priors from the driver's last rated season (frozen sheet values)."""
import itertools
import numpy as np, pandas as pd
from scipy.optimize import minimize
from wholefield import DRIVER_ERR


def outcomes(R, ex, season, kind):
    """kind 'Q' -> Q and SQ sessions by qualifying position; 'R' -> R and SR by finishing order."""
    sess = ('Q', 'SQ') if kind == 'Q' else ('R', 'SR')
    X = R[(R.season == season) & R.kind.isin(sess)]
    exs = {(int(r), d) for s, r, d, ss in zip(ex.season, ex['round'], ex.driver, ex.session)
           if int(s) == season and (ss == kind or ss == '*' or (kind == 'R' and ss == 'SR'))}
    rows = []
    for (rnd, k, car), g in X.groupby(['round', 'kind', 'car']):
        if len(g) < 2:
            continue
        ok = []
        for _, x in g.iterrows():
            if (int(rnd), x.driver) in exs:
                continue
            if kind == 'R':
                reason = x.reason if isinstance(x.reason, str) else ''
                if reason and reason not in DRIVER_ERR and pd.isna(x.pos):
                    continue
                if reason in ('Did not start', 'Withdrew'):
                    continue
                key = x.order if pd.notna(x.order) else x.pos
            else:
                key = x.pos if pd.notna(x.pos) else x.order
            if pd.isna(key):
                continue
            ok.append((key, x.driver))
        ok.sort()
        m = len(ok)
        for (ka, a), (kb, b) in itertools.combinations(ok, 2):
            rows.append(dict(round=rnd, session=k, win=a, lose=b, w=(1.0 / (m - 1)) * (0.5 if k in ('SQ', 'SR') else 1.0)))
    return pd.DataFrame(rows)


def fit(O, prior, lam=2.0, lam_new=1.0, new=0.0):
    drivers = sorted(set(O.win) | set(O.lose)) if len(O) else []
    ix = {d: i for i, d in enumerate(drivers)}
    a = O.win.map(ix).to_numpy(); b = O.lose.map(ix).to_numpy(); w = O.w.to_numpy()
    mu = np.array([prior.get(d, new) for d in drivers]); lp = np.array([lam if d in prior else lam_new for d in drivers])

    def f(x):
        z = x[a] - x[b]; p = 1 / (1 + np.exp(-z))
        g = np.zeros(len(x)); gz = w * (1 - p)
        np.add.at(g, a, -gz); np.add.at(g, b, gz)
        return -np.sum(w * np.log(p)) + 0.5 * np.sum(lp * (x - mu) ** 2), g + lp * (x - mu)
    r = minimize(f, mu.copy(), jac=True, method='L-BFGS-B')
    n = np.zeros(len(drivers)); np.add.at(n, a, 1); np.add.at(n, b, 1)
    return pd.DataFrame({'driver': drivers, 'rating': r.x, 'n': n})
