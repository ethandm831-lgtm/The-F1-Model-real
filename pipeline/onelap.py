"""One-lap pace: team-mate qualifying gaps -> per driver-season skill (% of lap)."""
import sys, math, itertools
import numpy as np, pandas as pd
from common import results, exclusions, excl_set, solve_rw, HERE

CAP = 2.5


def pairs(R, ex):
    Q = R[R.kind.isin(['Q', 'SQ'])].copy()
    bad = excl_set(ex, {'Q'})
    rows = []
    for (s, r, k, car), g in Q.groupby(['season', 'round', 'kind', 'car']):
        if len(g) < 2:
            continue
        g = g.sort_values('driver')
        for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
            ta = tb = None; seg = None
            for sg in ('q3', 'q2', 'q1'):
                if pd.notna(a[sg]) and pd.notna(b[sg]):
                    ta, tb, seg = a[sg], b[sg], sg; break
            if seg is None and pd.notna(a.time) and pd.notna(b.time):
                ta, tb, seg = a.time, b.time, 'time'
            if seg is None or ta <= 0 or tb <= 0:
                continue
            rows.append(dict(season=s, round=r, session=k, car=car, a=a.driver, b=b.driver, seg=seg,
                             ta=ta, tb=tb, gap=100 * math.log(ta / tb), m=len(g),
                             excl=((s, r, a.driver) in bad) or ((s, r, b.driver) in bad)))
    return pd.DataFrame(rows)


def fit(P, lam_level=0.5, lam_smooth=20.0, trim_k=2.0, adapt=0.0, iters=4, multi='inv'):
    keys = sorted(set(zip(P.a, P.season)) | set(zip(P.b, P.season)))
    idx = {k: i for i, k in enumerate(keys)}
    ia = np.array([idx[k] for k in zip(P.a, P.season)]); ib = np.array([idx[k] for k in zip(P.b, P.season)])
    y = P.gap.to_numpy()
    base = np.ones(len(P))
    if multi == 'inv':
        base = base / (P.m.to_numpy() - 1)
    base[(np.abs(y) > CAP) | P.excl.to_numpy()] = 0
    w = base.copy()
    th = solve_rw(ia, ib, y, w, keys, lam_level, lam_smooth)
    for _ in range(iters):
        r = y - (th[ia] - th[ib]); live = base > 0
        sc = 1.4826 * np.median(np.abs(r[live] - np.median(r[live])))
        tr = live & (np.abs(r) > trim_k * sc)
        w = base.copy(); w[tr] = base[tr] * adapt
        th = solve_rw(ia, ib, y, w, keys, lam_level, lam_smooth)
    cnt = np.zeros(len(keys)); np.add.at(cnt, ia, (w > 0) * 1.0); np.add.at(cnt, ib, (w > 0) * 1.0)
    out = pd.DataFrame({'driver': [k[0] for k in keys], 'season': [k[1] for k in keys], 'skill': th, 'n': cnt})
    return out, w


if __name__ == '__main__':
    R = results(); ex = exclusions()
    P = pairs(R, ex)
    P.to_csv(f'{HERE}/qpairs.csv', index=False)
    print(len(P), 'pairs')
