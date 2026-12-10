"""In-season one-lap update: previous season frozen (from the sheet), current season fitted.

skill (in % of lap, lower = faster) for each current-season driver:
  team-mate gaps this season:  gap_ab = s_a - s_b + noise   (capped, exclusions out)
  prior: s_d ~ N(prev_d, 1/lam)  where prev_d = -N_prev * AE_prev (previous season era score -> %)
  rookies: weak prior at the rookie level
Then era score N = (mean of regulars - s) / sd of regulars (regulars: 8+ sessions).
"""
import numpy as np, pandas as pd


def fit_season(P, prev, lam=2.0, lam_rookie=0.3, rookie_level=None, trim_k=2.0, iters=4, cap=2.5):
    """P: pairs of this season (a,b,gap,excl,m). prev: dict driver -> prior skill (%)."""
    drivers = sorted(set(P.a) | set(P.b))
    ix = {d: i for i, d in enumerate(drivers)}
    n = len(drivers)
    ia = P.a.map(ix).to_numpy(); ib = P.b.map(ix).to_numpy(); y = P.gap.to_numpy()
    base = 1.0 / (P.m.to_numpy() - 1)
    base[(np.abs(y) > cap) | P.excl.to_numpy()] = 0
    if rookie_level is None:
        rookie_level = np.mean(list(prev.values())) if prev else 0.0
    mu = np.array([prev.get(d, rookie_level) for d in drivers])
    lp = np.array([lam if d in prev else lam_rookie for d in drivers])

    def solve(w):
        H = np.diag(lp.astype(float)); g = lp * mu
        np.add.at(H, (ia, ia), w); np.add.at(H, (ib, ib), w)
        np.add.at(H, (ia, ib), -w); np.add.at(H, (ib, ia), -w)
        np.add.at(g, ia, w * y); np.add.at(g, ib, -w * y)
        return np.linalg.solve(H, g)

    w = base.copy(); th = solve(w)
    if trim_k:
        for _ in range(iters):
            r = y - (th[ia] - th[ib]); live = base > 0
            if live.sum() < 5:
                break
            sc = 1.4826 * np.median(np.abs(r[live] - np.median(r[live])))
            tr = live & (np.abs(r) > trim_k * max(sc, 1e-6))
            w = base.copy(); w[tr] = 0
            th = solve(w)
    cnt = np.zeros(n); np.add.at(cnt, ia, (base > 0) * 1.0); np.add.at(cnt, ib, (base > 0) * 1.0)
    return pd.DataFrame({'driver': drivers, 'skill': th, 'sessions': cnt})


def era(df, val='skill', n='sessions', minn=8, sign=-1):
    reg = df[df[n] >= minn]
    mu, sd = reg[val].mean(), reg[val].std()
    return sign * (df[val] - mu) / sd, sd
