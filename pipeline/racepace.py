"""Race pace (2018 on): team-mate gaps on green-flag laps both drivers completed.

Per race and team-mate pair: median over common green laps of 100*ln(t_a/t_b), dropping lap 1,
pit in/out laps, laps not run under green ('status' other than '1'), deleted laps,
and laps more than 7% off the driver's own median (stuck in traffic incidents, spins).
Then the same in-season update as one-lap: prior from the driver's last rated season.
"""
import glob, json, os, math, itertools
import numpy as np, pandas as pd
import yaml

F1DB = '/home/claude/f1db/src/data'


def round_map(season, root):
    """folder name -> round, by race date."""
    dates = {}
    for d in glob.glob(f'{F1DB}/seasons/{season}/races/*'):
        r = yaml.safe_load(open(d + '/race.yml'))
        dates[str(r['date'])] = r['round']
    out = {}
    for f in glob.glob(f'{root}/*/Race'):
        ev = os.path.basename(os.path.dirname(f))
        any_drv = glob.glob(f + '/*/laptimes.json')
        if not any_drv:
            continue
        d = json.load(open(any_drv[0]))
        ds = [x for x in d.get('lSD', []) if isinstance(x, str) and x[:2] == '20']
        if not ds:
            continue
        day = ds[-1][:10]
        if day in dates:
            out[ev] = dates[day]
        else:  # timezone edge: try previous/next day
            import datetime as dt
            t = dt.date.fromisoformat(day)
            for k in (-1, 1):
                dd = str(t + dt.timedelta(days=k))
                if dd in dates:
                    out[ev] = dates[dd]
    return out


def laps(season, root):
    rm = round_map(season, root)
    rows = []
    for ev, rnd in rm.items():
        for sess, kind in (('Race', 'R'), ('Sprint', 'SR')):
            for f in glob.glob(f'{root}/{ev}/{sess}/*/laptimes.json'):
                d = json.load(open(f))
                n = len(d.get('lap', []))
                for i in range(n):
                    t = d['time'][i]
                    if not isinstance(t, (int, float)):
                        continue
                    rows.append(dict(round=rnd, kind=kind, num=str(d['dNum'][i]), lap=d['lap'][i], t=float(t),
                                     status=str(d['status'][i]), pin=d['pin'][i] != 'None', pout=d['pout'][i] != 'None',
                                     deleted=bool(d['del'][i]), compound=d['compound'][i], life=d['life'][i],
                                     pos=d['pos'][i], sest=d['sesT'][i] if isinstance(d['sesT'][i], (int, float)) else np.nan))
    return pd.DataFrame(rows)


def race_pairs(L, R, ex, season, off=0.07):
    """Per race, per team-mate pair: median % gap on common clean green laps."""
    X = R[(R.season == season) & R.kind.isin(['R', 'SR'])]
    num = {}
    for _, x in X.iterrows():
        pass
    # driver number -> driver id per round from f1db race results (driverNumber not in results.csv) -> use yaml
    E = ex[(ex.season == season) & ex.session.isin(['R', 'SR', '*'])]
    cut, dropr, orders = {}, set(), set()
    for r, d, k, lap in zip(E['round'], E.driver, E.kind, E.lap):
        r = int(r)
        if k in ('hardware', 'damage'):
            if isinstance(lap, str) and lap.strip().isdigit():
                cut[(r, d)] = min(cut.get((r, d), 999), int(lap))
            elif isinstance(lap, (int, float)) and not pd.isna(lap):
                cut[(r, d)] = min(cut.get((r, d), 999), int(lap))
            elif str(lap).strip() == 'start':
                pass
            else:
                dropr.add((r, d))
        elif k == 'team orders':
            orders.add((r, d))
    nm = {}
    for d in glob.glob(f'{F1DB}/seasons/{season}/races/*'):
        rr = yaml.safe_load(open(d + '/race.yml'))['round']
        for fn, kind in (('race-results.yml', 'R'), ('sprint-race-results.yml', 'SR')):
            p = f'{d}/{fn}'
            if os.path.exists(p):
                for x in yaml.safe_load(open(p)) or []:
                    nm[(rr, kind, str(x['driverNumber']))] = (x['driverId'], x['constructorId'])
    L = L.copy()
    L['driver'] = [nm.get((r, k, n), (None, None))[0] for r, k, n in zip(L['round'], L.kind, L.num)]
    L['team'] = [nm.get((r, k, n), (None, None))[1] for r, k, n in zip(L['round'], L.kind, L.num)]
    L = L[L.driver.notna()]
    ok = (L.lap > 1) & ~L.pin & ~L.pout & (L.status == '1') & ~L.deleted
    L = L[ok].copy()
    med = L.groupby(['round', 'kind', 'driver']).t.transform('median')
    L = L[(L.t / med - 1).abs() < off]
    rows = []
    for (rnd, kind, team), g in L.groupby(['round', 'kind', 'team']):
        ds = sorted(g.driver.unique())
        for a, b in itertools.combinations(ds, 2):
            if kind == 'R' and ((rnd, a) in dropr or (rnd, b) in dropr):
                continue
            A = g[g.driver == a].set_index('lap'); B = g[g.driver == b].set_index('lap')
            if kind == 'R':
                A = A[A.index < cut.get((rnd, a), 999)]; B = B[B.index < cut.get((rnd, b), 999)]
            common = A.index.intersection(B.index)
            if kind == 'R' and ((rnd, a) in orders or (rnd, b) in orders):
                close = (A.loc[common, 'sest'] - B.loc[common, 'sest']).abs() < 1.0
                common = common[~close.to_numpy()]
            if len(common) < 5:
                continue
            gaps = 100 * np.log(A.loc[common, 't'].to_numpy() / B.loc[common, 't'].to_numpy())
            rows.append(dict(season=season, round=rnd, session=kind, team=team, a=a, b=b, gap=float(np.median(gaps)),
                             laps=len(common), excl=False, m=2))
    return pd.DataFrame(rows)
