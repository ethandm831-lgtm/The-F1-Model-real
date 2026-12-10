"""Rebuild 2026 form after each race for Ethan's F1 sheet.

Usage: python3 refresh.py /path/to/f1db   (the f1db git repo root)
Writes in the current folder:
  fantasy_st.json  -> values for 'Fantasy Calc'!D2:E23 (stQ, stR in roster order)
  trackQ.csv       -> paste at 'Track Calc' row 2 (A2), 506 rows
  trackR.csv       -> paste at 'Track Calc' row 508 (A508), 506 rows
  report.txt       -> what happened, roster check, top of next race
"""
import sys, os, glob, json
import yaml, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
F1DB = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/f1db/f1db'
rep = []

# 1. results tables from f1db (same as trackpred/data.py)
rows, races = [], []
for s in range(2010, 2027):
    for d in sorted(glob.glob(f'{F1DB}/src/data/seasons/{s}/races/*')):
        r = yaml.safe_load(open(d + '/race.yml'))
        races.append(dict(season=s, round=r['round'], circuit=r['circuitId'], layout=r.get('circuitLayoutId'),
                          ctype=r.get('circuitType'), date=str(r['date'])))
        for kind, fn in [('Q', 'qualifying-results.yml'), ('R', 'race-results.yml')]:
            p = d + '/' + fn
            if not os.path.exists(p):
                continue
            for x in yaml.safe_load(open(p)) or []:
                rows.append(dict(season=s, round=r['round'], kind=kind, driver=x['driverId'], team=x['constructorId'],
                                 pos=x.get('positionNumber') or x.get('position'), order=x.get('positionDisplayOrder'),
                                 reason=x.get('reasonRetired'), laps=x.get('laps')))
pd.DataFrame(races).to_csv('races.csv', index=False)
pd.DataFrame(rows).to_csv('results.csv', index=False)

sys.path.insert(0, HERE)
from btlib import R, ev, fit_window, strength  # reads the csvs above

last = R[(R.season == 2026) & R.apply(lambda r: (r.season, r['round'], 'R') in ev, axis=1)].idx.max()
last_round = int(R['round'][last])
rep.append(f'Last 2026 race in f1db: round {last_round}')
nxt = last + 1

ro = pd.read_csv(os.path.join(HERE, 'roster.csv'))  # driver, team, k, name, tname
X = pd.read_csv('results.csv')
lr = X[(X.season == 2026) & (X['round'] == last_round) & (X.kind == 'R')]
team_now = dict(zip(lr.driver, lr.team))
missing = [d for d in ro.driver if d not in team_now]
extra = [d for d in lr.driver.unique() if d not in set(ro.driver)]
moved = [d for d in ro.driver if d in team_now and team_now[d] != ro.set_index('driver').team[d]]
if missing or extra or moved:
    rep.append(f'ROSTER CHANGE: missing {missing}, new {extra}, changed team {moved}. Sheet roster not updated; check by hand.')
g = ro[['driver', 'team']].copy()

coef = json.load(open(os.path.join(HERE, 'coef3.json')))
tc = json.load(open(os.path.join(HERE, 'tc2026.json')))
cal = R[R.season == 2026]
NS = 40000
PHI = 0.894
st_out = {}
outs = {'Q': [], 'R': []}
for kind in ['Q', 'R']:
    m = fit_window(kind, nxt)
    st = strength(m, g, 2026)
    st_out[kind] = [round(float(v), 4) for v in st]
    K = 1 if kind == 'Q' else 3
    gf, bf1, _ = coef[kind]['front']
    gb, bb1, _ = coef[kind]['back']
    for _, c in cal.iterrows():
        rd = int(c['round'])
        t = np.array(tc[f'{kind}{rd}'])
        res = {}
        for label, tt in [('track', t), ('none', t * 0)]:
            rng = np.random.default_rng(7)
            zf = gf * st + bf1 * tt
            zb = gb * st + bb1 * tt
            n = len(st)
            fin = (rng.random((NS, n)) < PHI) if kind == 'R' else np.ones((NS, n), bool)
            Gf = np.where(fin, rng.gumbel(size=(NS, n)) + zf, -1e9)
            top = np.argsort(-Gf, axis=1)[:, :K]
            Gb = np.where(fin, rng.gumbel(size=(NS, n)) + zb, -1e9)
            Gb[np.arange(NS)[:, None], top] = 1e9 + np.arange(K, 0, -1)[None, :]
            order = np.argsort(-Gb, axis=1)
            pos = np.empty_like(order)
            pos[np.arange(NS)[:, None], order] = np.arange(n)
            ok = Gb > -1e8
            exp = np.array([(pos[:, k][ok[:, k]] + 1).mean() for k in range(n)])
            res[label] = (exp, pos, ok)
        exp, pos, ok = res['track']
        gain = res['none'][0] - exp
        for k in range(len(st)):
            p = pos[:, k]
            p1 = (p == 0).mean() if kind == 'Q' else ((p == 0) & ok[:, k]).mean()
            outs[kind].append((rd, kind, int(ro.k[k]), exp[k], p1, ((p < 3) & ok[:, k]).mean(),
                               ((p < 10) & ok[:, k]).mean(), gain[k]))

def f3(x):
    s = f'{x:.3f}'
    return s[1:] if s.startswith('0') else s

for kind, fn in [('Q', 'trackQ.csv'), ('R', 'trackR.csv')]:
    L = sorted(outs[kind], key=lambda r: (r[0], r[3]))
    with open(fn, 'w') as f:
        for rd, kd, k, e, p1, p3, p10, gn in L:
            gn = round(gn, 1)
            f.write(f'{rd},{kd},{k},{e:.2f},{f3(p1)},{f3(p3)},{f3(p10)},{0.0 if gn == 0 else gn}\n')

json.dump(st_out, open('fantasy_st.json', 'w'))
nr = int(R['round'][nxt]) if nxt < len(R) and R.season[nxt] == 2026 else None
if nr:
    for kind in 'QR':
        top = sorted([r for r in outs[kind] if r[0] == nr], key=lambda r: r[3])[:5]
        names = dict(zip(ro.k, ro.name))
        rep.append(f'Round {nr} {"qualifying" if kind == "Q" else "race"} top 5: ' +
                   ', '.join(f'{names[r[2]]} ({r[4]:.0%} {"pole" if kind == "Q" else "win"})' for r in top))
open('report.txt', 'w').write('\n'.join(rep) + '\n')
print('\n'.join(rep))
