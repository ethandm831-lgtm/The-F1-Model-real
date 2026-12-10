"""Race-by-race category scores for the public site.

For every 2026 race and driver: Qualifying, Pace, Tyre, Wet (team-mate based, same data the
ratings use), Racecraft (finish vs what grid slot and race pace predicted), Defence and Attack
(battle outcomes vs the battle model's expectation), Awareness (driver-caused retirement).
Each race value becomes a weekend grade (50 to 99, against every race value of the season),
and a running season grade that moves a lot early in the year and little late (shrunk mean).
Races affected by exclusions (hardware, team orders, damage, not-his-fault penalties) are
flagged and left out of the scores that the exclusion covers.

Usage: python3 build_scores.py SEASON OUT.json
Inputs: f1db clone, TracingInsights laps for SEASON, adref/pairs26.csv (quali pairs),
adref/lap26.csv (lap pairs), adref/ent26.csv (entries), exclusions.csv, defence model + episodes.
"""
import sys, os, glob, json, math, warnings
import numpy as np, pandas as pd, yaml
from scipy.stats import norm
warnings.filterwarnings('ignore')
SEASON = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
OUT = sys.argv[2] if len(sys.argv) > 2 else 'scores.json'
H = '/home/claude'
F1DB = f'{H}/f1db/f1db/src/data/seasons/{SEASON}/races'
K = 3.0  # races of prior weight in the running season score

NAMES = {'australia':'Australia','china':'China','japan':'Japan','miami':'Miami','canada':'Canada','monaco':'Monaco',
 'barcelona-catalunya':'Barcelona','austria':'Austria','great-britain':'Great Britain','belgium':'Belgium','hungary':'Hungary',
 'netherlands':'Netherlands','italy':'Italy','spain':'Spain','azerbaijan':'Azerbaijan','bahrain':'Bahrain','singapore':'Singapore',
 'united-states':'United States','mexico':'Mexico','sao-paulo':'São Paulo','las-vegas':'Las Vegas','qatar':'Qatar','abu-dhabi':'Abu Dhabi',
 'saudi-arabia':'Saudi Arabia','emilia-romagna':'Emilia-Romagna','madrid':'Madrid'}

# ---------- races, results, names
races, res, dnames, teams = [], [], {}, {}
for d in sorted(glob.glob(F1DB + '/*')):
    r = yaml.safe_load(open(d + '/race.yml')); p = d + '/race-results.yml'
    if not os.path.exists(p): continue
    races.append(dict(round=r['round'], name=NAMES.get(r['grandPrixId'], r['grandPrixId'].replace('-', ' ').title()), date=str(r['date'])))
    for x in yaml.safe_load(open(p)) or []:
        res.append(dict(round=r['round'], driver=x['driverId'], team=x['constructorId'], pos=x.get('position'),
                        order=x.get('positionDisplayOrder'), grid=x.get('gridPosition'), num=x.get('driverNumber'),
                        retired=x.get('reasonRetired'), laps=x.get('laps'), pts=x.get('points')))
R = pd.DataFrame(res)
for f in glob.glob(f'{H}/f1db/f1db/src/data/drivers/*.yml'):
    pass
drv_names = {}
for did in R.driver.unique():
    y = yaml.safe_load(open(f'{H}/f1db/f1db/src/data/drivers/{did}.yml'))
    drv_names[did] = y.get('name') or did
team_names = {}
for tid in R.team.unique():
    y = yaml.safe_load(open(f'{H}/f1db/f1db/src/data/constructors/{tid}.yml'))
    team_names[tid] = y.get('name') or tid

# ---------- exclusions (session R covers pace, tyre, wet, racecraft; Q covers qualifying)
ex = pd.read_csv(f'{H}/exclusions.csv'); ex = ex[ex.season == SEASON]
exR = {(int(a), b) for a, b, s in zip(ex['round'], ex.driver, ex.session) if s in ('R', 'SR')}
exQ = {(int(a), b) for a, b, s in zip(ex['round'], ex.driver, ex.session) if s == 'Q'}
notes = [dict(round=int(r), driver=d, kind=k.title() if k != 'team orders' else 'Team orders', note=n)
         for r, d, k, n in zip(ex['round'], ex.driver, ex.kind, ex.note)]
extra = f'{H}/site/penalties.json'  # penalties from the sheet's Add Data tab, written by the updater
if os.path.exists(extra):
    for p in json.load(open(extra)):
        notes.append(p)
        if p.get('fault') == 'No': exR.add((int(p['round']), p['driver']))

vals = []  # (round, driver, cat, value)
def add(rd, d, cat, v):
    if v is not None and np.isfinite(v): vals.append((int(rd), d, cat, float(v)))

# ---------- qualifying and race pace, tyre, wet from team-mate pairs
Q = pd.read_csv(f'{H}/adref/pairs26.csv') if SEASON == 2026 else pd.read_csv(f'{H}/adref/pairs.csv')
for _, x in Q[(Q.Season == SEASON) & (Q.Session == 'Q')].iterrows():
    a, b, rd = x['Driver A'], x['Driver B'], int(x.Round)
    if (rd, a) in exQ or (rd, b) in exQ: continue
    g = 100 * math.log(x['Time A (s)'] / x['Time B (s)'])
    if abs(g) > 2.5: continue
    add(rd, a, 'qual', -g); add(rd, b, 'qual', g)
L = pd.read_csv(f'{H}/adref/lap26.csv'); L = L[(L.season == SEASON) & (L.session == 'R')]
for _, x in L.iterrows():
    a, b, rd = x.driver_a, x.driver_b, int(x['round'])
    if (rd, a) in exR or (rd, b) in exR: continue
    if pd.notna(x.race_time_a) and x.common_laps >= 8:
        g = 100 * math.log(x.race_time_a / x.race_time_b)
        add(rd, a, 'pace', -g); add(rd, b, 'pace', g)
    if pd.notna(x.deg_diff) and x.deg_laps >= 10:
        add(rd, a, 'tyre', -x.deg_diff); add(rd, b, 'tyre', x.deg_diff)
    if pd.notna(x.wet_gap) and x.wet_laps >= 5:
        add(rd, a, 'wet', -x.wet_gap); add(rd, b, 'wet', x.wet_gap)

# ---------- racecraft: finish vs what grid and race pace predicted
ENT = pd.read_csv(f'{H}/adref/ent26.csv'); ENT = ENT[(ENT.season == SEASON) & (ENT.session == 'R')]
stat = {(int(r), d): s for r, d, s in zip(ENT['round'], ENT.driver, ENT.status)}
def ti_pace(path):
    d = pd.DataFrame({k: json.load(open(path))[k] for k in ['time', 'lap', 'status', 'pin', 'pout', 'dNum']})
    d['time'] = pd.to_numeric(d.time.replace('None', np.nan), errors='coerce'); d['lap'] = pd.to_numeric(d.lap, errors='coerce')
    ok = d.time.notna() & (d.status.astype(str) == '1') & (d.pin.astype(str) == 'None') & (d.pout.astype(str) == 'None') & (d.lap > 1)
    m = d[ok].groupby('dNum').time.median()
    return m
tifiles = {}
for f in glob.glob(f'{H}/laps/ti{SEASON}/*/Race/session_laptimes.json'):
    j = json.load(open(f)); lsd = next((x for x in j['lSD'] if x and x != 'None'), None)
    if lsd: tifiles[lsd[:10]] = f
rows = []
for rc in races:
    rd = rc['round']; f = tifiles.get(rc['date'])
    import datetime as dt
    if not f:
        for off in (1, -1):
            k = str(dt.date.fromisoformat(rc['date']) + dt.timedelta(days=off))
            if k in tifiles: f = tifiles[k]
    if not f: continue
    med = ti_pace(f); rr = R[R['round'] == rd].copy()
    rr['pace'] = rr.num.astype(str).map(med)
    rr = rr[rr.pace.notna() & rr.grid.notna()]
    rr = rr[[stat.get((rd, d)) not in ('mechanical', 'collision', 'other') and (rd, d) not in exR for d in rr.driver]]
    if len(rr) < 10: continue
    n = len(rr)
    rr['pace_rank'] = rr.pace.rank(); rr['grid_rank'] = rr.grid.rank()
    rr['fin_rank'] = rr.order.rank()
    for x in rr.itertuples(): rows.append((rd, x.driver, x.grid_rank / n, x.pace_rank / n, x.fin_rank / n, n))
P = pd.DataFrame(rows, columns=['round', 'driver', 'g', 'p', 'f', 'n'])
X = np.c_[np.ones(len(P)), P.g, P.p]; beta = np.linalg.lstsq(X, P.f, rcond=None)[0]
P['exp'] = X @ beta
for x in P.itertuples(): add(x.round, x.driver, 'racecraft', (x.exp - x.f) * x.n)  # places better than expected

# ---------- defence and attack from battles
sys.path.insert(0, f'{H}/defence'); import fit3 as M
pre = open(f'{H}/defence/fit3.py').read().split('BASE=')[0].split('\n', 3)[3]
def prep(E):
    ns = {'E': E.copy(), 'np': np, 'pd': pd}; exec(pre, ns); return ns['E']
base = pd.concat([pd.read_pickle(f'{H}/defence/{f}') for f in ('eps4.pkl', 'eps_qatar.pkl', 'eps_ad.pkl')], ignore_index=True)
tm = pd.concat([pd.read_pickle(f'{H}/defence/eps_tm.pkl'), pd.read_pickle(f'{H}/defence/eps_tm_ad.pkl')], ignore_index=True)
E = prep(pd.concat([base, tm], ignore_index=True)); E = E[E.yr == SEASON]
model = pd.read_pickle(f'{H}/defence/model_current.pkl')
E['p'] = M.predict(model, E)
# map 3-letter codes to driver ids, race by race
code2id = {}
for rc in races:
    f = tifiles.get(rc['date'])
    if not f: continue
    j = json.load(open(f)); rr = R[R['round'] == rc['round']]
    n2d = dict(zip(rr.num.astype(str), rr.driver))
    for c, n in zip(j['drv'], j['dNum']):
        if str(n) in n2d: code2id[c] = n2d[str(n)]
ev2rd = {}
for rc in races:
    ev2rd[rc['name']] = rc['round']
def ev_round(ev):
    e = ev.replace(' Grand Prix', '')
    alias = {'Australian': 'Australia', 'Chinese': 'China', 'Japanese': 'Japan', 'Miami': 'Miami', 'Canadian': 'Canada', 'Monaco': 'Monaco',
             'Barcelona-Catalunya': 'Barcelona', 'Spanish': 'Spain', 'Austrian': 'Austria', 'British': 'Great Britain', 'Belgian': 'Belgium',
             'Hungarian': 'Hungary', 'Dutch': 'Netherlands', 'Italian': 'Italy', 'Azerbaijan': 'Azerbaijan', 'Bahrain': 'Bahrain',
             'Singapore': 'Singapore', 'United States': 'United States', 'Mexico City': 'Mexico', 'São Paulo': 'São Paulo',
             'Las Vegas': 'Las Vegas', 'Qatar': 'Qatar', 'Abu Dhabi': 'Abu Dhabi'}
    return ev2rd.get(alias.get(e, e))
E['round'] = E.ev.map(ev_round)
E = E[E.ses == 'Race'].dropna(subset=['round'])
for (rd, c), g in E.groupby(['round', 'de']):
    d = code2id.get(c)
    if d and len(g) >= 3: add(rd, d, 'defence', (g.p - g.passed).sum() / math.sqrt(len(g)))
for (rd, c), g in E.groupby(['round', 'att']):
    d = code2id.get(c)
    if d and len(g) >= 3: add(rd, d, 'attack', (g.passed - g.p).sum() / math.sqrt(len(g)))

# ---------- grades
V = pd.DataFrame(vals, columns=['round', 'driver', 'cat', 'v'])
sd = V.groupby('cat').v.std()
V['z'] = V.v / V.cat.map(sd)
V['grade'] = (50 + 49 * norm.cdf(V.z)).round().astype(int)
cats = ['qual', 'pace', 'racecraft', 'tyre', 'wet', 'defence', 'attack']
rounds = [r['round'] for r in races]
# running season score per driver per category
run = {}
finals = {c: [] for c in cats}
for d in R.driver.unique():
    for c in cats:
        s, n, seq = 0.0, 0, []
        vv = V[(V.driver == d) & (V.cat == c)].set_index('round').z
        for rd in rounds:
            if rd in vv.index: s += vv[rd]; n += 1
            seq.append(s / (n + K) if n else None)
        run[(d, c)] = seq
        if n >= 6: finals[c].append(seq[-1])
fsd = {c: (np.std(finals[c]) if len(finals[c]) > 2 else 1.0) for c in cats}
def sgrade(c, s): return None if s is None else int(round(50 + 49 * norm.cdf(s / fsd[c])))
# awareness: driver-caused retirements, shrunk rate
inc = {(int(r), d) for (r, d), s in stat.items() if s == 'driver'}
rate = len(inc) / max(1, len(stat))
drivers = {}
for d in R.driver.unique():
    rr = R[R.driver == d].sort_values('round'); started = set(rr['round'])
    per, aw, n_inc, n_st = [], [], 0, 0
    for rd in rounds:
        if rd in started:
            n_st += 1; n_inc += (rd, d) in inc
        z = (rate * n_st - n_inc) / math.sqrt(max(rate * (n_st + 4), 1e-9)) if n_st else None
        aw.append(None if z is None else int(round(50 + 49 * norm.cdf(z))))
    for rd in rounds:
        if rd not in started: per.append(None); continue
        x = rr[rr['round'] == rd].iloc[0]; e = dict(round=rd)
        e['team'] = team_names[x.team]; e['grid'] = None if pd.isna(x.grid) else int(x.grid)
        e['fin'] = int(x.pos) if pd.notna(x.pos) else None; e['ret'] = x.retired if isinstance(x.retired, str) else None
        e['pts'] = float(x.pts) if pd.notna(x.pts) else 0
        e['incident'] = (rd, d) in inc
        for c in cats:
            m = V[(V.driver == d) & (V['round'] == rd) & (V.cat == c)]
            e[c] = int(m.grade.iloc[0]) if len(m) else None
        zs = V[(V.driver == d) & (V['round'] == rd) & V.cat.isin(['qual', 'pace', 'racecraft'])].z
        e['weekend'] = int(round(50 + 49 * norm.cdf(zs.mean() * math.sqrt(len(zs)) / 1.4))) if len(zs) else None
        e['excluded'] = [n['kind'] for n in notes if n['round'] == rd and n['driver'] == d]
        per.append(e)
    season = {c: [sgrade(c, s) for s in run[(d, c)]] for c in cats}
    season['awareness'] = aw
    drivers[d] = dict(name=drv_names[d], team=team_names[rr.team.iloc[-1]], races=per, season=season, starts=int(len(rr)))

out = dict(season=SEASON, races=[], drivers=drivers, notes=[dict(n, name=drv_names.get(n['driver'], n['driver'])) for n in notes],
           method=dict(prior_races=K, racecraft_beta=[round(float(b), 3) for b in beta]))
for rc in races:
    rd = rc['round']; rr = R[R['round'] == rd].sort_values('order')
    top = [dict(d=drv_names[x.driver], team=team_names[x.team], fin=int(x.pos) if pd.notna(x.pos) else None,
                grid=None if pd.isna(x.grid) else int(x.grid), ret=x.retired if isinstance(x.retired, str) else None) for x in rr.itertuples()]
    out['races'].append(dict(rc, results=top))
json.dump(out, open(OUT, 'w'), ensure_ascii=False, separators=(',', ':'), default=lambda o: None if o is None else (int(o) if isinstance(o, (np.integer,)) else float(o)))
print('races', len(races), 'drivers', len(drivers), 'values', len(V), V.groupby('cat').size().to_dict())
