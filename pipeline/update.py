"""In-season ratings update for the F1 Driver Skill Ratings sheet.

Usage: python3 update.py SEASON [--frozen target/season_data.csv]
Every earlier season is frozen at its sheet values; SEASON is refitted from F1DB and TracingInsights laps.
Writes out/SEASON/:
  season_rows.csv   one row per driver: the pushed Season Data columns (A-D, K-R, AK-AN, BE-BJ, DF)
  spread.csv        AD/AE/AF for SEASON (era spreads)
  cars.csv          Cars rows for SEASON (team, season, race car, quali car)
  pairs.csv         Pairs tab rows for SEASON (qualifying team-mate times)
  h2h_quali.csv     Head-to-Head qualifying columns for SEASON pairings
  report.txt
"""
import sys, os, json, glob, math, datetime as dt
import numpy as np, pandas as pd, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as datamod
from common import results, exclusions
import onelap, update_onelap, wholefield, h2h, racepace, racecraft

F1DB = datamod.F1DB
CARRY = 0.93
LINE = {'Audi': 'Kick Sauber', 'Kick Sauber': 'Sauber', 'Racing Bulls': 'RB', 'RB': 'AlphaTauri',
        'AlphaTauri': 'Toro Rosso', 'Aston Martin': 'Racing Point', 'Alpine': 'Renault', 'Alfa Romeo': 'Sauber'}
P = dict(onelap_lam=40, onelap_rookie=1.0, onelap_trim=2.0,
         race_lam=40, race_rookie=1.0, race_trim=0.0, race_cap=5.0,
         wf_ld=3.0, wf_lc=10.0, wf_car_scale=0.85, grid_ld=5.0, grid_lc=10.0,
         hq_lam=2.0, hq_new=0.5, hr_lam=2.0, hr_new=0.3, rc_lam=0.05, rc_beta=(1.479, 1.03, 0.557))


def num(x):
    return pd.to_numeric(x, errors='coerce')


def main(Y, frozen_path, laps_root):
    out_dir = f'{HERE}/out/{Y}'; os.makedirs(out_dir, exist_ok=True)
    rep = []
    T = pd.read_csv(frozen_path, dtype=str)
    T = T[T.A.notna()].copy()
    for c in ['A', 'M', 'N', 'O', 'P', 'AD', 'AE', 'AF', 'AK', 'AL', 'AM', 'AN', 'BE', 'DF']:
        T[c] = num(T[c])
    S = T[T.AD.notna()][['AD', 'AE', 'AF']].drop_duplicates('AD')
    T = T[T.A < Y]
    spq = dict(zip(S.AD, S.AE)); spr = dict(zip(S.AD, S.AF))
    cars_prev = pd.read_csv(f'{HERE}/target/cars.csv'); cars_prev.columns = ['team', 'season', 'car', 'carq']
    cars_prev = cars_prev[cars_prev.season < Y]
    cn = {}
    for f in glob.glob(f'{F1DB}/constructors/*.yml'):
        y = yaml.safe_load(open(f)); cn[y['id']] = y['name']
    dn, born = {}, {}
    for f in glob.glob(f'{F1DB}/drivers/*.yml'):
        y = yaml.safe_load(open(f)); dn[y['id']] = y['name']; born[y['id']] = str(y.get('dateOfBirth', ''))

    races, Rall = datamod.load(Y, Y)
    if Rall.empty or not (Rall.kind == 'R').any():
        print(f'{Y}: no race results in F1DB yet, nothing to update'); return None
    Rall.to_csv(f'{out_dir}/results_raw.csv', index=False)
    R = Rall.copy()
    R['car'] = np.where(R.engine.notna() & (R.engine != R.team), R.team + '|' + R.engine.astype(str), R.team)
    ex = exclusions()
    nraces = R[R.kind == 'R']['round'].nunique()
    rep.append(f'{Y}: {nraces} races in F1DB')

    def last_prior(col, conv=None):
        H = T[T[col].notna()].sort_values('A'); last = H.groupby('K').tail(1)
        if conv is None:
            return dict(zip(last.K, last[col]))
        return {k: conv(v, a) for k, v, a in zip(last.K, last[col], last.A)}

    en = {}
    for f in glob.glob(f'{F1DB}/engine-manufacturers/*.yml'):
        y = yaml.safe_load(open(f)); en[y['id']] = y['name']

    def tname(car):
        car = str(car)
        if '|' not in car:
            return cn.get(car, car)
        t, e = car.split('|')
        if e.startswith(t):
            return cn.get(t, t)
        return cn.get(t, t) + '-' + en.get(e, e)

    # ---- one-lap
    QP = onelap.pairs(R, ex)
    hp = {(s, r, d) for s, r, d, ss, k in zip(ex.season, ex['round'], ex.driver, ex.session, ex.kind)
          if ss == 'Q' and k in ('hardware', 'penalty')}
    QP['excl'] = [((s, r, a) in hp) or ((s, r, b) in hp) for s, r, a, b in zip(QP.season, QP['round'], QP.a, QP.b)]
    one = update_onelap.fit_season(QP, last_prior('N', lambda n, a: -n * spq[a]), lam=P['onelap_lam'],
                                   lam_rookie=P['onelap_rookie'], trim_k=P['onelap_trim'])
    one['N'], sdq = update_onelap.era(one)
    one = one.rename(columns={'sessions': 'M'})

    # ---- race pace (laps)
    rp = None; sdr = np.nan
    if laps_root and os.path.isdir(laps_root):
        L = racepace.laps(Y, laps_root)
        RP = racepace.race_pairs(L, R, ex, Y)
        if len(RP):
            rp = update_onelap.fit_season(RP, last_prior('P', lambda n, a: -n * spr[a]), lam=P['race_lam'],
                                          lam_rookie=P['race_rookie'], trim_k=P['race_trim'], cap=P['race_cap'])
            rp['P'], sdr = update_onelap.era(rp, minn=4)
            RP.to_csv(f'{out_dir}/race_pairs.csv', index=False)
            rp = rp.rename(columns={'sessions': 'O'})
    else:
        L = None
        rep.append('No lap data: race pace not updated')

    # ---- whole-field + cars (race) and grid model (quali)
    Rn = R.copy(); Rn['team'] = Rn.team.map(cn)

    def car_prior(col):
        prev = cars_prev[cars_prev.season == Y - 1]; prev = dict(zip(prev.team, prev[col]))
        cp = {}
        for t in Rn[Rn.kind == 'R'].team.unique():
            src = t if t in prev else LINE.get(t)
            if src in prev:
                cp[t] = CARRY * prev[src]
        return cp
    dp = last_prior('AM'); cp = car_prior('car')
    o = wholefield.race_orders(Rn, ex, Y)
    WF, CR = wholefield.fit(o, dp, cp, lam_d=P['wf_ld'], lam_c=P['wf_lc'],
                            d_new=np.mean(list(dp.values())) - 0.8, c_new=min(cp.values()) if cp else 0.0)
    exq = ex[ex.session == 'Q'].assign(session='R')
    gp = last_prior('BE'); cpq = car_prior('carq')
    oq = wholefield.race_orders(Rn, exq, Y, kinds=('Q',))
    GR, CQ = wholefield.fit(oq, gp, cpq, lam_d=P['grid_ld'], lam_c=P['grid_lc'],
                            d_new=np.mean(list(gp.values())) - 0.8, c_new=min(cpq.values()) if cpq else 0.0)

    # ---- head-to-heads
    HQ = h2h.fit(h2h.outcomes(R, ex, Y, 'Q'), last_prior('AL'), lam=P['hq_lam'], lam_new=P['hq_new'],
                 new=np.mean(list(last_prior('AL').values())) - 0.5)
    HR = h2h.fit(h2h.outcomes(R, ex, Y, 'R'), last_prior('AK'), lam=P['hr_lam'], lam_new=P['hr_new'],
                 new=np.mean(list(last_prior('AK').values())) - 0.5)

    # ---- racecraft
    RC = None
    if L is not None and len(L):
        nm = {}
        for d in glob.glob(f'{F1DB}/seasons/{Y}/races/*'):
            rr = yaml.safe_load(open(d + '/race.yml'))['round']
            p = d + '/race-results.yml'
            if os.path.exists(p):
                for x in yaml.safe_load(open(p)) or []:
                    nm[(rr, str(x['driverNumber']))] = x['driverId']
        Lr = L[L.kind == 'R'].copy(); Lr['driver'] = [nm.get((r, n)) for r, n in zip(Lr['round'], Lr.num)]
        Lr = Lr[Lr.driver.notna()]
        carv = dict(zip(CR.team, CR.car))
        D = racecraft.build(Rn, ex, Y, Lr, carv)
        if len(D):
            RC, _ = racecraft.fit(D, lam=P['rc_lam'], beta=P['rc_beta'])

    # ---- results-based columns
    X = Rall[Rall.kind == 'R'].copy()
    X['gridn'] = num(X.grid)
    started = X[~X.reason.isin(['Did not start', 'Withdrew', 'Did not qualify'])]
    starts = started.groupby('driver').size()
    team_main = started.groupby(['driver', 'team']).size().reset_index().sort_values(0).groupby('driver').tail(1)
    team_main = dict(zip(team_main.driver, team_main.team.map(cn)))
    fin = X[X.pos.notna()]
    mech = X[X.pos.isna() & X.reason.notna() & ~X.reason.isin(list(wholefield.DRIVER_ERR))]
    bf = fin.groupby('driver').pos.mean()
    bg = started[started.gridn > 0].groupby('driver').gridn.mean()
    wins = fin[fin.pos == 1].groupby('driver').size(); pods = fin[fin.pos <= 3].groupby('driver').size()
    poles = started[started.gridn == 1].groupby('driver').size()
    st = {}
    lastr = sorted(glob.glob(f'{F1DB}/seasons/{Y}/races/*'))
    for d in reversed(lastr):
        p = d + '/driver-standings.yml'
        if os.path.exists(p):
            st = {x['driverId']: x.get('positionNumber', x.get('position')) for x in yaml.safe_load(open(p))}
            break

    drivers = sorted(set(starts.index) | set(one.driver))
    rows = []
    for d in drivers:
        def g(df, col):
            if df is None:
                return ''
            v = df.loc[df.driver == d, col]
            return '' if v.empty else v.iloc[0]
        b = born.get(d, '')
        age = Y - int(b[:4]) if b[:4].isdigit() else ''
        tm = team_main.get(d, '')
        mates = [x for x in started[(started.team.map(cn) == tm)].driver.unique() if x != d]
        island = 1 if (d not in dp and all(m not in dp for m in mates)) else 0
        rows.append(dict(A=Y, B=dn.get(d, d), C=tm, D=int(starts.get(d, 0)), K=d, L=st.get(d, ''),
                         M=g(one, 'M'), N=g(one, 'N'), O=g(rp, 'O'), P=g(rp, 'P'), Q=island, R=age,
                         AK=g(HR, 'rating'), AL=g(HQ, 'rating'), AM=g(WF, 'rating'), AN=g(WF, 'races'),
                         BE=g(GR, 'rating'), BF=round(bf.get(d, np.nan), 1) if d in bf else '',
                         BG=round(bg.get(d, np.nan), 1) if d in bg else '', BH=int(wins.get(d, 0)),
                         BI=int(pods.get(d, 0)), BJ=int(poles.get(d, 0)), DF=g(RC, 'racecraft')))
    out = pd.DataFrame(rows)
    for c in ['N', 'P']:
        out[c] = num(out[c]).round(3)
    for c in ['AK', 'AL', 'AM', 'BE']:
        out[c] = num(out[c]).round(3)
    out['DF'] = num(out['DF']).round(4)
    out = out[out.D > 0].sort_values('AM', ascending=False)
    out.to_csv(f'{out_dir}/season_rows.csv', index=False)
    pd.DataFrame([dict(AD=Y, AE=round(sdq, 4), AF=round(sdr, 4) if not np.isnan(sdr) else '')]).to_csv(f'{out_dir}/spread.csv', index=False)
    CR = CR.assign(car=CR.car * P['wf_car_scale'])
    C = CR.merge(CQ, on='team', how='outer', suffixes=('', 'q'))
    C['season'] = Y
    C[['team', 'season', 'car', 'carq']].round(4).sort_values('team').to_csv(f'{out_dir}/cars.csv', index=False)
    QPy = QP[QP.season == Y].copy()
    QPy['Team'] = [tname(c) for c in QPy.car]
    NAMES = {'australia': 'Australia', 'china': 'China', 'japan': 'Japan', 'miami': 'Miami', 'canada': 'Canada',
             'monaco': 'Monaco', 'barcelona-catalunya': 'Barcelona', 'austria': 'Austria', 'great-britain': 'Great Britain',
             'belgium': 'Belgium', 'hungary': 'Hungary', 'netherlands': 'Netherlands', 'italy': 'Italy', 'spain': 'Spain',
             'azerbaijan': 'Azerbaijan', 'bahrain': 'Bahrain', 'singapore': 'Singapore', 'united-states': 'United States',
             'mexico': 'Mexico', 'sao-paulo': 'Sao Paulo', 'las-vegas': 'Las Vegas', 'qatar': 'Qatar', 'abu-dhabi': 'Abu Dhabi',
             'saudi-arabia': 'Saudi Arabia', 'emilia-romagna': 'Emilia-Romagna', 'portugal': 'Portugal', 'turkey': 'Turkey'}
    ev = {r: NAMES.get(g, g.replace('-', ' ').title()) for r, g in zip(races['round'], races.gp)}
    QPy[['season', 'round']].assign(Event=QPy['round'].map(ev), Session=QPy.session, Team=QPy.Team, A=QPy.a, B=QPy.b,
                                    Segment=QPy.seg.str.upper(), TA=QPy.ta.round(3), TB=QPy.tb.round(3)).to_csv(f'{out_dir}/pairs.csv', index=False)
    # ---- Head-to-Head rows (A:H and J:N; I is a formula)
    import statistics
    hq = QP[QP.season == Y]
    rows_h = []
    keys = set(zip(hq.a, hq.b)) | (set(zip(RP.a, RP.b)) if rp is not None else set())
    for a, b in sorted(keys):
        q = hq[(hq.a == a) & (hq.b == b)]
        r = RP[(RP.a == a) & (RP.b == b)] if rp is not None else pd.DataFrame(columns=['gap'])
        if len(q) + 0 < 3 and len(r) < 3:
            continue
        qg = 100 * (q.ta / q.tb - 1)
        car = q.car.iloc[0] if len(q) else ''
        team = tname(car)
        qa = int((q.ta < q.tb).sum()); qb = int((q.tb < q.ta).sum())
        ra = int((r.gap < 0).sum()); rb = int((r.gap > 0).sum())
        qm = round(float(statistics.median(qg)), 3) if len(q) else ''
        rm = round(float(r.gap.median()), 3) if len(r) else ''
        score = (-(qm if qm != '' else 0) * 0.5 - (rm if rm != '' else 0) * 0.5)
        edge = dn.get(a, a) if score > 0 else dn.get(b, b)
        rows_h.append([Y, team, dn.get(a, a), dn.get(b, b), len(q), qa, qb, qm, '', len(r), ra, rb, rm, edge])
    pd.DataFrame(rows_h, columns=['Season', 'Team', 'Driver A', 'Driver B', 'Quali sessions', 'A ahead (quali)',
                                  'B ahead (quali)', 'Quali gap (%)', 'I (formula)', 'Races compared', 'A ahead (race)',
                                  'B ahead (race)', 'Race gap (%)', 'Edge']).to_csv(f'{out_dir}/h2h.csv', index=False)
    rep.append(f'rows {len(out)}, quali spread {sdq:.4f}, race spread {sdr:.4f}')
    open(f'{out_dir}/report.txt', 'w').write('\n'.join(rep) + '\n')
    print('\n'.join(rep))
    return out


if __name__ == '__main__':
    Y = int(sys.argv[1])
    frozen = sys.argv[2] if len(sys.argv) > 2 else f'{HERE}/target/season_data.csv'
    laps_root = sys.argv[3] if len(sys.argv) > 3 else f'/home/claude/ti{Y}'
    main(Y, frozen, laps_root)
