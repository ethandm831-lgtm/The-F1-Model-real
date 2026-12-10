"""Load F1DB into flat tables (cached as parquet-free CSVs).

results.csv : one row per driver per session (Q, SQ, R, SR) with times, positions, grid, laps, retirement reason
races.csv   : one row per race (season, round, gp id, circuit, date)
"""
import glob, os, sys, yaml
import pandas as pd

F1DB = os.environ.get('F1DB', '/home/claude/f1db/src/data')
OUT = os.path.dirname(os.path.abspath(__file__))


def secs(s):
    if s is None or s == '':
        return None
    s = str(s).strip()
    try:
        parts = s.split(':')
        v = 0.0
        for p in parts:
            v = v * 60 + float(p)
        return v
    except ValueError:
        return None


def load(first=1950, last=2100):
    rows, races = [], []
    for sd in sorted(glob.glob(f'{F1DB}/seasons/*')):
        s = int(os.path.basename(sd))
        if s < first or s > last:
            continue
        for d in sorted(glob.glob(sd + '/races/*')):
            r = yaml.safe_load(open(d + '/race.yml'))
            if not os.path.exists(d + '/race-results.yml'):
                continue
            races.append(dict(season=s, round=r['round'], gp=r['grandPrixId'], circuit=r['circuitId'],
                              date=str(r['date']), laps=r.get('laps')))
            files = [('Q', 'qualifying-results.yml'), ('SQ', 'sprint-qualifying-results.yml'),
                     ('R', 'race-results.yml'), ('SR', 'sprint-race-results.yml')]
            for kind, fn in files:
                p = f'{d}/{fn}'
                if not os.path.exists(p):
                    continue
                for x in yaml.safe_load(open(p)) or []:
                    rows.append(dict(
                        season=s, round=r['round'], kind=kind, driver=x['driverId'], team=x['constructorId'],
                        engine=x.get('engineManufacturerId'), pos=x.get('positionNumber', x.get('position')),
                        order=x.get('positionDisplayOrder'), q1=secs(x.get('q1')), q2=secs(x.get('q2')),
                        q3=secs(x.get('q3')), time=secs(x.get('time')), laps=x.get('laps'),
                        grid=x.get('gridPosition'), reason=x.get('reasonRetired'), pts=x.get('points'),
                        shared=x.get('sharedCar')))
    R = pd.DataFrame(rows)
    if R.empty:
        return pd.DataFrame(races), R
    R['pos'] = pd.to_numeric(R['pos'], errors='coerce')
    return pd.DataFrame(races), R


if __name__ == '__main__':
    races, R = load()
    races.to_csv(f'{OUT}/races.csv', index=False)
    R.to_csv(f'{OUT}/results.csv', index=False)
    print(len(races), 'races', len(R), 'rows', R.season.min(), R.season.max())
