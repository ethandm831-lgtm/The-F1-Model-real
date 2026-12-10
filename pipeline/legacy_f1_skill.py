#!/usr/bin/env python3
"""
F1 driver skill model, v1: one-lap pace.

Idea
----
Two drivers in the same car in the same session are the closest thing F1 has
to a controlled experiment. For every qualifying session we compare team-mates
in the last segment (Q1/Q2/Q3) they BOTH set a time in, so track evolution
can't favour the one who went through. The car cancels out of that gap.

    gap = 100 * ln(time_A / time_B)        (percent, positive = A slower)

Every gap becomes one equation:

    gap = skill[A, season] - skill[B, season] + noise

Drivers who change teams chain everyone together, so solving all the
equations at once puts the whole grid on one scale. Skill is allowed to drift
season to season (penalised random walk), which handles rookies, peaks and
decline without hard-coding an age curve.

Adaptability toggle
-------------------
--adapt is a number from 0 to 1.

  0  = adaptability is NOT a skill. Sessions where a driver was outside the
       car's operating window don't count against them. "Window" sessions are
       (a) ones you flag as kind=window in the exclusions file, and
       (b) ones the model finds where a team-mate gap is far outside what the
           two drivers' ratings predict (statistical trim, --trim-k).
       Result: a CEILING rating. How fast is he when the car works for him?

  1  = adaptability IS a skill. Every clean session counts at full weight.
       Result: an AVERAGE rating. How fast is he across whatever car he got?

  in between = those window sessions count at that weight.

Hardware failures (kind=hardware) are thrown out at every setting. A dead ERS
says nothing about the driver whichever way you lean.

The output always shows both ends plus "adapt_cost": how much a driver's
rating drops when his out-of-window sessions are counted. Big number =
narrow comfort zone.

Usage
-----
  pip install fastf1 numpy pandas
  python f1_skill.py fetch --seasons 2018-2026 --out pairs.csv
  python f1_skill.py rate  --pairs pairs.csv --exclusions exclusions.csv --adapt 0
  python f1_skill.py rate  --pairs pairs.csv --exclusions exclusions.csv --adapt 1 --season 2026
  python f1_skill.py demo        # synthetic data with a known answer

Ratings are in tenths of a second per 90-second lap, relative to the average
driver in the data. NEGATIVE = FASTER.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

TENTHS_PER_PCT = 9.0          # 1% of a 90 s lap = 0.9 s = 9 tenths
DEFAULT_GAP_CAP = 2.5         # % ; bigger gaps are crashes/failures, not pace


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def _parse_seasons(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _pairs_from_results(res: pd.DataFrame, season: int, rnd: int,
                        event: str, session: str) -> list[dict]:
    rows = []
    res = res.copy()
    res = res[res["Abbreviation"].notna() & res["TeamName"].notna()]
    for team, grp in res.groupby("TeamName"):
        if len(grp) != 2:
            continue                         # stand-ins mid-session etc.
        a, b = grp.iloc[0], grp.iloc[1]
        seg_used = None
        for seg in ("Q3", "Q2", "Q1"):       # last segment both set a time in
            ta, tb = a.get(seg), b.get(seg)
            if pd.notna(ta) and pd.notna(tb):
                seg_used = seg
                break
        if seg_used is None:
            continue
        ta = a[seg_used].total_seconds()
        tb = b[seg_used].total_seconds()
        if ta <= 0 or tb <= 0:
            continue
        rows.append(dict(
            season=season, round=rnd, event=event, session=session,
            team=team, driver_a=a["Abbreviation"], driver_b=b["Abbreviation"],
            segment=seg_used, time_a=ta, time_b=tb,
            gap_pct=100.0 * math.log(ta / tb),
        ))
    return rows


def fetch(seasons: list[int], out: str, cache: str, sprint: bool) -> None:
    import fastf1
    fastf1.Cache.enable_cache(cache)
    rows: list[dict] = []
    for season in seasons:
        sched = fastf1.get_event_schedule(season, include_testing=False)
        today = pd.Timestamp.now(tz=None).normalize()
        for _, ev in sched.iterrows():
            if pd.Timestamp(ev["EventDate"]).tz_localize(None) > today:
                continue
            rnd, name = int(ev["RoundNumber"]), ev["EventName"]
            idents = ["Q"]
            if sprint and "sprint" in str(ev.get("EventFormat", "")):
                idents.append("SQ" if season >= 2024 else "SS")
            for ident in idents:
                try:
                    s = fastf1.get_session(season, rnd, ident)
                    s.load(laps=False, telemetry=False, weather=False,
                           messages=False)
                    got = _pairs_from_results(s.results, season, rnd, name,
                                              "Q" if ident == "Q" else "SQ")
                    rows.extend(got)
                    print(f"{season} R{rnd:02d} {ident:<2} {name}: "
                          f"{len(got)} pairs", file=sys.stderr)
                except Exception as e:      # missing session, no data yet
                    print(f"{season} R{rnd:02d} {ident}: skipped ({e})",
                          file=sys.stderr)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} team-mate pairs to {out}", file=sys.stderr)


# ----------------------------------------------------------------------------
# Exclusions
# ----------------------------------------------------------------------------
# CSV columns: season,round,session,driver,kind,note
#   session : Q, SQ, or * for both
#   kind    : hardware  -> always excluded (dead ERS, damage, failure)
#             window    -> car-driver fit problem (setup out of window,
#                          deployment shortfall that wasn't a fault).
#                          Weighted by --adapt.

def apply_exclusions(pairs: pd.DataFrame, excl: pd.DataFrame | None,
                     gap_cap: float) -> pd.DataFrame:
    p = pairs.copy()
    p["hardware"] = False
    p["window_flag"] = False
    p["capped"] = p["gap_pct"].abs() > gap_cap
    if excl is None or excl.empty:
        return p
    excl = excl.copy()
    excl["session"] = excl["session"].fillna("*").astype(str)
    excl["kind"] = excl["kind"].str.strip().str.lower()
    for _, e in excl.iterrows():
        m = (p["season"] == int(e["season"])) & (p["round"] == int(e["round"]))
        if e["session"] != "*":
            m &= p["session"] == e["session"]
        m &= (p["driver_a"] == e["driver"]) | (p["driver_b"] == e["driver"])
        if e["kind"] == "hardware":
            p.loc[m, "hardware"] = True
        elif e["kind"] == "window":
            p.loc[m, "window_flag"] = True
    return p


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

@dataclass
class Fit:
    ratings: pd.DataFrame          # driver, season, skill_pct, n
    weights: np.ndarray            # final per-pair weights
    trimmed: np.ndarray            # pairs the statistical trim flagged


def _index(p: pd.DataFrame):
    keys = sorted(set(zip(p.driver_a, p.season)) | set(zip(p.driver_b, p.season)))
    idx = {k: i for i, k in enumerate(keys)}
    return keys, idx


def _solve(p: pd.DataFrame, w: np.ndarray, keys, idx,
           lam_level: float, lam_smooth: float) -> np.ndarray:
    n = len(keys)
    ia = np.array([idx[(d, s)] for d, s in zip(p.driver_a, p.season)])
    ib = np.array([idx[(d, s)] for d, s in zip(p.driver_b, p.season)])
    y = p["gap_pct"].to_numpy()

    H = np.zeros((n, n))
    g = np.zeros(n)
    np.add.at(H, (ia, ia), w)
    np.add.at(H, (ib, ib), w)
    np.add.at(H, (ia, ib), -w)
    np.add.at(H, (ib, ia), -w)
    np.add.at(g, ia, w * y)
    np.add.at(g, ib, -w * y)

    H[np.diag_indices(n)] += lam_level         # weak pull to 0: identifies scale
    by_driver: dict[str, list[tuple[int, int]]] = {}
    for (d, s), i in idx.items():
        by_driver.setdefault(d, []).append((s, i))
    for d, lst in by_driver.items():           # season-to-season smoothness
        lst.sort()
        for (s0, i0), (s1, i1) in zip(lst, lst[1:]):
            lam = lam_smooth / (s1 - s0)       # gap years: allow more change
            H[i0, i0] += lam; H[i1, i1] += lam
            H[i0, i1] -= lam; H[i1, i0] -= lam
    return np.linalg.solve(H, g)


def fit(pairs: pd.DataFrame, adapt: float, trim_k: float = 2.0,
        lam_level: float = 0.5, lam_smooth: float = 20.0,
        iters: int = 4) -> Fit:
    p = pairs.reset_index(drop=True)
    keys, idx = _index(p)

    base = np.ones(len(p))
    base[p["hardware"].to_numpy() | p["capped"].to_numpy()] = 0.0
    base[p["window_flag"].to_numpy() & (base > 0)] = adapt

    w = base.copy()
    trimmed = np.zeros(len(p), dtype=bool)
    theta = _solve(p, w, keys, idx, lam_level, lam_smooth)

    if adapt < 1.0 and trim_k > 0:
        ia = np.array([idx[(d, s)] for d, s in zip(p.driver_a, p.season)])
        ib = np.array([idx[(d, s)] for d, s in zip(p.driver_b, p.season)])
        y = p["gap_pct"].to_numpy()
        for _ in range(iters):
            r = y - (theta[ia] - theta[ib])
            live = base > 0
            scale = 1.4826 * np.median(np.abs(r[live] - np.median(r[live])))
            trimmed = live & (np.abs(r) > trim_k * scale) & ~p["window_flag"].to_numpy()
            w = base.copy()
            w[trimmed] = adapt
            theta = _solve(p, w, keys, idx, lam_level, lam_smooth)

    counts: dict[tuple, float] = {}
    for (a, b, s), wi in zip(zip(p.driver_a, p.driver_b, p.season), w):
        counts[(a, s)] = counts.get((a, s), 0) + wi
        counts[(b, s)] = counts.get((b, s), 0) + wi
    r = pd.DataFrame({
        "driver": [k[0] for k in keys],
        "season": [k[1] for k in keys],
        "skill_pct": theta,
        "n": [counts.get(k, 0) for k in keys],
    })
    # anchor: session-weighted average driver = 0
    r["skill_pct"] -= np.average(r["skill_pct"], weights=r["n"].clip(lower=1e-9))
    return Fit(r, w, trimmed)


def components(pairs: pd.DataFrame) -> list[set[str]]:
    """Drivers connected through team-mate links (any season)."""
    parent: dict[str, str] = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in zip(pairs.driver_a, pairs.driver_b):
        parent[find(a)] = find(b)
    groups: dict[str, set[str]] = {}
    for d in parent:
        groups.setdefault(find(d), set()).add(d)
    return sorted(groups.values(), key=len, reverse=True)


def bootstrap(pairs: pd.DataFrame, adapt: float, n: int, seed: int,
              **kw) -> pd.DataFrame:
    """Resample whole events so a weird weekend can't dominate."""
    rng = np.random.default_rng(seed)
    events = pairs[["season", "round"]].drop_duplicates().to_numpy()
    draws = []
    for _ in range(n):
        pick = events[rng.integers(0, len(events), len(events))]
        parts = [pairs[(pairs.season == s) & (pairs["round"] == r)]
                 for s, r in pick]
        f = fit(pd.concat(parts), adapt, **kw).ratings
        draws.append(f.set_index(["driver", "season"])["skill_pct"])
    return pd.concat(draws, axis=1).std(axis=1).rename("se_pct").reset_index()


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

def rate(pairs: pd.DataFrame, adapt: float, season: int | None,
         min_n: float, boot: int, trim_k: float, smooth: float) -> pd.DataFrame:
    kw = dict(trim_k=trim_k, lam_smooth=smooth)
    lo = fit(pairs, 0.0, **kw).ratings.rename(columns={"skill_pct": "ceiling", "n": "n_clean"})
    hi = fit(pairs, 1.0, **kw).ratings.rename(columns={"skill_pct": "average", "n": "n_all"})
    cur = fit(pairs, adapt, **kw).ratings.rename(columns={"skill_pct": "rating"})
    t = cur.merge(lo, on=["driver", "season"]).merge(hi, on=["driver", "season"])
    t["adapt_cost"] = t["average"] - t["ceiling"]
    if boot:
        se = bootstrap(pairs, adapt, boot, 7, **kw)
        t = t.merge(se, on=["driver", "season"], how="left")
    if season is not None:
        t = t[t.season == season]
    t = t[t["n_all"] >= min_n]
    for c in ["rating", "ceiling", "average", "adapt_cost"] + (["se_pct"] if boot else []):
        t[c] = t[c] * TENTHS_PER_PCT
    t = t.sort_values("rating").reset_index(drop=True)
    t.index += 1
    return t


def print_table(t: pd.DataFrame, adapt: float) -> None:
    print(f"\nadapt = {adapt}   (tenths per 90 s lap vs average driver, negative = faster)\n")
    cols = ["driver", "season", "rating", "ceiling", "average", "adapt_cost", "n_all"]
    if "se_pct" in t:
        cols.insert(3, "se_pct")
    show = t[cols].rename(columns={"se_pct": "+/-", "n_all": "sessions"})
    print(show.to_string(float_format=lambda x: f"{x:+.2f}"))


# ----------------------------------------------------------------------------
# Synthetic demo: the 2026 Mercedes problem with a known right answer
# ----------------------------------------------------------------------------

def make_synthetic(seed: int = 1):
    """
    3 seasons, 11 teams, team-mate swaps between seasons for chaining.
    Two drivers share a car in every season:
      WIN : true in-window pace = ADP. Narrow window: out of it in 35% of
            sessions (+0.35% slower). 14 hardware failures in season 3.
      ADP : same raw pace, adapts, so rarely out of window (5%).
            3 hardware failures in season 3.
    Everyone else: random skill, 5-10% chance of a window session.
    Failures and flagged windows go into an exclusions table, but only SOME
    window sessions are flagged, like real life.
    """
    rng = np.random.default_rng(seed)
    others = [f"D{i:02d}" for i in range(1, 24)]
    true = {d: rng.normal(0, 0.25) for d in others}
    true["WIN"] = true["ADP"] = -0.20
    win_rate = {d: rng.uniform(0.05, 0.10) for d in others}
    win_rate["WIN"], win_rate["ADP"] = 0.35, 0.05
    noise = 0.12

    rows, excl = [], []
    pool = others[:]
    for season in (2024, 2025, 2026):
        rng.shuffle(pool)
        seats = [("WIN", "ADP")] + [(pool[2*i], pool[2*i+1]) for i in range(10)]
        fail_rounds = {}
        if season == 2026:
            fail_rounds["WIN"] = set(rng.choice(range(1, 21), 14, replace=False))
            fail_rounds["ADP"] = set(rng.choice(range(1, 21), 3, replace=False))
        for rnd in range(1, 21):
            for t, (a, b) in enumerate(seats):
                pa = true[a] + rng.normal(0, noise)
                pb = true[b] + rng.normal(0, noise)
                for d, ref in ((a, "a"), (b, "b")):
                    if rng.random() < win_rate[d]:
                        loss = rng.uniform(0.2, 0.5)
                        if ref == "a": pa += loss
                        else: pb += loss
                        if rng.random() < 0.3:      # only some get flagged
                            excl.append((season, rnd, "Q", d, "window", "setup"))
                    if rnd in fail_rounds.get(d, ()):
                        loss = rng.uniform(0.3, 1.2)
                        if ref == "a": pa += loss
                        else: pb += loss
                        excl.append((season, rnd, "Q", d, "hardware", "ERS"))
                rows.append(dict(season=season, round=rnd, event=f"R{rnd}",
                                 session="Q", team=f"T{t}", driver_a=a,
                                 driver_b=b, segment="Q3", time_a=np.nan,
                                 time_b=np.nan, gap_pct=pa - pb))
    pairs = pd.DataFrame(rows)
    ex = pd.DataFrame(excl, columns=["season", "round", "session", "driver", "kind", "note"])
    return pairs, ex, true


def demo() -> None:
    pairs, ex, true = make_synthetic()
    p = apply_exclusions(pairs, ex, DEFAULT_GAP_CAP)
    raw = pairs[pairs.season == 2026]
    g = raw["gap_pct"][raw.driver_a == "WIN"].mean() * TENTHS_PER_PCT
    print("SYNTHETIC DEMO. WIN and ADP have IDENTICAL true in-window pace.")
    print(f"Naive 2026 average gap, no exclusions: WIN {g:+.2f} tenths slower than ADP")
    for a in (0.0, 1.0):
        t = rate(p, a, 2026, 5, 0, 2.0, 20.0)
        print_table(t[t.driver.isin(["WIN", "ADP"])], a)
    hw_off = p.copy(); hw_off["hardware"] = False
    t = rate(hw_off, 1.0, 2026, 5, 0, 2.0, 20.0)
    w = t.set_index("driver").loc[["WIN", "ADP"], "rating"]
    print(f"\nFor contrast, if hardware failures were NOT excluded (adapt=1): "
          f"WIN {w['WIN'] - w['ADP']:+.2f} tenths vs ADP")

    full = rate(p, 0.0, 2026, 5, 0, 2.0, 20.0).set_index("driver")
    est = full["ceiling"] / TENTHS_PER_PCT
    tr = pd.Series({d: true[d] for d in est.index})
    tr -= tr.mean(); est -= est.mean()
    print(f"\nWhole grid, ceiling vs true pace: correlation "
          f"{np.corrcoef(est, tr)[0, 1]:.3f}, typical error "
          f"{np.mean(np.abs(est - tr)) * TENTHS_PER_PCT:.2f} tenths")


# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download qualifying results via FastF1")
    f.add_argument("--seasons", default="2018-2026")
    f.add_argument("--out", default="pairs.csv")
    f.add_argument("--cache", default="f1_cache")
    f.add_argument("--no-sprint", action="store_true")

    r = sub.add_parser("rate", help="fit the model and print ratings")
    r.add_argument("--pairs", default="pairs.csv")
    r.add_argument("--exclusions", default=None)
    r.add_argument("--adapt", type=float, default=0.0,
                   help="0 = adaptability not a skill, 1 = fully a skill")
    r.add_argument("--season", type=int, default=None)
    r.add_argument("--min-sessions", type=float, default=8)
    r.add_argument("--boot", type=int, default=0,
                   help="bootstrap resamples for error bars (try 200)")
    r.add_argument("--trim-k", type=float, default=2.0,
                   help="statistical window detection; 0 = only use your flags")
    r.add_argument("--smooth", type=float, default=20.0,
                   help="how much skill may change season to season (higher = less)")
    r.add_argument("--gap-cap", type=float, default=DEFAULT_GAP_CAP)
    r.add_argument("--csv", default=None, help="also write the table here")

    sub.add_parser("demo", help="run on synthetic data with a known answer")

    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(_parse_seasons(a.seasons), a.out, a.cache, not a.no_sprint)
    elif a.cmd == "rate":
        pairs = pd.read_csv(a.pairs)
        ex = pd.read_csv(a.exclusions) if a.exclusions else None
        p = apply_exclusions(pairs, ex, a.gap_cap)
        comps = components(p)
        if len(comps) > 1:
            print(f"warning: {len(comps)} disconnected driver groups; ratings "
                  f"only comparable within a group. Smaller groups: "
                  f"{[sorted(c) for c in comps[1:]]}", file=sys.stderr)
        t = rate(p, max(0.0, min(1.0, a.adapt)), a.season, a.min_sessions,
                 a.boot, a.trim_k, a.smooth)
        print_table(t, a.adapt)
        if a.csv:
            t.to_csv(a.csv)
    else:
        demo()


if __name__ == "__main__":
    main()
