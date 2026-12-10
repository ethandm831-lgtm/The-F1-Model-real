# The F1 Model: in-season ratings update (rebuilt December 2026)

The original pipeline (f1_skill.py fits, wf.py, swap_build, laps26.py and friends) was lost when the
workspace was reset on Dec 9 2026. This folder is the rebuild, kept in the site repo (The-F1-Model-real) so it can't be lost again. Everything here is public on thef1model.com, so the sheet snapshot in target/ holds model inputs only: no career, peak or season scores.

## What it does

After each race weekend it refits the **current season only**. Every earlier season stays frozen at the
values already in the sheet (`target/season_data.csv` and `target/cars.csv` are a snapshot taken Dec 9 2026,
2026 season final). Each measure uses the driver's last rated season as its prior, so the new season
lands on the same scale as history.

| Sheet column | Measure | Module |
|---|---|---|
| Season Data M, N | quali sessions, one-lap era score (team-mate quali gaps) | `onelap.py`, `update_onelap.py` |
| Season Data O, P | races compared, race-pace era score (green-flag laps vs team-mate, TracingInsights) | `racepace.py` |
| Season Data AK | race head-to-head rating (log-odds) | `h2h.py` |
| Season Data AL | quali head-to-head rating (log-odds) | `h2h.py` |
| Season Data AM, AN | whole-field rating, races counted | `wholefield.py` |
| Season Data BE | grid-model qualifying rating | `wholefield.py` on qualifying order |
| Season Data DF | racecraft (finish vs pace, grid, car) | `racecraft.py` |
| Season Data A-D, K, L, Q, R, BF-BJ | season, name, team, starts, id, championship, island, age, results | `update.py` |
| Season Data AD/AE/AF (side table) | era spreads for the season | `update.py` -> `spread.csv` |
| Cars C, D | car strength, race and quali | `wholefield.py` |
| Pairs | current-season quali team-mate times | `update.py` -> `pairs.csv` |
| Head-to-Head (current-season rows) | A:H, J:N (I is a formula) | `update.py` -> `h2h.csv` |

### How close is it to the old pipeline?
Re-running 2026 from frozen 2025 values, against what the old pipeline produced:
whole-field 0.93-0.98 correlation by year, quali H2H 0.95, race H2H 0.96, one-lap 0.95, race pace 0.97,
grid model 0.98, racecraft 0.84; counts and results columns exact. The blended season input
correlates 0.94 with the old one for 2026. **So never re-run a finished season** (that would move its scores
a few points); only run the season in progress.

Settings that were tuned against the old values are in `P` at the top of `update.py`.

## Running it after a race weekend

```bash
# data
git clone --depth 1 https://github.com/f1db/f1db /home/claude/f1db            # or git pull
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/TracingInsights/2027 /home/claude/ti2027
cd /home/claude/ti2027 && git sparse-checkout init --no-cone && \
  git sparse-checkout set '*/Race/*/laptimes.json' '*/Sprint/*/laptimes.json' && git checkout
# exclusions: export the sheet's Exclusions tab to exclusions.csv first (columns season,round,session,driver,kind,note,key,fault,lap)
cd /home/claude/the-f1-model-real/pipeline && F1DB=/home/claude/f1db/src/data python3 update.py 2027 target/season_data.csv /home/claude/ti2027
```
F1DB usually has a race within a day or two. If it doesn't have the latest round yet, wait.

Outputs land in `out/2027/`.

## Pushing to the sheet (from a Claude session with the Google Sheets connector)

Sheet: F1 Driver Skill Ratings, ID `1_MvQHddV1rIV5X96jam2tLUPnexC4Gqv2bB-dI3T-o8`.

1. **First race of a new season only:**
   - Settings!B105 -> the new season (Ethan's call), '2027 Forecast'!E5 -> races in the calendar.
   - Season Data: insert one row per driver **inside** the data range (insert before the last row, 2881),
     never above row 2, so every `$2:$2881` range expands. Copy the per-row formulas from the old last row
     into the new rows: columns **F, AP, AT, AU, BA** (PASTE_FORMULA). Everything else is ARRAYFORMULA/MAP and fills itself.
   - Season Data side table AD:AF: add the new season's row under the last one (AD = season).
   - Cars: the blank rows 927-937 are inside the ranges; write team and season there.
   - Swap Params row 79 already holds 2027 (races 0, other values carried from 2026).
2. **Every race weekend:**
   - Season Data, rows of the current season (find them by column A): write from `season_rows.csv`
     columns A:D, K:R (L = championship, Q = island, R = age), AK:AN, BE:BJ, DF. Leave every other column alone.
     New drivers mid-season need a new row (same insert-and-copy rule as above).
   - Side table: the season's AE and AF from `spread.csv`.
   - Cars: C and D for the season from `cars.csv`.
   - Swap Params: B (races run) for the season.
   - Pairs: replace the current season's rows with `pairs.csv`.
   - Head-to-Head: the current season's rows, A:H and J:N from `h2h.csv` (keep column I, it's a formula).
   - Pred Calc BA:BE standings, and Data Sources dates.
3. Check: no #REF!/#ERROR!/#VALUE! on Season, Dashboard, Career Ratings, 2027 Forecast; season scores look sane.
4. Site: rebuild and publish (site repo `ethandm831-lgtm/The-F1-Model-real`).

## Not rebuilt yet
- Career Calc bootstrap plus-or-minus (career level, moves slowly; the old values stay).
- Equation Data A:I (only feeds The Equation explainer tab).
- Card Calc lap skills (wet, tyre, lap 1, defence, attack) and the site's race-by-race category scores
  (`build_scores.py` needs the battle model, which was lost).
- Race-weekend tabs for the 24-race 2027 calendar (Fantasy Calc, Fantasy Sim, Track Calc; `refresh.py` needs btlib).
