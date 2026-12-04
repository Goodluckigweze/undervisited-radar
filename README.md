# Undervisited Radar

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun)
[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An offline forecaster that reads one snapshot of Roblox game records and
ranks the under-25,000-visit games most likely to pass 100,000 visits
within the next 30 days. Pure Python 3.13 standard library, deterministic,
no network.

## Run it

```sh
python3 main.py
```

The program reads the snapshot from `/input/<id>.in` (or from the path
given as the first argument) and writes `{"ranked": [...]}` to
`/output/<id>.out`: at most 10 eligible game ids, likeliest first, or an
empty list when the week looks dead.

## How it works

A logistic regression fitted on make.fun's 12 public practice snapshots
(68 breakouts among 2,325 eligible games). Per game it uses:

- **Trend-cleaned level** — the fitted value of a log-linear trend at the
  last day, so a one-day spike (a day far above its own trend) does not
  inflate the level. A spike flag separately penalises such games.
- **Growth slope** — log-linear slope over the 14 days, plus a 7-day
  slope and the last-day jump.
- **Staying power** — favourites share and average session length, which
  the practice data shows separate growers that keep growing from
  launches that fade.
- **Headroom** — how much daily growth the game still needs to reach
  100,000 visits from its current total.

A **week-level gate** reads the platform drift (last-half vs first-half
of all games' daily visits) and the median growth of established games
(25,000+ visits). When both are dead, the program outputs an empty list —
the only passing answer on a week where nothing breaks out. Picks are
included only when the model probability is at least 0.20, so quiet
weeks list 3–4 games and viral weeks list up to 10.

## Design notes

- Growth does **not** compound at the measured rate: on the practice
  set a 14-day slope of 0.12/day implies only ~0.05/day sustained, so
  the model estimates a probability rather than projecting a 30-day
  total at the raw slope.
- New launches (few days of history) are the hardest case: a steep
  early rise is often the launch spike itself, and 3–4 days of data
  cannot pin down a latent growth rate. The model leans on favourites
  share and session length for them, and still misses some.
- A few breakouts are flat at the snapshot and only start rising in the
  30 days after; nothing in the snapshot shows that, so the model does
  not chase them.
- The week gate is an **AND**, not an OR: the empty list is returned
  only when platform drift is below 1.07 *and* the median established
  slope is below −0.018. On all 12 practice weeks the AND gate scores
  identically to an OR gate (every dead week fails both signals, every
  breakout week passes at least one), so the OR version bought zero
  practice performance while doubling the false-empty surface on unseen
  weeks — one false empty costs a whole test. The AND gate keeps the
  same practice scores with a much smaller chance of wrongly emptying
  a live week.

## Practice results

Scored with make.fun's checker on all 13 public examples (bar 0.4,
ex1 bar 1.0): 12 of 13 pass. Scores: ex1 1.00, p01 0.30 (fail — a
quiet week whose two breakouts include a flat-at-snapshot launch),
p02 0.70, p03 0.64, p04 0.55, p05 0.80, p06 0.51, p07 0.72, p08 0.87,
p09 0.70, p10–p12 1.00 (empty lists on the no-breakout weeks).
Leave-one-week-out (a fairer generalisation estimate): 8.0/12 total,
11 of 12 weeks pass at 0.4.

---

Built for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". Play at [make.fun](https://make.fun) — referral code `j5snvn0z`.
