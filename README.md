# Undervisited Radar — Rank the Next Roblox Breakout

![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/BGBug22/undervisited-radar-entry/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/BGBug22/undervisited-radar-entry/reward.svg)

A forecaster for the make.fun bounty
**"Undervisited Radar: Rank the Next Roblox Breakout"**.
Given one snapshot of small Roblox-style games, it ranks the eligible games
(under 25,000 visits) most likely to pass 100,000 visits within 30 days.

## How it works

- **Week gate (aggregates only).** The log-slope of daily totals of
  established games (25,000+ visits) and of all games separates weeks
  where nothing breaks out from the rest; such a week gets an empty list.
- **Gradient boosting.** Each eligible game younger than 91 days is scored
  by a 300-round, depth-3 gradient-boosted tree model (logistic loss,
  learning rate 0.05) over 21 features: visit/favourite/session levels,
  growth ratios, log-linear slopes (whole window, post-release, last 7
  days), 3-day momentum, spike and pace features. See `train.py`.
- **Adaptive list length.** Picks are added while the expected DCG score
  keeps rising, given an estimate of the week's breakout count (summed
  model probabilities, with a viral-week floor of 10). At most 10 picks.

## Files

- `main.py` — the entrypoint (stdlib only, no network, deterministic).
  Reads `/input/<id>.in`, writes `/output/<id>.out`; with two arguments it
  reads one input file and writes one output file.
- `train.py` — trains the model from the kit's 12 practice snapshots and
  writes `weights.json` (numpy, training only).
- `weights.json` — the fitted 300-tree model.
- `LICENSE` — MIT.

## Local validation (official checker, bar 0.4; ex1 bar 1.0)

- In-sample, 13 cases: mean **0.962**, 13/13 pass.
- Leave-one-snapshot-out, 12 folds: mean **0.652**, 11/12 pass
  (p01 scores 0 — its two breakouts finished just above 100k and are the
  "flat then rising" type the rules say no snapshot can predict).
- Deterministic (two runs byte-identical); slowest case 0.11 s of the
  2 s cap; no network use.
