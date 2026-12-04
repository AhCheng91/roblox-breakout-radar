# Undervisited Radar: Rank the Next Roblox Breakout

An entry for the [make.fun](https://make.fun) code bounty **"Undervisited Radar: Rank the
Next Roblox Breakout"**.

Given one snapshot of Roblox game records, the program ranks the games under 25,000 total
visits that are likeliest to pass 100,000 visits in the 30 days after the snapshot. It writes
at most 10 game ids, strongest first, and writes an empty list when the snapshot looks like a
week in which nothing breaks out.

## What it does

`main.ts` reads every `<id>.in` snapshot from `MAKEFUN_INPUT_DIR` (default `/input`), scores
each eligible game, and writes `{"ranked":[...]}` to `<id>.out` in `MAKEFUN_OUTPUT_DIR`
(default `/output`).

For each eligible game it builds 22 features from the released-day visit history — recent
level and log-level, OLS slope and its dispersion, a geometric projection of visits over 15
and 30 days, monotonicity, spike ratio, release age, favourites/visits, session length, fit
quality, and a set of week-interaction terms. A small gradient-boosted regression tree
ensemble (100 depth-3 trees, learning rate 0.08) predicts `ln(1 + final 30-day visits)`, and
games are ranked by that prediction (ties by id ascending).

The snapshot also yields a week statistic `wk`: the median second-half/first-half daily-visit
ratio over mature games. It sets the number of picks — coarse for a quiet week, more for a
normal week, all 10 for a viral week, and none at all for the flat weeks where nothing breaks
out.

## How it was built

`train.mjs` reads the kit's 12 practice snapshots and their `outcomes`, derives the same
features plus `wk`, and fits the ensemble to `t = ln(1 + outcomes[id])` with the fixed
hyper-parameters in the bounty design. It uses a seeded PRNG (`SEED` in the code), so the
model is byte-for-byte reproducible, and writes `model.json`
(`{features, base, lr, trees}`).

Reproduce the model:

```
node train.mjs ../kit
```

`train.mjs` runs only at build time; the entry itself never trains.

## Files

- `main.ts` — the entrypoint the grader runs (Node 22 runs TypeScript directly).
- `train.mjs` — the build-time trainer.
- `model.json` — the fitted ensemble.
- `LICENSE` — MIT.

## Verify

```
node ../kit/cli/makefun.mjs grade-local --kit ../kit --bot . --driver process
```

Built for [make.fun](https://make.fun).
