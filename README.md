<p align="center">
  <img src="docs/favicon.svg" width="60" alt="GL monogram" />
</p>
<h1 align="center">Gridlock</h1>

[![Site preview](.github/site-preview.png)](https://nironr.github.io/f1-predictor/)

Formula 1 race predictions, checked against what actually happened. Gridlock predicts finishing order, DNF risk, safety car and red flag likelihood, and tyre wear from pre-race information (grid, qualifying gaps, form, reliability, track history, weather), then simulates strategy and replays races with a live strategy assistant. Every model is tested walk-forward: each season is predicted by a model trained only on earlier seasons, and scored against a simple baseline. Built with [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/) and a static results page, and hosted on [GitHub Pages](https://pages.github.com/). View the [live site](https://nironr.github.io/f1-predictor/).

## Install & run

You'll need Python `3.12`. Clone the repo, create a virtual environment and install dependencies:

```bash
git clone https://github.com/NironR/f1-predictor.git
cd f1-predictor
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Fetch the data, re-fit every model and rebuild the results page (~3 min with cached data; the first full fetch takes ~1 h because of API rate limits):

```bash
python run_all.py
```

Serve the results page at [localhost](http://localhost:8765):

```bash
python -m http.server 8765 --directory docs
```

## Scripts

| Command | What it does |
| --- | --- |
| `python run_all.py` | Fetch new races, re-fit the models and rebuild the results page, in order |
| `python run_all.py --full` | The same, plus the strategy backtests (~1.5 h) |
| `python test_core.py` | Core logic checks: planner, tyre ages, safety car reactions, caching, no look-ahead |
| `python fetch.py` | Pull results, qualifying, laps, race control and weather into `data/races.csv` |
| `python model.py` | Finishing-order model vs grid order, to `data/predictions.csv` |
| `python risk.py` | DNF and safety car models, to `data/dnf_predictions.csv` and `data/sc_predictions.csv` |
| `python sc_laps.py` | Lap-level safety car risk, to `data/sc_lap_predictions.csv` |
| `python tyres.py` | Tyre wear per race, pre-race and in-race, to `data/tyre_deg.csv` and `data/tyre_shape.csv` |
| `python sim.py 2024 11` | Strategy report for one race: best 1/2/3-stop plans, Monte Carlo, safety car re-planning |
| `python sim.py backtest` | Recommended strategy vs what the top-10 cars did, 2021-2026 |
| `python sim.py pitcheck` | Fit the pit stop cost that best explains the places really lost |
| `python race_sim.py 2024 11` | Multi-car simulation: 1-stop vs 2-stop by expected finishing position |
| `python race_sim.py backtest` | The multi-car simulation against real stop counts (~40 min) |
| `python assist.py 2024 6 NOR 20` | Live strategy assistant: Miami 2024, Norris, after lap 20 |
| `python assist.py 2024 6 NOR replay` | The assistant's call every 5 laps vs what Norris actually did |
| `python assist.py check` | Score the assistant's pit windows and safety car calls against the teams' |
| `python assist.py tune` | Calibrate the assistant's wear scale (chosen on 2023, tested on 2024 on) |
| `python sc_calls.py` | Pit-or-stay under a safety car, learned from teams, vs baselines |
| `python build_site.py` | Rebuild `docs/data.js`, then prerender `docs/index.html` if Node is installed |

## Deployment

The results page is served by [GitHub Pages](https://pages.github.com/) from `docs/` on `main`:

- **After each race weekend** a GitHub Action (`.github/workflows/refresh.yml`, Monday and Tuesday 06:00 UTC) fetches the new race, re-fits the models, runs the core checks, rebuilds `docs/` and commits anything that changed.
- **Merging into `main`** republishes the site.

To run the refresh by hand instead, start the workflow from the Actions tab, or run it locally and commit the result:

```bash
python run_all.py
```

> `docs/data.js` is written by the scripts, and its floating-point output can differ slightly between platforms. Keep the version CI committed when merging, and re-run `node docs/prerender.mjs` after any change to `docs/render.js`.

## Project structure

```
fetch.py                    # Data: results, qualifying, laps, race control, weather -> data/races.csv
model.py                    # Finishing order vs grid order
risk.py                     # DNF and per-race safety car / red flag models
sc_laps.py                  # Lap-level safety car risk
tyres.py                    # Tyre wear per race, compound and team
sim.py                      # Single-car strategy: exact fastest plan, Monte Carlo, safety car re-planning
race_sim.py                 # Multi-car race simulation with overtaking and track position
assist.py                   # Live strategy assistant: replays a race from a chosen lap for a chosen driver
sc_calls.py                 # Pit-or-stay under a safety car, learned from teams
run_all.py                  # Runs the pipeline in order; test_core.py checks the core logic
build_site.py               # Writes docs/data.js from the model outputs
data/                       # Model inputs and outputs (CSV), metrics.json, logs; raw/ is the API cache
docs/                       # The results page, served by GitHub Pages
├── index.html              # The page, with each race prerendered into it
├── render.js               # HTML builders shared by the live page and the prerender
├── app.js                  # Season and race picking, hero video
├── prerender.mjs           # Fills the page's slots at build time, so it reads without JavaScript
├── data.js                 # Every race's predictions and results (generated)
├── assets/                 # Design system, motion, card backgrounds and effects
└── media/                  # Hero video loop and its poster
.github/workflows/          # The post-race refresh
```

## Credits & permissions

Race data comes from [Jolpica](https://github.com/jolpica/jolpica-f1) (Ergast-compatible results, qualifying and lap times), [OpenF1](https://openf1.org) (race control messages, 2023 on), the [Open-Meteo](https://open-meteo.com) historical archive (rain and temperature at the circuit) and [TracingInsights](https://github.com/TracingInsights) (every race lap since 2018 with tyre compound, tyre age, pit and track status, under the Apache-2.0 licence).

Gridlock is an unofficial project. Formula 1 and F1 are trademarks of Formula One Licensing B.V.; team names and other product names and logos are trademarks of their owners.

You're welcome to read the code and borrow parts of it for your own analysis. Please don't present the project or its findings as your own.

## FAQs

<details>
  <summary>How well do the models do?</summary>

  Across 2021-2026 (133 races), each against a simple baseline. Current headline numbers are in `data/metrics.json`, written by the scripts themselves; the figures here are from when each part was built.

  | Model | Baseline | Result |
  |---|---|---|
  | Finishing order | Grid order: Spearman 0.634, MAE 3.43 | Spearman 0.666, MAE 3.31 |
  | DNF probability | Average rate: Brier 0.120 | Brier 0.118, AUC 0.59 |
  | SC / red flag (per race, pre-race) | Average rate: Brier 0.248 | Brier 0.245, AUC 0.55 |
  | SC / red flag start (per lap, in-race) | Lap 1 vs rest: AUC 0.59 | AUC 0.79, Brier skill +6.9% |

  DNFs and safety cars turn out to be mostly unpredictable from pre-race information alone. In-race, per lap, they're much more predictable: lap 1 carries ~21% risk vs ~1% for a typical lap, and a retirement in the last two laps raises the next lap's risk about 10x.
</details>

<details>
  <summary>How are safety cars found before 2023?</summary>

  OpenF1's race control messages only start in 2023. Before that, safety cars and red flags are inferred from lap times: 2+ of the top 3 running 30%+ off their median pace. On 2023 races, where both sources exist, this agrees with OpenF1 95% of the time.
</details>

<details>
  <summary>How is tyre wear measured?</summary>

  Per race, on ~160k clean laps: `lap time = driver pace + fuel × lap + compound offset + wear × tyre age`. Pit stops reset tyre age but not race lap, which separates tyre wear from fuel burn-off. Weak priors keep races where the whole field pitted together (wet starts) from producing nonsense.

  - Fuel + track evolution: cars get ~0.057 s/lap faster through a race; wear ~0.04 s per lap of tyre age.
  - Wear isn't linear: tyres are slow for the first ~3 laps (warm-up), and softs/mediums fall off a cliff past ~30 laps (+0.1 to +0.5 s/lap); hards hold to ~40. This curve is fitted per season on earlier seasons only, so simulations of a test season never use it (the soft cliff past 40 laps only has enough data once every season is pooled).
  - Known non-walk-forward choices: a few constants were set looking at all seasons (pre-race wear uncertainty `PARAM_SD`, the safety car pit-loss ratio, which `sim.py pitcheck` re-checks) and the assistant's 3x wear scale was tuned on 2023 (its held-out numbers are 2024 on).
  - Pre-race, the track's own history predicts wear best but only ~5% better than the overall average; race-to-race variation is ~8x the measurement noise.
  - In-race, the race's own laps pin wear down: error 0.032 s/lap pre-race → 0.026 after 20 laps → 0.019 after 40.
  - Team-specific wear is real: after removing measurement noise, teams differ by ~±0.016 s per lap of tyre age (~7 s over a 30-lap stint), and it holds within a season (first vs second half correlation 0.42). But it doesn't carry from one race to the next (forecast correlation 0.19): how kind a car is to its tyres depends heavily on whether the track suits it. Pre-race it adds little; in-race it can be measured from the laps run so far.
</details>

<details>
  <summary>How does the strategy simulator work?</summary>

  **Single car, time only** (`sim.py`, work in progress). A dynamic programme finds the exact fastest plan (compounds + pit laps, 2+ dry compounds); a Monte Carlo tests plans against uncertain wear and random safety cars, including re-planning at each safety car ("pit now or stay out?").

  - Pit loss measured as gap lost vs cars that stayed out: ~22 s green, ~13.5 s under SC (~40% cheaper).
  - Race laps understate wear (drivers nurse tyres on long stints; that lost pace looks like driver pace), so wear is scaled up by a factor calibrated on teams' past choices: ~3x since 2023.
  - Honest result: picks the top-10 cars' stop count 47% of the time vs 54% for "what usually works at this track". Missing piece: track position (a stop can cost places you can't win back), which needs a multi-car simulation.

  **Multi-car** (`race_sim.py`). All 20 cars lap by lap, pace from Q1 times. A faster car has to pass the one ahead; pass chance depends on its pace advantage vs a per-track difficulty, calibrated so simulated on-track overtakes match the real count there (~4 a race at Monaco, ~57 at Las Vegas). Cars that can't pass sit in dirty air, so undercuts, traffic and track position emerge. A front-runner (P3) and a midfield car (P8) pick the plan with the better expected finishing position. Every car also re-plans at each safety car, and each chosen plan is replayed through the real race's safety cars to count the stops it would really have made.

  Stop count (1 vs 2+) matching the top-10 cars, 115 dry races 2021-2026:

  | Multi-car sim | ...replayed through real SCs | Time-only sim | Track history | Always 1-stop |
  |---|---|---|---|---|
  | 62% | 62% | 61% | 65% | 45% |

  It roughly ties track history overall: better in 2023 (70% vs 50%) when history from the pre-2022 cars was stale, worse in stable eras. Safety car reactions mostly move a planned stop to the cheap SC lap rather than add one, so they barely change stop counts. Not yet modelled: team-specific tyre wear and pace, and rivals choosing strategies in response to each other.
</details>

<details>
  <summary>What does the live strategy assistant do, and how good is it?</summary>

  `assist.py` replays a real race as if live, from a chosen lap, for a chosen driver:

  1. Race state from the timing data: order, gaps, compound, tyre age and stints for every car.
  2. Tyre wear re-estimated from this race's laps so far (field per compound, each team, each driver's pace), with the pre-race estimates as the prior.
  3. Pit window: expected finishing position for each lap of the next stop, from the multi-car simulation started from the real gaps (rivals re-plan with their own team's wear; random safety cars).
  4. "If a safety car came out now": pit or stay out.

  Miami 2024, Norris: after lap 27, leading on 27-lap-old mediums with no stop yet, it says a safety car now means pit (P2.0 vs P7.0 staying out). The safety car came on lap 28, he pitted and won. Verstappen, already stopped, gets "stay out", which is what he did.

  Checked against what teams actually did (`python assist.py check`, dry races 2023-2026 with exact OpenF1 safety car laps):

  | | Assistant | Baseline |
  |---|---|---|
  | Pit window: best lap within 3 laps of the real first stop (350 stops, asked 8 laps before) | 35% | pre-race plan 30% |
  | Pit window: median error | 5 laps | pre-race plan 6 laps |
  | Safety car calls: pit or stay out matches the team (334 car-SCs) | 57% | always pit 62%, "pit if no stop yet or tyres 15+ laps old" 64% |

  Calibrating its wear scale (`python assist.py tune`, 2023 decisions):

  | Wear scale | Pit window within 3 laps | Median timing bias | SC calls match team | Says pit / teams pitted |
  |---|---|---|---|---|
  | 1.5x | 26% | 7 laps late | 58% | 49% / 68% |
  | **3x** | **47%** | 1 lap early | 59% | 51% / 68% |
  | 4x | 46% | 3 laps early | 62% | 64% / 68% |
  | 5x | 39% | 3 laps early | 46% | 51% / 68% |

  3x is right for pit timing, and held out on 2024-2026 it still beats the pre-race plan (31% vs 26% within 3 laps). Safety car calls barely move with the wear scale and never beat "always pit", so that weakness isn't tyre wear.
</details>

<details>
  <summary>Why can't it beat "always pit" under a safety car?</summary>

  It isn't the safety car mechanics: `python sim.py pitcheck` fits the stop cost that best explains the places really lost, in the same queue terms the simulation uses: 13.5 s under SC (mean error 0.19 places over 1,114 stops) and 20.5 s under green, which is what the simulation already uses. Keeping the 3x wear for decisions but measured wear for simulated lap times didn't help either (58-60% SC calls).

  The ceiling is the issue: a model trained on teams' own SC decisions from per-car information (tyre age, stops made, laps left, race progress) only reaches 62%, the same as "always pit". Within one safety car, 80% of cars make the same choice, so what drives it is race-level context (when the SC falls relative to everyone's pit windows, track, expected SC length), not each car's tyres.

  `python sc_calls.py` tries that: every safety car in dry races 2018-2026 (79 SCs, 790 top-10 decisions), race-level features (laps left, progress, share of the field still to stop, field tyre age, track pit loss, season) plus each car's state, walk-forward by season:

  | Always pit | Rule of thumb | Per-car model | SC-level model |
  |---|---|---|---|
  | 60% | 62% | 61% | 61% |

  Adding a "free stop" feature (still needs its mandatory stop and a new set would last to the end) or a boosted model made it worse (56-58%): 79 safety cars is too few. The "free stop" effect is real (teams pit 74% of the time vs 50% otherwise), but most of what's learnable is each season's base rate, which drifts from 47% (2021) to 71% (2023). The honest conclusion: pit-or-stay under a safety car isn't predictable from public timing data beyond "usually pit"; it depends on things the data doesn't show (team radio, expected SC length, double-stacking teammates).
</details>

<details>
  <summary>How is the results page built?</summary>

  `docs/index.html` shows the models race by race (2021-2026): predicted vs actual finishing order, safety car risk by lap, tyre wear (pre-race estimate vs measured, and each team vs the field), and the strategy calls vs what teams did. It's a static page: `docs/render.js` builds the HTML for both the live page (`docs/app.js`) and a build-time prerender (`docs/prerender.mjs`), so the page reads without JavaScript too. The hero loop (`docs/media`) falls back to its poster under reduced motion or Save-Data; the cards' WebGL grounds fall back to still CSS. After re-running the models, rebuild its data with `python build_site.py`.
</details>

<details>
  <summary>The page stays empty when I serve it locally on Windows. Why?</summary>

  Python's `http.server` takes MIME types from the Windows registry, which sometimes maps `.js` to `text/plain`, and browsers refuse to run modules served that way. Fix the registry's `.js` Content Type (it should be `text/javascript`) or use any other static server.
</details>
