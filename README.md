# LAPS: Layer-Aware Proxy Subscription

Simulation code for LAPS, a scheme in which roadside units (RSUs) subscribe to the four layers of the local dynamic map (LDM) on behalf of the vehicles that will pass through their coverage. For each topic, which is one layer of one directed road segment, an RSU chooses between keeping a subscription and pulling the content. It also decides when to start and end a subscription from the distribution of the arrival prediction error, so that the probability of a late first receipt stays at most a target epsilon while the backhaul traffic is reduced.

## Repository layout

| Path | Content |
|---|---|
| `config.md` | All simulation parameters (layers, network, mobility, targets). `code/config.py` reads the `key \| value` rows of its tables. Comments are in Korean. |
| `code/engine.py`, `code/net/`, `code/ldm/` | Event-driven simulator: RSUs, backhaul, vehicles, LDM layer publication (layer 4 from CAM generation rules). |
| `code/mobility/` | Zone entry and exit extraction from SUMO trajectories, arrival prediction and its error distribution. |
| `code/policy/proposed.py` | LAPS. The class used in the paper is `LayeredProxySubD` (method key `ProposedD`). |
| `code/policy/baselines.py` | PullOnly, EarlySub, RSUC, ReA, StatBound, Oracle. |
| `code/policy/analysis.py` | Byte model of subscription and pull, renewal model of pull intervals. |
| `code/run.py` | Experiment driver (extraction, predictor fitting, calibration of baselines, runs, result aggregation). Resumable: finished units are skipped. |
| `code/tools/build_t4cam.py` | Builds the per-segment CAM rate of layer 4 from the trajectories. |
| `code/figures/` | `fig_data.py` aggregates the raw results into `data/figs/*.csv`, `plot_figs.py` draws the figures from these CSVs, `paper_numbers.py` lists the numbers used in the paper. |
| `code/tests/` | Unit tests (`pytest`). Tests that need generated data are skipped when the data is absent. |
| `data/figs/`, `data/summary/` | Aggregated results used for the figures and tables of the paper. |

Method keys in the code and in the CSV files map to the names in the paper as follows. `ProposedD` in the raw results is LAPS, and `fig_data.py` renames it to `Proposed`, which the figures label as LAPS. `Proposed` in the raw results is an earlier variant without the two rules for CAM-based layers and first-receipt-only subscriptions (`ProposedV1` after renaming), and `ProposedDMean` is the ablation that starts each subscription at the mean prediction.

## Requirements

Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Install the dependencies with

```
uv sync
```

## Reproducing the figures from the aggregated results

```
uv run python code/figures/plot_figs.py
```

The figures are written to `figures/`. This step uses only `data/figs/*.csv`.

## Running the simulations

1. Vehicle trajectories. The experiments use SUMO trajectories of a 9 x 9 grid of signalized intersections with 500 m spacing and two lanes per road, Krauss car-following with driver imperfection 0.5, 14 traffic densities from 2.5 to 50 vehicles per lane-kilometer, and 7 speed limits from 10 to 70 km/h (98 environments). Five seeds are used for training the predictor and five other seeds for evaluation. The trajectories are not included because of their size. Set `mobility.root` in `config.md` to the directory that holds them.
2. Layer 4 publication rates:
   ```
   uv run python code/tools/build_t4cam.py --mob-root <trajectory root>
   ```
3. Base experiment (all methods, all targets epsilon):
   ```
   uv run python code/run.py --phase base --workers 8
   ```
   LAPS and its ablation are extra methods and are run with `--methods ProposedD` and `--methods ProposedDMean`.
4. Sensitivity to the ratio of the AoI limit to the publication period:
   ```
   uv run python code/run.py --phase sens --amax-ratios 1.2,2,3,5 --amax-layers T3,T4 --methods ProposedD
   uv run python code/run.py --phase sens --amax-ratios 1.5,5 --amax-layers T3 --methods ProposedD
   ```
5. Aggregation and figures:
   ```
   uv run python code/figures/fig_data.py
   uv run python code/figures/plot_figs.py
   ```

The output directory of the runs can be changed with the environment variable `LAYEREDAOI_RUNS`, and that of the calibration with `LAYEREDAOI_CALIB`.

## Tests

```
cd code
uv run python -m pytest -q
```
