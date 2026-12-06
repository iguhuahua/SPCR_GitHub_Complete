# SPCR — steady-state structure and parameter reconstruction

**Private preparation snapshot. No open-source license has been selected.**
This folder is prepared for a future GitHub repository. It has not been published.

SPCR estimates unknown node baselines, shared self-inhibition, and pairwise and
third-order interactions from measured steady states and applied inputs. The
implementation follows the accompanying 14-page TNSE main manuscript and its
four-page supplementary material. It includes closed and non-closed two-star
candidate triples.

## Install

Use a separate Python environment. To match the archived main and extended
experiments, use Python 3.8.13 and `requirements-main.txt`:

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-main.txt
python -m pip install -e . --no-deps
```

For the candidate-rule and heterogeneous-coefficient experiments, the archive
records Python 3.12.7, NumPy 1.26.4 and SciPy 1.13.1. In a separate Python 3.12
environment, substitute `requirements-modern.txt`. See
[reproducibility notes](docs/REPRODUCIBILITY.md) for recorded and unrecorded
versions. Cross-environment bitwise equality is not promised.

The repository uses an editable installation so that the bundled data and
reference results remain beside the source. Alternatively, with the dependencies
already installed, replace `python -m spcr` below with
`python tools/run_from_source.py`; no installation is then needed.

## Check and reproduce

```sh
# Standard-library audit: hashes, syntax and all archived result records.
python tools/verify_package.py

# Tiny weighted-forward / equilibrium-equation consistency check.
python -m spcr check

# Rebuild numerical tables from the bundled reference results; no inference.
python -m spcr summarize --output runs/reference_tables

# One full-sized ER case, including the four methods and feedback comparison.
python -m spcr run main --smoke --workers 1 --output runs/smoke/main
```

The smoke run is a genuine `N=50, M=300` paper case and can take minutes. It is
not the full ten-seed experiment. The small `check` command tests the forward
model and metric definitions; it does not evaluate recovery accuracy.

For a limited regression check rather than the full study, run:

```sh
python tools/representative_check.py
```

This selects four single-seed BA cases: the main benchmark, the N=100 cross
case, homogeneous SPCR versus closed-only candidates, and heterogeneous
coefficients. It compares the outputs with archived records, then checks the
measured-data API on the regenerated homogeneous observations. Individual cases
can be selected with `--cases`, for example:

```sh
python -m spcr run extended --cases cross_BA_2026 --workers 1 --output runs/selected/extended
```

Selected-case checks do not claim that every experiment configuration was rerun.

Full reproduction uses seeds 2026–2035:

```sh
python -m spcr run main --workers 4 --output runs/raw/main
python -m spcr run extended --workers 4 --output runs/raw/extended
python -m spcr run candidate-weight --workers 4 --output runs/raw/candidate_weight
python -m spcr summarize --input-root runs/raw --output runs/recomputed_tables
```

The extended suite also accepts `--kind sweep`, `--kind calibration` or
`--kind cross`. Its complete run has 650 cases: 570 deduplicated sensitivity
cases, 30 extended trajectories and 50 cross-topology cases. The main suite has
30 cases. The candidate/weight suite has 60 case records. Some cases deliberately
share data for paired comparisons. Each generated run directory stores source
and environment fingerprints; changed code or library versions require a new
output directory. Reference results are never used as fitted predictions for a
new experiment.

## Use on measured data

```python
import numpy as np
from spcr import reconstruct

X = np.load("states.npy")   # shape (observations, nodes), nonnegative
U = np.load("inputs.npy")   # same shape, measured applied inputs
result = reconstruct(X, U)
edges = result["edges"]
triples = result["triples"]
coefficients = result["coefficients"]
```

Coefficients are ordered as the `N` node baselines, shared self-inhibition `B`,
pair coefficients in `edges` order, and triple coefficients in `triples` order.
The user-facing function does not require true baselines, supports or strengths.
Input arrays are assumed to follow the known dynamical model in the manuscript.

## Contents

| Path | Purpose |
| --- | --- |
| `src/spcr/` | One canonical inference implementation and measured-data API |
| `src/spcr/experiments/protocol.py` | Shared paper settings and input generator import |
| `src/spcr/experiments/` | Main, sensitivity/topology and candidate/weight experiments |
| `data/semi_real/` | Existing empirical event-incidence input for the high-school topology |
| `reference/results/` | Completed paper records: 740 cases / 1,100 method records |
| `reference/figure_data/` | Frozen numerical inputs used for the current main figures |
| `reference/candidate_weight_tables/` | Candidate and heterogeneous-coefficient reference tables |
| `validation/representative/` | Four fresh selected-case results, comparisons, API check and environment manifests |
| `tools/` | Source-checkout launcher, plotting entry point and integrity/runtime checks |
| `plots/source/` | Current experimental rendering code; excludes Figure 1 |
| `docs/` | Paper mapping, protocol, provenance, validation and data attribution |

See [experiment mapping](docs/EXPERIMENTS.md),
[validation record](docs/VALIDATION.md), and [experimental plotting](plots/README.md).
The complete experiment implementation and original reference results are retained.
Experimental plotting code is included; Figure 1, conceptual illustration sources,
LaTeX build files, superseded result sets and the unfinished automatic-stopping
study are excluded.

## Plot experimental results

```sh
python -m pip install -r requirements-plot.txt
# Summarize archived records and redraw experiments; no inference is run.
python tools/plot_experiments.py --output runs/reference_plots
# After full reruns, draw from those newly completed records.
python tools/plot_experiments.py --input-root runs/raw --output runs/recomputed_plots
```

Outputs include current main Figures 2-6, supplementary Figure S1, and an optional
candidate-rule comparison plot corresponding to Main Table II. Figure 1 is not
included. All formats and the table-based alternative are documented in `plots/`.

## Method scope

The dynamical functional form is assumed known. The triple library depends on a
pairwise skeleton and admits a triple only when at least two of its pairwise
subsets are present. The joint refit uses column scaling, a ridge linear solve
and positive-part truncation; it must not be described as an exact constrained
NNLS solve. The comparator labelled NNLS is a separate baseline.

The main estimator is capped at three updates. Eight updates are used only for
the extended trajectory check. The joint stopping test requires parameter change
below `1e-3` and unchanged pair/triple supports for two successive updates;
reaching the iteration cap is not convergence. There is no global convergence
guarantee. The supplementary analysis is conditional on fixed supports.

Before any public release, choose author/repository metadata and a code license,
and resolve the separately attributed third-party data terms in
[DATA.md](docs/DATA.md). No GitHub URL or public-availability claim is invented.
