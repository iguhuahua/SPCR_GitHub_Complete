# SPCR

[中文操作说明](README_zh-CN.md)

Run all commands from the repository root.

## Download and install

```sh
git clone https://github.com/iguhuahua/SPCR_GitHub_Complete.git
cd SPCR_GitHub_Complete
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```sh
source .venv/bin/activate
```

Use Python 3.8 with the following dependencies:

```sh
python -m pip install -r requirements-main.txt
python -m pip install -r requirements-plot.txt
python -m pip install -e . --no-deps
```

For the candidate-rule and heterogeneous-coefficient experiments, use a separate
Python 3.12 environment with `requirements-modern.txt` instead of
`requirements-main.txt`. Run plotting in the Python 3.8 environment above.
Recorded environments are listed in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Check the installation

```sh
python tools/verify_package.py
python -m spcr check
```

The first command checks file hashes, Python syntax and reference result records.
The second runs a small model and metric consistency check.

## Draw plots from the included results

```sh
python tools/plot_experiments.py --output runs/reference_plots
```

This command summarizes the included results and draws the plots without running
new inference. Output files are saved to `runs/reference_plots/figures/`.

| Plot | Output filename stem |
| --- | --- |
| Reconstruction comparison | `main_recovery` |
| Parameter calibration and feedback | `parameter_structure_feedback` |
| Noise and sample size | `noise_sample_size` |
| Input coverage | `perturbation_coverage` |
| Topology comparison | `cross_topology` |
| Heterogeneous coefficients | `heterogeneous_weight_comparison` |
| Candidate-rule comparison | `closed_candidate_comparison` |

Each plot is exported as PDF, SVG, preview PNG and 600-dpi PNG.

## Run experiments

Start with one case:

```sh
python -m spcr run main --smoke --workers 1 --output runs/smoke/main
```

This runs an `N=50, M=300` case and can take several minutes.

Run the full experiment suites:

```sh
python -m spcr run main --workers 4 --output runs/raw/main
python -m spcr run extended --workers 4 --output runs/raw/extended
python -m spcr run candidate-weight --workers 4 --output runs/raw/candidate_weight
```

The suites contain 30, 650 and 60 cases, respectively, using seeds 2026–2035.
Full runs can take considerably longer than a single case. Use a new output
directory after changing source code or library versions.

Select an individual extended case:

```sh
python -m spcr run extended --cases cross_BA_2026 --workers 1 --output runs/selected/extended
```

The extended suite also accepts `--kind sweep`, `--kind calibration` and
`--kind cross`.

## Summarize and plot new results

After all three suites have completed:

```sh
python -m spcr summarize --input-root runs/raw --output runs/recomputed_tables
python tools/plot_experiments.py --tables runs/recomputed_tables --output runs/recomputed_plots
```

Or summarize and plot in one command:

```sh
python tools/plot_experiments.py --input-root runs/raw --output runs/recomputed_plots
```

Use complete result sets for the full plots; a single-case run is insufficient.
To summarize only the included reference results:

```sh
python -m spcr summarize --output runs/reference_tables
```

## Use your own data

```python
import numpy as np
from spcr import reconstruct

X = np.load("states.npy")  # nonnegative states: (observations, nodes)
U = np.load("inputs.npy")  # applied inputs: the same shape as X
result = reconstruct(X, U)
edges = result["edges"]
triples = result["triples"]
coefficients = result["coefficients"]
```

The coefficient vector contains the `N` node baselines, shared self-inhibition
`B`, pair coefficients in `edges` order and triple coefficients in `triples`
order. Ground-truth supports and coefficients are not required.

## Run selected regression checks

```sh
python tools/representative_check.py
```

This reruns four selected cases, compares them with reference records and checks
the measured-data API. It does not run the full experiment suites.

## Directory guide

| Path | Contents |
| --- | --- |
| `src/spcr/` | Reconstruction API and experiment commands |
| `data/` | Included input data |
| `reference/` | Reference results and numerical tables |
| `plots/source/` | Plotting code and shared style |
| `tools/` | Plotting, integrity and regression-check tools |
| `validation/` | Saved validation reports |
| `docs/` | Configuration, reproducibility and data-source details |
| `runs/` | Generated results; excluded from version control |

If you have installed the dependencies but do not want an editable installation,
replace `python -m spcr` with `python tools/run_from_source.py` in the commands
above. Data-source details are in [docs/DATA.md](docs/DATA.md).
