# Plotting instructions

Run commands from the repository root using the environment described in the
[installation instructions](../README.md#download-and-install).

## Plot included results

```sh
python tools/plot_experiments.py --output runs/reference_plots
```

The command summarizes completed records and draws plots without running
inference. Files are written to `runs/reference_plots/figures/`.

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

## Plot new results

After completing the main, extended and candidate-weight suites:

```sh
python tools/plot_experiments.py --input-root runs/raw --output runs/recomputed_plots
```

Or use a complete set of summary tables:

```sh
python -m spcr summarize --input-root runs/raw --output runs/recomputed_tables
python tools/plot_experiments.py --tables runs/recomputed_tables --output runs/plots_from_tables
```

The table directory must contain all eight CSVs required by the plotting entry
point. A single-case run does not contain enough results for the full plots.
Use an output directory separate from the input result or table directory.

`source/figure_style.py` supplies the shared style for every plotting module.
`source/redraw_readable.py` applies the final layouts and checks error-bar ranges.
Numeric error-bar and layout audit JSONs are saved beside the outputs.
