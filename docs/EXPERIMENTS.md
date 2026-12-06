# Mapping to the current manuscript

The mapping follows `SPCR_TNSE_Main.pdf` (14 pages) and
`SPCR_TNSE_Supplementary.pdf` (4 pages). Earlier integrated-PDF figure numbers
must not be used for these files.

| Current item | Experiment / records | Numerical output |
| --- | --- | --- |
| Main Fig. 1 | Conceptual pipeline illustration | No experimental data |
| Main Fig. 2 | `main`, ER/BA/WS, N=50, M=300 | `main_replicates.csv`, `main_summary.csv` |
| Main Fig. 3(a,b,d) | `main`, parameter and coefficient calibration | `main_replicates.csv` |
| Main Fig. 3(c) | `extended --kind calibration`, up to eight updates | `calibration_history.csv`, `sensitivity_details/calibration_actual_stopping.csv` |
| Main Fig. 3(e) | Matched `main` feedback-disabled comparison | `no_structure_feedback.csv`, `feedback_paired_summary.csv` |
| Main Fig. 4 | `extended --kind sweep`, noise and sample count | `noise_summary.csv`, `sample_size_replicates.csv` |
| Main Fig. 5 | `extended --kind sweep`, input coverage | `coverage_summary.csv` |
| Main Fig. 6 | `extended --kind cross`, all four methods and five topologies | `cross_topology_replicates.csv`, `sensitivity_details/cross_topology_summary.csv` |
| Main Table I | Related-work comparison | Literature-based; no experiment |
| Main Table II | `candidate-weight`, homogeneous, SPCR versus Closed-only | `candidate_weight_summary.csv` (closed/nonclosed recall and F1) |
| Main Table III | `main`, fixed support, baseline held versus jointly fitted | `fixed_support_replicates.csv`, `fixed_support_table.csv` |
| Supplement Fig. S1 | `candidate-weight`, heterogeneous magnitudes | `candidate_weight_replicates.csv`, `candidate_weight_summary.csv` |
| Supplement S1, S2, S4 | Settings and conditional/sufficient-condition analysis | Not an additional simulation suite |

All table outputs above are written by `python -m spcr summarize`. The bundled
`reference/figure_data` retains the original numeric figure inputs; table
generation reads raw completed records, not these frozen CSVs.

## Shared protocol

The data shape is M observations by N nodes. Baselines are uniform in
[0.85, 1.15]. Inputs use a common random shift plus independently masked local
perturbations, with a fixed floor of -0.65. Input construction is independent of
the realized baseline values. Inputs at different nodes can be correlated
through the common shift; “independent inputs” does not imply mutual independence
across nodes. State noise is clipped below at zero; applied inputs have no
measurement noise in these experiments.

The main case uses N=50, M=300, mean degree 10, WS rewiring probability 0.1,
triple count about 0.2 times the pair count and an approximately equal mixture
of closed triples and triples with exactly two generating pairwise subsets.
True B=1, pair magnitude=0.05, triple magnitude=0.02, state-noise scale=0.01,
and input coverage=0.70. All methods use the same data within each case.

Noise uses 30, 35, 40, 45, 50, 55 and 60 dB in the archived convention
`noise=10**(-dB/20)`. Sample counts are 200–500 by 50, and coverage values
are 0.30–0.90 by 0.10. Common cases are stored once. Cross-topology experiments
use M=600, N=100 for ER/BA/WS/HighSchool and native N=34 for Karate.

All SPCR experiments use the shared configuration in `experiments/protocol.py`.
The terminal support refinement uses the small-network global BIC-inspired
branch for N<80 and the sparse-refit/coefficient-gap branch for N>=80, as in the
supplement. Empirical and synthetic topologies use the same endpoint rule.

The heterogeneous experiment uses lognormal multipliers with log standard
deviation 0.5, normalized within each order to mean magnitudes 0.05 and 0.02.
A separate weight RNG stream preserves the paired topology, baselines, applied
inputs and standardized noise draws. A weighted steady-state solver is necessary
here because the homogeneous forward solver has a shared magnitude per order;
both satisfy the same equilibrium design. The tiny runtime check verifies this
specialization and the coefficient-error definition.

Plots use means and one sample standard deviation across ten replicates where
specified in the manuscript. Paired numerical difference reports use 95% Student
t intervals with nine degrees of freedom. These are separate uncertainty
summaries. For the fixed-support table, select only the `positive_part` solver
records; archived extra constrained-solver diagnostics are not manuscript data
and are not rerun by the cleaned main driver.

## Trajectories and convergence

The three-update main case and eight-update diagnostic use identical data and
matching initial update histories. The diagnostic is not evidence of global
convergence. Only 6 of the 30 archived eight-update cases meet the joint stopping
test within that cap. After an early stop, the displayed trajectory holds the
last feedback state; it is not a separately refitted terminal coefficient at
every budget. The incomplete longer automatic-stopping study is not included.

## Rendering

See [plot mapping and commands](../plots/README.md). The renderer accepts the complete
summary tables or completed raw records and does not run inference. Main Figure 1
and all of its conceptual illustration sources are excluded.
