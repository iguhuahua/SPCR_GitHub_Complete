# Environment, provenance and safe reruns

`reference/environments/main_benchmark.json` records Python 3.8.13,
NumPy 1.24.4, SciPy 1.10.1, NetworkX 3.1 and pandas 2.0.3.
`reference/environments/extended_manifest.json` contains the extended-run
environment and original source fingerprint. The candidate/weight environment
records Python 3.12.7, NumPy 1.26.4 and SciPy 1.13.1. Its environment record did
not record NetworkX or pandas versions; the distributed requirements listed
NetworkX 3.4.2. `requirements-modern.txt` preserves that NetworkX selection and
pins pandas for installation, rather than claiming a historical pandas version.

Use the archived environment relevant to the suite when comparing floating-point
results. The provided environments differ; one dependency file cannot honestly
promise bitwise replication of every archived record. The same source-level
estimator is used by every experiment. BLAS threads are limited to one per worker
by the CLI; `--workers` controls processes. Hardware and BLAS implementations
can also affect runtime and borderline threshold decisions.

`core_snapshot_comparison.json` records SHA-256 equality of the 12 relevant core
modules across all three source snapshots. `source_provenance.json` maps copied
source and figure tables to their old and packaged hashes. Core numerical
functions in `rosr.py`, `regression.py`, `meanfield.py`, `pair_stage.py` and the
two comparator solvers are preserved. The protocol input generator from the
actual benchmark replaces the unused legacy default generator. The cleaned
dispatcher retains the four manuscript methods and feedback comparison.
Plotting/orchestration functions and unrelated baselines have been removed from
the dispatcher. Driver paths, output handling and entry points are reorganized.

Raw reference records retain all scores, supports, coefficients, input hashes and
seeds that were archived. Only the configuration field `topology_data_dir` is
normalized from machine-specific paths to `data/semi_real`; affected files are
listed in `metadata_normalization.json`. Existing source fingerprints describe
the original executed source, not this cleaned layout. New runs fingerprint
their actual packaged source and data. The main reference records contain metric
summaries rather than full coefficient vectors; full stored supports and
coefficients for the matching homogeneous SPCR setting are present in the
extended sweep records.

New computations write under `runs/` by default, never under `reference/`.
Each run directory includes `manifest.json` and `status.json`. On resume, the
CLI requires matching source, suite and environment. Use a fresh output directory
after editing code or dependencies. Candidate/weight runs also write generated
observations to their sibling `observations/` directory. The archive deliberately
omits pre-existing observation files because they can be regenerated.

No repository scripts download dependencies, publish files, call remote APIs or
transmit experiment data. Installing dependencies is a separate user command.
Local environment/service behavior outside this repository is not controlled by
these source files.

The private package does not include manuscripts, original figure-rendering code,
font caches, stopping-study partial results, or superseded reference results.
`file_manifest.json` hashes the final deliverable. `verify_package.py` checks it
without importing numerical dependencies or running inference.
