# Validation of the private preparation snapshot

## Fresh representative runs

Four single-seed paper cases were rerun through the cleaned CLI. No full
ten-seed sweep was required for this packaging regression check.

| Selected case | N | M | Archived SPCR F1 | New SPCR F1 | Check |
| --- | --- | --- | --- | --- | --- |
| BA_2026 | 50 | 300 | 0.873563218 | 0.873563218 | passed |
| cross_BA_2026 | 100 | 600 | 0.769230769 | 0.769230769 | passed |
| BA_2026_homogeneous | 50 | 300 | 0.873563218 | 0.873563218 | passed |
| BA_2026_heterogeneous | 50 | 300 | 0.623655914 | 0.623655914 | passed |

The main case exercises the process-pool entry point with two workers and one
selected job; the other cases exercise the serial entry point. Each case runs
all of its applicable paper methods: four methods for main/cross/heterogeneous
cases, and SPCR plus Closed-only for the homogeneous candidate comparison.
The main case additionally checks the feedback-disabled comparison and both
positive-part fixed-support refits. This is 14 primary case-method records,
plus the feedback/refit calculations and the additional measured-data API call.

Support scores match the archives to absolute tolerance 1e-12. Stored pair/triple
supports match exactly for the extended and candidate/weight cases. Parameter
metrics and coefficient vectors match with relative tolerance 1e-6 and absolute
tolerance 1e-8. Applied-input and true-support hashes were checked. The main
archive contains metric summaries rather than full coefficient vectors; its
method metrics and relevant fixed-support/feedback results were compared.

Coefficient vectors are aligned by physical parameter identity before comparison:
node index, shared B, pair support or triple support. In the heterogeneous NNLS
case, the archived pair rows and rerun pair rows have different orders. Their
support sets and aligned coefficients agree within the stated tolerance; raw
array-position comparison would incorrectly report a discrepancy. No estimator
or paper result was changed to accommodate this ordering difference.

The measured-data API was run on the regenerated homogeneous observations,
without true baselines, strengths or supports. Its selected pair/triple supports
and coefficients agree with the benchmark SPCR output. See
`validation/representative/report.json`, `f1_comparison.csv`, `summary.json`,
the four result files, and three source/environment manifests for evidence.

No supported mismatch was observed in these representative checks. This does
not claim that every topology, parameter setting and seed was freshly rerun,
or establish global convergence. Reference case records remain unchanged.

## Archived-result and source audit

- All Python sources parse/compile, with a static check for undefined
  function-global names. The discarded input-generation mode is absent from
  executable source.
- Twelve module hashes match across the three original core snapshots. Nine
  packaged core modules have identical ASTs to the original source; 17 retained
  dispatcher helper functions are unchanged.
- All 740 archived case records and 1,100 stored method records were audited,
  including support scores, coefficient dimensions/nonnegativity/finiteness,
  30 main/extended overlaps and 30 paired weight cases where available.
- Numerical summary CSVs were regenerated from reference records. The seven
  main figure-data tables and candidate/weight summary agree with manuscript
  inputs. This aggregation is distinct from fresh inference runs.
- The tiny weighted-forward physical-design check passed, including the
  homogeneous specialization and full-space coefficient error cases.

## Repeating the limited validation

Run `python tools/representative_check.py` in the documented dependency
environment. It selects the same four cases and emits a comparison report.
`python tools/verify_package.py` performs the dependency-free source/result/hash
audit. Full experiment commands remain available in README for a separate,
complete reproduction study. Floating-point behavior can vary with environment;
the precise environment for these checks is recorded in the included manifests.

The ZIP omits transient `runs/`, bytecode caches and build metadata. Completed
representative evidence is retained under `validation/representative/`.
