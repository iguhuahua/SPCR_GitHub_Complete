# Experimental plotting validation

All seven experimental plots (28 PDF/SVG/PNG exports) were generated successfully
from summaries rebuilt from the 740 bundled case records. No inference or paper
experiment suite was rerun during this rendering check. The numerical inference
implementation, experiments, reference records and prior representative checks
are byte-identical to the full private preparation package.

The numeric error-bar arrays and recorded plotted values for main Figs. 2-6
match the current figure-source snapshots within 1e-10 absolute/relative tolerance.
All five main layout audits pass (no out-of-canvas text, figure-legend/axis
overlap, or clipped recorded error bars). Candidate/heterogeneity summary fields
match the original candidate/weight summary within that tolerance. The original
candidate/heterogeneity plotting function is preserved; both plots export in all
four requested formats.

See `validation/plotting/report.json` and the adjacent numerical/layout audits.
The additional candidate comparison is a visualization of Main Table II, not a
new numbered paper figure. Main Figure 1 and its source assets/code are absent.
Rendering with different fonts or library versions can change text metrics and
binary figure files; bitwise identical PDF files are not promised.
