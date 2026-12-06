"""Render current experimental figures only; never run inference."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=ROOT/'reference/results',
                        help='Completed main/, extended/, candidate_weight/ records.')
    parser.add_argument('--tables', type=Path,
                        help='Use previously generated complete summary CSVs instead.')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/plots',
                        help='Output directory for figures, tables and style diagnostics.')
    args = parser.parse_args()
    output = args.output.resolve()
    inputs = args.input_root.resolve()
    if args.tables is None and (inputs == output or inputs in output.parents or output in inputs.parents):
        parser.error('Choose an output directory separate from input records.')
    tables = args.tables.resolve() if args.tables else output/'tables'
    if args.tables and (tables == output or output in tables.parents):
        parser.error('Choose an output directory separate from supplied tables.')
    required = ['main_replicates.csv','no_structure_feedback.csv','calibration_history.csv',
                'noise_summary.csv','sample_size_replicates.csv','coverage_summary.csv',
                'cross_topology_replicates.csv','candidate_weight_summary.csv']
    if args.tables:
        missing = [name for name in required if not (tables/name).is_file()]
        if missing:
            parser.error('Missing summary tables: ' + ', '.join(missing))
    output.mkdir(parents=True, exist_ok=True)
    (output/'figures').mkdir(exist_ok=True)
    sys.path.insert(0, str(ROOT/'src'))
    if not args.tables:
        from spcr.summary import summarize_all
        summarize_all(inputs, tables)
    os.environ['SPCR_PLOT_OUTPUT'] = str(output)
    os.environ['SPCR_PLOT_TABLES'] = str(tables)
    os.environ['MPLCONFIGDIR'] = str(output/'mpl_cache')
    source = ROOT/'plots/source'
    sys.path.insert(0, str(source))
    # Run in a fresh interpreter per invocation: the original final figure style
    # temporarily patches Matplotlib savefig/errorbar while rendering Figs. 2-6.
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    original_save, original_errorbar = Figure.savefig, Axes.errorbar
    try:
        runpy.run_path(str(source/'redraw_readable.py'), run_name='__main__')
    finally:
        Figure.savefig, Axes.errorbar = original_save, original_errorbar
    import pandas as pd
    import candidate_plots
    candidate_plots.OUT = output/'figures'
    candidate_plots.plots(pd.read_csv(tables/'candidate_weight_summary.csv'))
    names = ['main_recovery','parameter_structure_feedback','noise_sample_size',
             'perturbation_coverage','cross_topology','heterogeneous_weight_comparison',
             'closed_candidate_comparison']
    for name in names:
        for suffix in ('.pdf','.svg','_preview.png','_600dpi.png'):
            if not (output/'figures'/(name+suffix)).is_file():
                raise RuntimeError('Missing figure output: '+name+suffix)
    manifest = {'source_records': str(inputs) if not args.tables else None,
                'summary_tables': str(tables), 'figures':names,
                'figure1_included':False, 'inference_run_by_plotter':False}
    (output/'plot_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Experimental plots saved to', output/'figures')


if __name__ == '__main__':
    main()
