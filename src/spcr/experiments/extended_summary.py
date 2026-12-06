"""Aggregate the complete independent-input rerun and prepare paper plot tables."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import json
import math
from statistics import mean, stdev

TOPS=("ER","BA","WS")
METRICS=("f1_3","precision_3","recall_3","r0_rmse","B_abs_error",
         "sigma2_abs_error","sigma3_abs_error")
RAW_NAMES={"SPCR":"Closed-loop","NNLS":"HO-NNLS-Balanced",
           "Signal Lasso":"HO-Signal-Lasso-Balanced","SINDy":"Full-Joint-HO-SINDy-Balanced"}

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))

def write_csv(path,rows):
    assert rows,path
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize(rows,keys,metrics):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    summary=[]
    for group,records in sorted(groups.items()):
        assert len(records)==10,(group,len(records))
        item=dict(zip(keys,group));item["runs"]=len(records)
        for metric in metrics:
            values=[float(record[metric]) for record in records]
            average=mean(values);sd=stdev(values)
            item[metric+"_mean"]=average
            item[metric+"_std"]=sd
            item[metric+"_ci95"]=2.2621571627409915*sd/math.sqrt(10)
        summary.append(item)
    return summary

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(argv)
    target=args.output;target.mkdir(parents=True,exist_ok=True)
    analysis=target/"sensitivity_details";analysis.mkdir(exist_ok=True)
    records=[json.loads(path.read_text(encoding="utf-8")) for path in args.results.glob("*.json") if path.name not in ("manifest.json","status.json")]
    assert len(records)==650,len(records)
    assert len({row["source_fingerprint"] for row in records})==1
    assert all(row["run_schema"]=="tnse_independent_all_settings_20261204_v1" for row in records)
    noise=[];sample=[];coverage=[];cross=[];history=[];calibration_actual=[]
    for row in records:
        spec=row["case"];cfg=row["configuration"];spcr=row["methods"]["SPCR"]
        assert row["maximum_equilibrium_residual"]<=cfg["steady_tolerance"]
        assert cfg["rosr_min_ends"]==2 and cfg["rosr_relative_coef_floor"]==.10
        assert cfg["u_noise"]==0 and cfg["perturbation_scale"]==.7
        assert row["input_protocol"]=="independent_of_realized_baselines_common_floor"
        common={"topology":spec["topology"],"seed":spec["seed"]}
        if spec["kind"]=="sweep":
            if spec["m"]==300 and spec["coverage"]==.7:
                noise.append({**common,"snr_db":round(-20*math.log10(spec["noise"]),6),
                              **{key:spcr[key] for key in METRICS}})
            if spec["coverage"]==.7 and spec["noise"]==.01:
                sample.append({**common,"M":spec["m"],
                               **{key:spcr[key] for key in METRICS[:5]}})
            if spec["m"]==300 and spec["noise"]==.01:
                coverage.append({**common,"perturbation_fraction":spec["coverage"],
                                 **{key:spcr[key] for key in METRICS[:5]}})
        elif spec["kind"]=="cross":
            assert set(row["methods"])==set(RAW_NAMES)
            for name,result in row["methods"].items():
                assert len(result["selected_triples"])==result["TP_3"]+result["FP_3"]
                assert len(row["true_triple_support"])==result["TP_3"]+result["FN_3"]
                cross.append({**common,"method":RAW_NAMES[name],"nodes":row["nodes"],
                              "triplets":row["true_triples"],
                              **{key:result[key] for key in ("f1_3","precision_3","recall_3","TP_3","FP_3")}})
        else:
            steps=row["history"];assert steps and len(steps)<=8
            values=[steps[0]["B_before_feedback"],*[step["B_after_feedback"] for step in steps]]
            calibration_actual.append({**common,"updates":len(steps),
                                       "initial_B":values[0],"last_B":values[-1],
                                       "stopping_tolerance_met":bool(steps[-1]["converged"])})
            # Hold the last feedback state after early stopping; the curve is
            # not the terminal-prior coefficient estimate at each budget.
            values.extend([values[-1]]*(9-len(values)))
            history.extend({**common,"round":index,"B":value} for index,value in enumerate(values))
    assert len(noise)==210 and len(sample)==210 and len(coverage)==210
    assert len(cross)==200 and len(calibration_actual)==30
    noise_summary=summarize(noise,("topology","snr_db"),METRICS)
    coverage_summary=summarize(coverage,("perturbation_fraction","topology"),METRICS[:5])
    write_csv(target/"noise_summary.csv",noise_summary)
    write_csv(target/"sample_size_replicates.csv",sample)
    write_csv(target/"coverage_summary.csv",coverage_summary)
    write_csv(target/"cross_topology_replicates.csv",cross)
    write_csv(target/"calibration_history.csv",history)
    write_csv(analysis/"noise_replicates.csv",noise)
    write_csv(analysis/"coverage_replicates.csv",coverage)
    write_csv(analysis/"calibration_actual_stopping.csv",calibration_actual)
    cross_summary=summarize(cross,("topology","method"),("f1_3","precision_3","recall_3"))
    write_csv(analysis/"cross_topology_summary.csv",cross_summary)
    paired=[]
    for top in sorted({row['topology'] for row in cross}):
        selected={row['seed']:row for row in cross if row['topology']==top and row['method']==RAW_NAMES['SPCR']}
        for name in ('NNLS','Signal Lasso','SINDy'):
            comparison={row['seed']:row for row in cross if row['topology']==top and row['method']==RAW_NAMES[name]}
            assert set(selected)==set(comparison) and len(selected)==10
            for metric in METRICS[:3]:
                differences=[selected[seed][metric]-comparison[seed][metric] for seed in sorted(selected)]
                average=mean(differences);half=2.2621571627409915*stdev(differences)/math.sqrt(10)
                paired.append({'topology':top,'comparison':'SPCR minus '+name,'metric':metric,
                               'runs':10,'mean_difference':average,'ci95_low':average-half,'ci95_high':average+half})
    write_csv(analysis/'cross_topology_paired_differences.csv',paired)
    manifest={"completed_cases":650,"sweep_cases":570,"calibration_cases":30,"cross_cases":50,
              "cross_method_fits":200,"all_inference_settings_shared":True,
              "calibration_plot_policy":"Hold the final feedback state after early stopping, if any.",
              "early_stopped_calibration_cases":sum(row['updates']<8 for row in calibration_actual),
              "calibration_cases_meeting_joint_stopping_test":sum(row['stopping_tolerance_met'] for row in calibration_actual),
              "source_fingerprint":records[0]["source_fingerprint"],
              "maximum_equilibrium_residual":max(row["maximum_equilibrium_residual"] for row in records)}
    (analysis/"validation.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))

if __name__=="__main__":
    main()
