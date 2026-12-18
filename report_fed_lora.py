"""Stage 4/5 article reports. No pilot or partial runs are published."""
import argparse
import json
from statistics import mean
from collections import defaultdict
from report_stage1 import RUNS, OUT, METRICS, write_csv
from report_stage2 import curves, rows


def read(name):
    folder=RUNS/name
    if not (folder/"complete.txt").is_file():
        raise SystemExit(f"No report: waiting for {folder / 'complete.txt'}")
    c=json.loads((folder/"config.json").read_text())
    assert not c["pilot"] and not c["test_scored"] and c["oracle_prompts"]
    rounds=[json.loads(line) for line in (folder/"round_metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(rounds)==c["rounds"] and len(rounds)>0
    assert [r["round"] for r in rounds]==list(range(1,c["rounds"]+1))
    result=[]
    for r in rounds:
        assert not r["pilot"]
        assert r["up_bytes"]==r["down_bytes"]==c["bytes_per_client_each_direction"]*r["client_count"]
        images=rows(folder/f'validation_round_{r["round"]:02d}.csv')
        assert len(images)==len({x["filename"] for x in images})==r["validation_frames"]
        assert all(x["split"]=="validation" and 0<=float(x[m])<=1 for x in images for m in METRICS)
        assert len({x["pid"] for x in images})==r["validation_patients"]
        result.append({x["filename"]:x for x in images})
    return c,rounds,result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank8",action="store_true",help="Report rank 16 versus rank 8 for Step 5")
    args=parser.parse_args()
    base="fed_lora_validation"
    names=(base,"fed_lora_rank8") if args.rank8 else ("fedavg_validation",base)
    labels=("Rank 16","Rank 8") if args.rank8 else ("Dense FedAvg","Rank 16")
    c0,r0,f0=read(names[0])
    c1,r1,f1=read(names[1])
    for key in ("base_sha256","split_sha256","seed","client_frames","client_patients","rounds","local_epochs","model","validation_precision","train_amp"):
        assert c0[key]==c1[key],key
    if args.rank8:
        assert c0["rank"]==16 and c1["rank"]==8
        assert c0["alpha"]==32 and c1["alpha"]==16
        assert c0["lora_modules"]==c1["lora_modules"] and c0["dropout"]==c1["dropout"]
    else:
        assert c1["rank"]==16 and c1["alpha"]==32
    for a,b,ra,rb in zip(f0,f1,r0,r1):
        assert a.keys()==b.keys()==f0[0].keys()
        assert all(a[k][m]==b[k][m]==f0[0][k][m] for k in a for m in ("pid","subclass","split"))
        assert all(ra[k]==rb[k] for k in ("client_count","training_frames","validation_patients","validation_frames"))
    codes={p:f"P{i+1}" for i,p in enumerate(sorted({r["pid"] for r in f0[-1].values()}))}
    patients,summaries=[],[]
    for label,config,records,frames in zip(labels,(c0,c1),(r0,r1),(f0[-1],f1[-1])):
        groups=defaultdict(list)
        for row in frames.values():
            groups[codes[row["pid"]]].append(row)
        ps=[dict(model=label,patient=p,frames=len(rs),**{m:mean(float(x[m]) for x in rs) for m in METRICS})
            for p,rs in groups.items()]
        ps.sort(key=lambda x:int(x["patient"][1:]))
        patients.append(ps)
        measured={f"patient_macro_{m}":mean(r[m] for r in ps) for m in METRICS}
        measured.update({f"image_mean_{m}":mean(float(r[m]) for r in frames.values()) for m in METRICS})
        assert all(abs(v-records[-1][k])<1e-12 for k,v in measured.items())
        summaries.append(dict(model=label,reported_round=records[-1]["round"],frames=len(frames),patients=len(ps),
            shared_parameters=config["parameters_shared"],total_up_bytes=sum(r["up_bytes"] for r in records),
            total_down_bytes=sum(r["down_bytes"] for r in records),max_peak_cuda_mib=max(r["peak_cuda_mib"] for r in records),**measured))
    deltas=[dict(patient=a["patient"],frames=a["frames"],**{m+"_second_minus_first":b[m]-a[m] for m in METRICS}) for a,b in zip(*patients)]
    dest=OUT/("stage05_rank_comparison" if args.rank8 else "stage04_federated_lora")
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in (("summary",summaries),("per_patient",patients[0]+patients[1]),("paired_deltas",deltas),
                      ("round_metrics",[dict(model=label,**r) for label,series in zip(labels,(r0,r1)) for r in series])):
        write_csv(dest/(name+".csv"),data)
    (dest/"run_settings.json").write_text(json.dumps(dict(zip(labels,(c0,c1))),indent=2),encoding="utf-8")
    reason=("Rank 8 versus rank 16 (alpha stays at twice the rank); the direction of any effect is empirical."
            if args.rank8 else
            "Dense FedAvg updates the full spatial image encoder and mask decoder; adapter FedAvg exchanges only LoRA weights. "
            "These are different trainable parameter spaces, not a comparison isolating a single optimizer effect.")
    (dest/"README.md").write_text(
        f"# {dest.name}\n\n{labels[0]} versus {labels[1]}. {reason}\n\n"
        "Same validation frames, patient split, simulated client sizes, local epochs, and rounds. Report is based on the final round, "
        "not the best validation round. Each patient's mean is equally weighted for patient-macro Dice and IoU. "
        "Deltas are second minus first. Prompt boxes derive from the reference masks; this measures delineation, not automatic detection. "
        "The test partition was not scored. Client partitions are simulated within one clinical site. "
        "Parameter byte counts exclude protocol overhead, shared preload, and optimizer state. CUDA peak is PyTorch allocated memory, "
        "not wall-plug device memory. No statistical superiority or real multi-site privacy claim.\n\n"
        "Method precedents: [FedSAM-3D, IEEE](https://doi.org/10.1109/TBME.2026.3730634), "
        "[SAM2LoRA and rank sweep, IEEE](https://doi.org/10.1109/ICMLA66185.2025.00039), "
        "[CystoDS](https://doi.org/10.1038/s41597-026-06887-z), [Meta SAM 2](https://github.com/facebookresearch/sam2). "
        "These papers are methodological references, not matched CystoDS scores. See project EVIDENCE.md.\n",encoding="utf-8")
    xs=[r["round"] for r in r0]
    for metric in ("patient_macro_dice","patient_macro_iou","mean_local_train_loss","up_bytes","down_bytes","peak_cuda_mib"):
        factor=2**20 if metric.endswith("bytes") else 1
        series={label:[r[metric]/factor for r in rs] for label,rs in zip(labels,(r0,r1))}
        ylabel=metric.replace("_"," ")+(" (MiB)" if factor!=1 else "")
        bounds=(0,1) if metric.startswith("patient_macro") else (0,max(1e-9,max(max(a) for a in series.values())*1.1))
        curves(dest/(metric+".svg"),"FedAvg: "+ylabel,"Federated round",xs,series,ylabel,bounds)
    for m in METRICS:
        curves(dest/("paired_"+m+".svg"),"Final round: per-patient "+m.upper(),"Patient index (1 = P1)",
               list(range(1,len(codes)+1)),{label:[r[m] for r in ps] for label,ps in zip(labels,patients)},m.upper(),(0,1))
    print(f"Verified completed matched runs and wrote {dest}")


if __name__=="__main__":
    main()

