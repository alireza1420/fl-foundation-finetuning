"""Stage 3 article tables and vector plots for completed plain FedAvg."""
import argparse
from collections import defaultdict
import json
from statistics import mean

from report_stage1 import RUNS, OUT, METRICS, read_run, write_csv
from report_stage2 import curves, load_run, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-pilot", action="store_true", help="Check pilot config/available round data without publishing")
    args = parser.parse_args()
    run = RUNS / ("fedavg_pilot" if args.check_pilot else "fedavg_validation")
    config_path = run / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"No report: waiting for {config_path}")
    c = json.loads(config_path.read_text())
    assert c["pilot"] == args.check_pilot
    assert c["oracle_prompts"] and not c["test_scored"]
    complete = run / "complete.txt"
    metrics = run / "round_metrics.jsonl"
    if args.check_pilot and not metrics.is_file():
        print("Pilot config verified; round data not ready; no report written.")
        return
    if not args.check_pilot and not complete.is_file():
        raise SystemExit(f"No report: waiting for {complete}")
    rounds = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
    assert rounds
    assert all(r["pilot"] == args.check_pilot for r in rounds)
    assert [r["round"] for r in rounds] == list(range(1, len(rounds)+1))
    assert all(r["up_bytes"] == r["down_bytes"] == c["bytes_per_client_each_direction"] * r["client_count"] for r in rounds)
    for r in rounds:
        fs = rows(run / f'validation_round_{r["round"]:02d}.csv')
        assert len(fs) == r["validation_frames"]
        assert all(x["split"] == "validation" for x in fs)
    if args.check_pilot:
        print("Pilot round schema verified; no reporting outputs written.")
        return
    assert len(rounds) == c["rounds"]
    final = rounds[-1]
    fed = {r["filename"]:r for r in rows(run / f'validation_round_{final["round"]:02d}.csv')}
    frozen_c,frozen = read_run("small_validation")
    central_c,central_best,_,_,central = load_run("lora_validation",False)
    assert c["split_sha256"] == frozen_c["split_sha256"] == central_c["split_sha256"]
    assert c["base_sha256"] == frozen_c["checkpoint_sha256"] == central_c["baseline_checkpoint_sha256"]
    assert frozen.keys() == central.keys() == fed.keys()
    assert len(fed) == final["validation_frames"] == len(frozen)
    assert all(frozen[k][f] == central[k][f] == fed[k][f] for k in fed for f in ("pid","subclass","split"))
    labels = {p:f"P{i+1}" for i,p in enumerate(sorted({r["pid"] for r in fed.values()}))}
    patients,summaries = [],[]
    choices = (("Frozen Small",frozen,frozen_c),("Central LoRA",central,central_best),("Plain FedAvg",fed,final))
    for name,data,stats in choices:
        by_patient = defaultdict(list)
        for row in data.values():
            by_patient[labels[row["pid"]]].append(row)
        ps = [dict(model=name,patient=p,frames=len(rs),**{m:mean(float(v[m]) for v in rs) for m in METRICS})
              for p,rs in sorted(by_patient.items())]
        patients.extend(ps)
        measured = {f"patient_macro_{m}":mean(r[m] for r in ps) for m in METRICS}
        measured.update({f"image_mean_{m}":mean(float(r[m]) for r in data.values()) for m in METRICS})
        assert all(abs(v-stats[k])<1e-12 for k,v in measured.items())
        summaries.append(dict(model=name,images=len(data),patients=len(ps),**measured,peak_cuda_mib=stats["peak_cuda_mib"]))
    by_model = {name:{r["patient"]:r for r in patients if r["model"]==name} for name,_,_ in choices}
    paired=[]
    for p,x in by_model["Plain FedAvg"].items():
        paired.append(dict(patient=p,frames=x["frames"],**{
            f"{m}_fedavg_minus_{label}":x[m]-by_model[other][p][m]
            for label,other in (("frozen","Frozen Small"),("central_lora","Central LoRA")) for m in METRICS}))
    dest = OUT / "stage03_plain_fedavg"
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in (("summary",summaries),("per_patient",patients),("paired_patient_deltas",paired),("round_metrics",rounds)):
        write_csv(dest/(name+".csv"),data)
    write_csv(dest/"communication_summary.csv",[dict(rounds=len(rounds),total_up_bytes=sum(r["up_bytes"] for r in rounds),
        total_down_bytes=sum(r["down_bytes"] for r in rounds),parameter_tensors=c["parameters_shared"],
        max_peak_cuda_mib=max(r["peak_cuda_mib"] for r in rounds))])
    xs = [r["round"] for r in rounds]
    def plot(file,title,ylabel,labels,fixed=None):
        data = {label:[r[key]*scale for r in rounds] for label,(key,scale) in labels.items()}
        curves(dest/(file+".svg"),title,"Federated round",xs,data,ylabel,
               fixed or (0,max(1e-9,max(max(a) for a in data.values())*1.1)))
    plot("validation_overlap","Plain FedAvg: validation overlap","Patient-macro overlap (validation only)",
         {m.upper():(f"patient_macro_{m}",1) for m in METRICS},(0,1))
    plot("training_loss","Plain FedAvg: mean local training loss","Loss",{"Mean local loss":("mean_local_train_loss",1)})
    plot("communication","Plain FedAvg: declared traffic per direction","MiB of parameter tensors; directions may overlap",
         {"Upstream":("up_bytes",1/2**20),"Downstream":("down_bytes",1/2**20)})
    plot("gpu_memory","Plain FedAvg: recorded GPU allocation","Peak allocated CUDA memory (MiB)",{"Peak CUDA":("peak_cuda_mib",1)})
    for m in METRICS:
        curves(dest/("paired_"+m+".svg"),"Matched per-patient validation: "+m.upper(),"Patient index (1 = P1)",
               list(range(1,len(labels)+1)),{name:[by_model[name][p][m] for p in paired_order(labels)]
                                            for name,_,_ in choices},m.upper(),(0,1))
    (dest/"run_settings.json").write_text(json.dumps(dict(frozen=frozen_c,central=central_c,fedavg=c,reported_round=xs[-1]),indent=2))
    (dest/"README.md").write_text(
        "# Stage 3: plain FedAvg\n\n"
        "The comparison uses the latest configured round, not the best validation round. Central LoRA uses its selected checkpoint. "
        "Same held-out validation patients/images and reference-derived box prompts; no automatic lesion detection assessment. "
        "Test partition untouched. Paired differences are descriptive, not independent test claims. "
        "FedAvg updates full spatial image-encoder and mask-decoder parameters; central LoRA updates adapters only. This is not a controlled "
        "comparison isolating federation, and the methods have different training/parameter budgets. Clients are patient-disjoint simulations "
        "within a single-site dataset; no multi-site robustness or privacy guarantee. "
        "Per-direction bytes count trainable parameter tensor payload only and exclude protocol overhead, shared preload, and optimizer state. "
        "GPU memory is reported PyTorch peak allocated CUDA memory, not total device use; training and inference peaks are not interchangeable. "
        "Patient macro gives patients equal weights; image mean gives frames equal weights.\n\n"
        "Sources: [IEEE medical segmentation FL precedent](https://ieeexplore.ieee.org/document/11711506), "
        "[CystoDS](https://doi.org/10.1038/s41597-026-06887-z), "
        "[SAM2LoRA central comparator](https://doi.org/10.1109/ICMLA66185.2025.00039), and project EVIDENCE.md.\n",
        encoding="utf-8")
    print(f"Verified completed Stage 3 ({len(xs)} rounds) and wrote {dest}")


def paired_order(labels):
    return sorted(labels.values(),key=lambda p:int(p[1:]))


if __name__ == "__main__":
    main()

