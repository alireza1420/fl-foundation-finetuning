"""Stage 2 article reporting. Never publish pilot or incomplete data."""
import argparse
import csv
import json
import math
from collections import defaultdict
from statistics import mean
from xml.etree import ElementTree as ET
from report_stage1 import ROOT, RUNS, OUT, METRICS, figure, read_run, write_csv

REQUIRED = ("train.csv", "validation.jsonl", "best_validation.csv", "best_summary.json", "config.json", "complete.txt")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_run(name, pilot):
    folder = RUNS / name
    for filename in REQUIRED:
        if not (folder / filename).is_file():
            raise SystemExit(f"No report: waiting for {folder / filename}")
    config = json.loads((folder / "config.json").read_text())
    best = json.loads((folder / "best_summary.json").read_text())
    series = [json.loads(line) for line in (folder / "validation.jsonl").read_text().splitlines() if line.strip()]
    train = rows(folder / "train.csv")
    frames = rows(folder / "best_validation.csv")
    assert config["pilot"] == best["pilot"] == pilot
    assert train and series and frames and best in series
    assert max(series, key=lambda x:(x["patient_macro_dice"], -x["epoch"])) == best
    assert all(not x["test_scored"] and x["pilot"] == pilot for x in series)
    assert all(math.isfinite(float(r[k])) for r in train for k in ("loss","bce","soft_dice","focal_tversky","lr"))
    assert [int(r["step"]) for r in train] == list(range(1, len(train)+1))
    assert all(r["split"] == "validation" and 0 <= float(r[m]) <= 1 for r in frames for m in METRICS)
    assert len({r["filename"] for r in frames}) == len(frames) == best["validation_images"]
    assert len({r["pid"] for r in frames}) == best["validation_patients"]
    return config, best, series, train, {r["filename"]:r for r in frames}


def curves(path, title, xlabel, x, lines, ylabel, bounds):
    colors=["#17658a","#ae492b","#398366","#7555a8"]
    svg=ET.Element("svg", xmlns="http://www.w3.org/2000/svg",width="900",height="445",viewBox="0 0 900 445")
    def add(tag, txt=None, **attrs):
        el=ET.SubElement(svg,tag,{k.replace("_","-"):str(v) for k,v in attrs.items()})
        el.text=txt
    def text(a,b,label,size=14,anchor="start"):
        add("text",label,x=a,y=b,font_family="Arial, sans-serif",font_size=size,text_anchor=anchor,fill="#182938")
    lo,hi=bounds
    X=lambda v:80+700*(v-x[0])/max(1,x[-1]-x[0])
    Y=lambda v:333-246*(v-lo)/(hi-lo)
    add("title",title)
    add("rect",width=900,height=445,fill="white")
    text(32,32,title,22)
    text(32,57,ylabel,14)
    for i in range(6):
        v=lo+i*(hi-lo)/5
        add("line",x1=80,y1=Y(v),x2=780,y2=Y(v),stroke="#dce4eb")
        text(69,Y(v)+5,f"{v:.2f}",12,"end")
    for v in sorted({x[0],x[-1],*(x[i] for i in range(0,len(x),max(1,len(x)//4)))}):
        text(X(v),355,str(v),12,"middle")
    text(430,382,xlabel,14,"middle")
    for j,(label,values) in enumerate(lines.items()):
        color=colors[j]
        add("polyline",points=" ".join(f"{X(a):.2f},{Y(b):.2f}" for a,b in zip(x,values)),fill="none",stroke=color,stroke_width=2)
        if len(x)<=10:
            for a,b in zip(x,values):
                add("circle",cx=X(a),cy=Y(b),r=4,fill=color)
        add("line",x1=82+190*j,y1=411,x2=108+190*j,y2=411,stroke=color,stroke_width=3)
        text(116+190*j,416,label,13)
    ET.ElementTree(svg).write(path,encoding="utf-8",xml_declaration=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-pilot",action="store_true",help="Validate existing pilot schema without writing results")
    args=parser.parse_args()
    if args.check_pilot:
        load_run("lora_pilot",True)
        print("Pilot schema verified; no reporting outputs written.")
        return
    config,best,series,train,adapted=load_run("lora_validation",False)
    rconfig,rbest,rseries,rtrain,repeat=load_run("lora_repeat",False)
    frozen_config,frozen=read_run("small_validation")
    proof=RUNS/"lora-determinism.txt"
    if not proof.is_file():
        raise SystemExit(f"No report: waiting for {proof}")
    assert proof.read_text(encoding="utf-8-sig").strip()
    assert config["split_sha256"] == rconfig["split_sha256"] == frozen_config["split_sha256"]
    assert config["baseline_checkpoint_sha256"] == rconfig["baseline_checkpoint_sha256"] == frozen_config["checkpoint_sha256"]
    assert frozen.keys() == adapted.keys() == repeat.keys()
    for k in frozen:
        assert all(frozen[k][f]==adapted[k][f]==repeat[k][f] for f in ("pid","subclass","split"))
    masks=sum(adapted[k]["mask_sha256"]==repeat[k]["mask_sha256"] for k in adapted)
    scores=sum(all(float(adapted[k][m])==float(repeat[k][m]) for m in METRICS) for k in adapted)
    assert masks==scores==len(adapted)
    labels={p:f"P{i+1}" for i,p in enumerate(sorted({r["pid"] for r in adapted.values()}))}
    patients,frames,summaries=[],[],[]
    for name,run,c in (("Frozen Small",frozen,frozen_config),("Fine-tuned Small",adapted,best)):
        groups=defaultdict(list)
        for i,k in enumerate(sorted(run),1):
            row=run[k]
            groups[labels[row["pid"]]].append(row)
            frames.append(dict(model=name,image=f"F{i:02}",patient=labels[row["pid"]],subclass=row["subclass"],
                               **{m:float(row[m]) for m in METRICS}))
        ps=[dict(model=name,patient=p,frames=len(rs),**{m:mean(float(v[m]) for v in rs) for m in METRICS})
            for p,rs in sorted(groups.items())]
        patients.extend(ps)
        stats={**{f"patient_macro_{m}":mean(r[m] for r in ps) for m in METRICS},
               **{f"image_mean_{m}":mean(float(r[m]) for r in run.values()) for m in METRICS}}
        assert all(abs(v-c[k])<1e-12 for k,v in stats.items())
        summaries.append(dict(model=name,images=len(run),patients=len(groups),**stats,peak_cuda_mib=c["peak_cuda_mib"]))
    paired=[dict(patient=x["patient"],frames=x["frames"],**{m+"_tuned_minus_frozen":y[m]-x[m] for m in METRICS})
            for x,y in zip(patients[:len(labels)],patients[len(labels):])]
    destination=OUT/"stage02_central_lora"
    destination.mkdir(parents=True,exist_ok=True)
    for name,table in (("summary",summaries),("per_image",frames),("per_patient",patients),("paired_patient_deltas",paired),
                       ("training_steps",train),("validation_epochs",series),
                       ("paired_summary",[dict(patients=len(paired),**{m+"_mean_delta":mean(r[m+"_tuned_minus_frozen"] for r in paired) for m in METRICS})])):
        write_csv(destination/(name+".csv"),table)
    # Reuse the stage 1 paired chart convention, but translate the labels and title.
    chart_rows=[{**r,"model":"Tiny" if r["model"]=="Frozen Small" else "Small"} for r in patients]
    chart=destination/"paired_patients.svg"
    figure(chart,chart_rows,["Tiny","Small"],"SAM 2.1 Hiera Small: frozen vs centralized LoRA")
    tree=ET.parse(chart)
    svg_text=list(tree.getroot().iter("{http://www.w3.org/2000/svg}text"))
    for entry in svg_text:
        entry.text={"Tiny":"Frozen Small","Small":"Fine-tuned Small"}.get(entry.text,entry.text)
    tree.write(chart,encoding="utf-8",xml_declaration=True)
    keys={"Composite":"loss","BCE":"bce","Soft Dice":"soft_dice","Focal Tversky":"focal_tversky"}
    losses={label:[float(row[key]) for row in train] for label,key in keys.items()}
    curves(destination/"training_loss.svg","Centralized SAM 2LoRA training loss","Optimizer step",[int(r["step"]) for r in train],
           losses,"Loss (raw per step)",(0,max(max(v) for v in losses.values())*1.05+1e-8))
    curves(destination/"validation_scores.svg","Centralized LoRA validation scores","Epoch",[int(r["epoch"]) for r in series],
           {m.upper():[float(r[f"patient_macro_{m}"]) for r in series] for m in METRICS},
           "Patient-macro overlap (validation only)",(0,1))
    (destination/"run_settings.json").write_text(json.dumps(dict(frozen=frozen_config,training=config,repeat=rconfig,
        best=best,repeat_best=rbest),indent=2),encoding="utf-8")
    (destination/"reproducibility.json").write_text(json.dumps(dict(images=len(adapted),identical_mask_hashes=masks,
        identical_dice_iou_pairs=scores,selected_epoch=best["epoch"],repeat_epoch=rbest["epoch"],
        local_determinism_check=proof.read_text(encoding="utf-8-sig").strip()),indent=2),encoding="utf-8")
    (destination/"README.md").write_text(
        "# Stage 2: centralized SAM 2.1 Small LoRA\n\n"
        "Same validation frames and reference-derived box prompts as the frozen Small baseline. This is prompted delineation, "
        "not automatic lesion detection. The held-out test partition remains unscored. The checkpoint was selected on this same "
        "validation set; paired differences are descriptive, not independent test performance. Each patient contributes equally to macro "
        "Dice and IoU. Training curves are raw logged steps; validation curves are cohort-level means by epoch. Timing is not "
        "compared because the trainer does not log matched per-frame prediction latency. Training peak CUDA allocation is not "
        "directly comparable with inference peak or total device memory. P/F codes are anonymized report identifiers.\n\n"
        "Method: [IEEE SAM2LoRA](https://doi.org/10.1109/ICMLA66185.2025.00039), [author code](https://github.com/sayanmndl/SAM2LoRA), "
        "[Meta SAM 2](https://github.com/facebookresearch/sam2), [CystoDS](https://doi.org/10.1038/s41597-026-06887-z). "
        "Settings, reference commit, and changes from the original study are in run_settings.json; see ../../EVIDENCE.md for more context.\n",
        encoding="utf-8")
    print(f"Verified and wrote stage 2 reporting outputs: {destination}")

if __name__=="__main__":
    main()


