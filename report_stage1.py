"""Regenerate article-ready, descriptive Stage 1 and 1.5 results."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from collections import defaultdict
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUT = ROOT / "article_results"
BASE = OUT / "stage01_frozen_sam2"
COMPARE = OUT / "stage01_5_checkpoint_comparison"
NAMES = ("tiny_validation", "tiny_repeat", "small_validation")
METRICS = ("dice", "iou")


def read_run(name):
    path = RUNS / name
    config = json.loads((path / "summary.json").read_text())
    with (path / "per_image.csv").open(newline="") as stream:
        images = list(csv.DictReader(stream))
    assert hashlib.sha256((path / "split.csv").read_bytes()).hexdigest() == config["split_sha256"]
    assert config["validation_only"] and not config["pilot"]
    assert all(r["split"] == "validation" for r in images)
    assert len({r["filename"] for r in images}) == len(images) == config["scored_images"]
    assert len({r["pid"] for r in images}) == config["scored_patients"]
    return config, {r["filename"]: r for r in images}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(path, patients, names, title):
    """Show every patient rather than hide the small sample in aggregate bars."""
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="920", height="475", viewBox="0 0 920 475")
    def add(tag, txt=None, **attrs):
        el = ET.SubElement(svg, tag, {k.replace("_", "-"):str(v) for k,v in attrs.items()})
        el.text = txt
    add("title", title)
    add("rect", width=920, height=475, fill="white")
    def text(x,y,label,size=14,anchor="start",fill="#182938"):
        add("text",label,x=x,y=y,font_family="Arial, sans-serif",font_size=size,text_anchor=anchor,fill=fill)
    text(32,34,title,22)
    text(32,57,"CystoDS validation | 37 images, 7 patients | Reference-derived box prompts",14)
    patients_ids = sorted({r["patient"] for r in patients})
    colors = {"Tiny":"#17658a", "Small":"#ae492b"}
    for index, metric in enumerate(METRICS):
        left = 73 + index*440
        xs = {p:left+48+44*i for i,p in enumerate(patients_ids)}
        text(left,91,metric.upper() + " per patient",17)
        for t in range(6):
            value=t/5
            y=371-258*value
            add("line",x1=left,y1=y,x2=left+341,y2=y,stroke="#dce4eb")
            text(left-10,y+5,f"{value:.1f}",12,"end")
        for p in patients_ids:
            text(xs[p],394,p,12,"middle")
            vals = {r["model"]:r[metric] for r in patients if r["patient"]==p}
            if len(names)==2:
                add("line",x1=xs[p]-5,y1=371-258*vals[names[0]],x2=xs[p]+5,y2=371-258*vals[names[1]],stroke="#8b9cab")
            for j,name in enumerate(names):
                add("circle",cx=xs[p]+(j*10-5 if len(names)==2 else 0),cy=371-258*vals[name],r=5,fill=colors[name])
        for j,name in enumerate(names):
            add("circle",cx=left+5+115*j,cy=422,r=5,fill=colors[name])
            text(left+17+115*j,427,name,13)
    text(32,457,"Patient values average frames within patient. Validation only; the test set was not scored.",12)
    ET.ElementTree(svg).write(path,encoding="utf-8",xml_declaration=True)


def main():
    conf, data = zip(*(read_run(name) for name in NAMES))
    a, repeat, b = data
    assert a.keys() == repeat.keys() == b.keys()
    for c in conf:
        for key in ("split_sha256", "dataset_sha256", "seed", "prompt", "upstream_commit"):
            assert c[key] == conf[0][key]
    assert conf[0]["checkpoint_sha256"] == conf[1]["checkpoint_sha256"]
    identities = ("pid", "subclass", "split")
    assert all(a[k][f] == repeat[k][f] == b[k][f] for k in a for f in identities)
    same_mask = sum(a[k]["mask_sha256"] == repeat[k]["mask_sha256"] for k in a)
    same_scores = sum(all(float(a[k][m]) == float(repeat[k][m]) for m in METRICS) for k in a)
    assert same_mask == same_scores == len(a)
    codes = {p:f"P{i+1}" for i,p in enumerate(sorted({r["pid"] for r in a.values()}))}
    for folder in (BASE,COMPARE):
        folder.mkdir(parents=True,exist_ok=True)
    patients, summary, frames = [], [], []
    for model, images, c in (("Tiny",a,conf[0]),("Small",b,conf[2])):
        groups = defaultdict(list)
        for i,k in enumerate(sorted(images),1):
            row=images[k]
            groups[codes[row["pid"]]].append(row)
            frames.append(dict(model=model,image=f"F{i:02}",patient=codes[row["pid"]],subclass=row["subclass"],
                               dice=row["dice"],iou=row["iou"],seconds=row["seconds"]))
        rows = [dict(model=model,patient=p,frames=len(rs),**{m:mean(float(r[m]) for r in rs) for m in METRICS})
                for p,rs in sorted(groups.items())]
        patients.extend(rows)
        stats = {f"patient_macro_{m}":mean(r[m] for r in rows) for m in METRICS}
        stats.update({f"image_mean_{m}":mean(float(r[m]) for r in images.values()) for m in METRICS})
        assert all(abs(v-c[k])<1e-12 for k,v in stats.items())
        summary.append(dict(model=model,images=len(images),patients=len(groups),**stats,
                            median_frame_seconds=median(float(r["seconds"]) for r in images.values()),
                            peak_cuda_mib=c["peak_cuda_mib"]))
    paired=[dict(patient=x["patient"],frames=x["frames"],**{m+"_small_minus_tiny":y[m]-x[m] for m in METRICS})
            for x,y in zip(patients[:len(codes)],patients[len(codes):])]
    for folder,names,configs in ((BASE,["Tiny"],conf[:2]),(COMPARE,["Tiny","Small"],conf)):
        for name,rows in (("summary",summary),("patient_metrics",patients),("image_metrics",frames)):
            write_csv(folder/(name+".csv"),[r for r in rows if r["model"] in names])
        figure(folder/"patient_metrics.svg",patients,names,"Frozen SAM 2.1: "+("Tiny baseline" if folder==BASE else "Tiny vs Small"))
        (folder/"run_settings.json").write_text(json.dumps(configs,indent=2),encoding="utf-8")
        (folder/"README.md").write_text(
            "# " + ("Stage 1: frozen SAM 2.1 Tiny" if folder==BASE else "Stage 1.5: matched Tiny/Small checkpoint comparison") +
            "\n\nPredictions used one reference-derived bounding box per image. This is prompted delineation, not automatic lesion finding. "
            "Clinical interpretation and external generalization are not established. The 51 held-out test images were not scored. "
            "The 37 validation images represent 7 patients. Patient macro weights patients equally; image mean weights each frame equally. "
            "The SVG shows every patient; no significance test or population inference is claimed. Paired deltas, where provided, are Small minus Tiny. "
            "GPU timing is measured end to end around prediction, not a standardized inference-speed benchmark. Peak CUDA allocation is PyTorch allocated memory, not total device use. "
            "P and F codes are local report pseudonyms; correspondence is preserved across checkpoints. "
            f"Tiny reproducibility check: {same_mask}/{len(a)} prediction SHA-256 hashes and {same_scores}/{len(a)} image Dice/IoU pairs matched exactly. "
            "This is deterministic replay on this machine, not cross-hardware reproducibility.\n\n"
            "Sources: [CystoDS](https://doi.org/10.1038/s41597-026-06887-z), [OSF release](https://osf.io/xvdhy/), "
            "[SAM 2](https://github.com/facebookresearch/sam2). CystoDS published classification scores are not segmentation comparators. For peer-reviewed prompted SAM 2 evaluation, see [Dong et al., IEEE TBME](https://doi.org/10.1109/TBME.2026.3653267). This is methodological precedent, not a CystoDS score comparator. The Meta commit and checkpoint hashes are in run_settings.json. See the project EVIDENCE.md for the related literature and stage gates.\n",
            encoding="utf-8")
    write_csv(COMPARE/"paired_patient_deltas.csv",paired)
    write_csv(COMPARE/"paired_summary.csv",[dict(patients=len(paired),**{m+"_mean_delta": mean(r[m+"_small_minus_tiny"] for r in paired) for m in METRICS})])
    (BASE/"reproducibility.json").write_text(json.dumps(dict(images=len(a),identical_mask_hashes=same_mask,
        identical_dice_iou_pairs=same_scores,split_sha256=conf[0]["split_sha256"]),indent=2),encoding="utf-8")
    print(f"Verified {len(a)} images ({len(codes)} patients); wrote CSV, JSON, SVG, and README reports to {OUT}")

if __name__ == "__main__":
    main()


