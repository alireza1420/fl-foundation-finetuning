"""Assemble the article overview from verified run reports, without rescoring."""
import csv
from html import escape
from pathlib import Path
from report_stage1 import write_csv
from xml.etree import ElementTree

root = Path(__file__).resolve().parent
article = root / "article_results"
heldout = article / "heldout_oracle_test"
if not (root / "runs" / "stage5-complete.txt").is_file() or not (heldout / "summary.csv").is_file():
    raise SystemExit("Waiting for completed validation and test artifacts.")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


paths = article / "stage05_rank_comparison" / "summary.csv"
ranks = {r["model"]: r for r in read(paths)}
plain = next(r for r in read(article / "stage04_federated_lora" / "summary.csv")
             if r["model"] == "Dense FedAvg")
central = read(article / "stage02_central_lora" / "summary.csv")
validation = {"Frozen Small": central[0], "Centralized LoRA": central[1],
              "Dense FedAvg": plain, "Federated LoRA rank 16": ranks["Rank 16"],
              "Federated LoRA rank 8": ranks["Rank 8"]}
table = []
for r in read(heldout / "summary.csv"):
    other = validation[r["model"]]
    amount = (int(other["total_up_bytes"]) + int(other["total_down_bytes"])
              if "total_up_bytes" in other else "")
    table.append({"model": r["model"], "validation_patient_macro_dice": other["patient_macro_dice"],
                  "validation_patient_macro_iou": other["patient_macro_iou"],
                  "test_patient_macro_dice": r["patient_macro_dice"],
                  "test_patient_macro_iou": r["patient_macro_iou"],
                  "total_weight_payload_bytes": amount})
write_csv(article / "experiment_overview.csv", table)

svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="420" viewBox="0 0 1000 420">',
       '<rect width="1000" height="420" fill="white"/>',
       '<g font-family="Arial,sans-serif" fill="#192533">',
       '<text x="30" y="41" font-size="26" font-weight="bold">Held-out CystoDS segmentation</text>',
       '<text x="30" y="69" font-size="15">Patient-average Dice and IoU; 7 patients, 51 images, reference-derived box prompts</text>']
for k, (metric, label) in enumerate((("test_patient_macro_dice", "Dice"), ("test_patient_macro_iou", "IoU"))):
    x = 225 + k * 375
    width = 300
    svg.append(f'<text x="{x}" y="106" font-size="18" font-weight="bold">{label}</text>')
    for i, row in enumerate(table):
        y = 130 + i * 48
        if k == 0:
            svg.append(f'<text x="30" y="{y+16}" font-size="15">{escape(row["model"])}</text>')
        value = float(row[metric])
        color = "#246f69" if "LoRA rank" in row["model"] else "#648095"
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="22" fill="#eaf0f2"/>')
        svg.append(f'<rect x="{x}" y="{y}" width="{width*value:.2f}" height="22" fill="{color}"/>')
        svg.append(f'<text x="{x+width+9}" y="{y+16}" font-size="15">{value:.3f}</text>')
    svg.append(f'<text x="{x}" y="375" font-size="13">0</text><text x="{x+width-10}" y="375" font-size="13">1</text>')
svg += ['<text x="30" y="403" font-size="13">Descriptive single-site results. Not automatic detection or cross-hospital validation.</text>', '</g></svg>']
file = heldout / "test_overview.svg"
file.write_text("\n".join(svg), encoding="utf-8")
ElementTree.parse(file)

nsvg = list(article.rglob("*.svg"))
for f in nsvg:
    ElementTree.parse(f)
print(f"Verified five overview rows and {len(nsvg)} report SVGs.")

