"""Score pre-specified saved models once on the same locked CystoDS test set.

Never select a checkpoint or tune hyperparameters with this split.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

# Import trainer first; it sets deterministic CUDA environment via baseline.
from train_lora import ROOT, file_hash, validate, LoRALinear
import torch
from torch import nn
from sam2.build_sam import build_sam2
from report_stage1 import write_csv

BASE = ROOT / "runs" / "small_validation"
WEIGHTS = ROOT / "checkpoints" / "sam2.1_hiera_small.pt"
RUNS = ROOT / "runs"
OUT = ROOT / "article_results" / "heldout_oracle_test"
# Fixed list. Central uses validation-selected best; FL always uses round 3.
MODELS = [
    ("Frozen Small", None, None),
    ("Centralized LoRA", "lora_validation/best_lora.pt", 16),
    ("Dense FedAvg", "fedavg_validation/server_latest.pt", None),
    ("Federated LoRA rank 16", "fed_lora_validation/server_latest.pt", 16),
    ("Federated LoRA rank 8", "fed_lora_rank8/server_latest.pt", 8),
]


def main():
    if not (RUNS / "stage5-complete.txt").is_file() or not (RUNS / "lora-determinism.txt").is_file():
        raise SystemExit("Stages 2–5 must be verified before touching the locked test set.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is mandatory; no CPU inference.")
    if OUT.exists():
        raise SystemExit("The held-out output already exists; preserve the first evaluation.")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(17)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)

    baseline = json.loads((BASE / "summary.json").read_text())
    split = BASE / "split.csv"
    split_hash, base_hash = file_hash(split), file_hash(WEIGHTS)
    assert split_hash == baseline["split_sha256"] and base_hash == baseline["checkpoint_sha256"]
    with split.open(newline="", encoding="utf-8") as file:
        partitions = list(csv.DictReader(file))
    test = [r for r in partitions if r["split"] == "test"]
    test_patients = {r["pid"] for r in test}
    assert len(test) == 51 and len(test_patients) == 7
    assert test_patients.isdisjoint(r["pid"] for r in partitions if r["split"] != "test")
    model_hashes = {label: file_hash(RUNS / saved) if saved else base_hash
                    for label, saved, _ in MODELS}
    ids = {p: f"T{i+1}" for i, p in enumerate(sorted(test_patients))}
    image_order = {row["filename"]: f"F{i+1:02}" for i, row in enumerate(test)}
    summary, patients, images = [], [], []

    for label, saved, rank in MODELS:
        config = json.loads((RUNS / Path(saved).parent / "config.json").read_text()) if saved else baseline
        assert config["split_sha256"] == split_hash
        assert config.get("baseline_checkpoint_sha256", config.get("base_sha256", base_hash)) == base_hash
        if saved and "/server_latest" in saved:
            series = (RUNS / Path(saved).parent / "round_metrics.jsonl").read_text().splitlines()
            assert len(series) == 3 and json.loads(series[-1])["round"] == 3
        model = build_sam2(baseline["model_config"], str(WEIGHTS), device="cuda",
                           apply_postprocessing=False)
        model.requires_grad_(False)
        if rank:
            assert config["rank"] == rank
            for name in config["lora_modules"]:
                parent, key = name.rsplit(".", 1)
                layer = model.get_submodule(name)
                assert isinstance(layer, nn.Linear)
                setattr(model.get_submodule(parent), key, LoRALinear(layer, rank).cuda())
            keys = {n for n, _ in model.named_parameters()
                    if n.endswith(("lora_A", "lora_B"))}
        elif saved:
            keys = {n for n, _ in model.named_parameters()
                    if n.startswith(("image_encoder.", "sam_mask_decoder."))
                    and n != "image_encoder.trunk.pos_embed"}
        if saved:
            state = torch.load(RUNS / saved, map_location="cpu", weights_only=True)
            assert state.keys() == keys, f"Checkpoint keys do not match {label}"
            returned = model.load_state_dict(state, strict=False)
            assert not returned.unexpected_keys

        per_image = validate(model, test)
        by_patient = defaultdict(list)
        for row in per_image:
            group = ids[row["pid"]]
            by_patient[group].append(row)
            images.append({"model": label, "patient": group, "image": image_order[row["filename"]],
                           "dice": row["dice"], "iou": row["iou"]})
        ps = [{"model": label, "patient": group, "frames": len(data),
               **{m: mean(x[m] for x in data) for m in ("dice", "iou")}}
              for group, data in sorted(by_patient.items())]
        patients.extend(ps)
        record = {"model": label, "images": len(test), "patients": len(ids),
                  **{f"patient_macro_{m}": mean(x[m] for x in ps) for m in ("dice", "iou")},
                  **{f"image_mean_{m}": mean(x[m] for x in per_image) for m in ("dice", "iou")}}
        summary.append(record)
        print(json.dumps(record), flush=True)
        del model
        if saved:
            del state

    OUT.mkdir(parents=True, exist_ok=False)
    for name, records in (("summary", summary), ("per_patient", patients), ("per_image", images)):
        write_csv(OUT / f"{name}.csv", records)
    (OUT / "run_settings.json").write_text(json.dumps({
        "split_sha256": split_hash, "weights_sha256": model_hashes,
        "prompts": "Bounding boxes derived from reference masks; not automatic detection",
        "gpu": torch.cuda.get_device_name(), "pytorch": torch.__version__,
        "note": "The fixed test set was not used for training or model selection.",
    }, indent=2))
    (OUT / "README.md").write_text(
        "# Held-out CystoDS oracle-box test\n\nSingle-site, seven patients and 51 images. "
        "Checkpoints fixed before scoring; central best selected on validation, federated methods use round 3. "
        "Report these as exploratory prompted lesion delineation results, not automatic detection, "
        "cross-site generalization, or noninferiority. No further tuning should use these test results. "
        "See FL_EVIDENCE.md and references.bib in the workspace root.\n", encoding="utf-8")


if __name__ == "__main__":
    main()

