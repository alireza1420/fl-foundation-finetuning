"""Centralized, frozen SAM 2.1: oracle-box mask baseline on real CystoDS images."""
import argparse
import base64
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
from statistics import mean
import time

# Set this before CUDA is initialized; fail rather than use nondeterministic ops.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
from PIL import Image, ImageDraw
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

ROOT = Path(__file__).resolve().parent
SEED = 17
META_SHA256 = "789eb367917a64e2f5ee163b83fce81041edb3b22f8659897b8e7ac6ca0ce6b5"
META_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_mask(path, size, image_name):
    """Rasterize LabelMe polygons; reject unsupported or ambiguous annotations."""
    annotation = json.loads(path.read_text(encoding="utf-8-sig"))
    width, height = size
    # The published release includes legacy LabelMe JSON: no shape_type or size.
    # In that format, recover dimensions from the embedded reference image.
    if "imageWidth" in annotation and "imageHeight" in annotation:
        annotation_size = (annotation["imageWidth"], annotation["imageHeight"])
    else:
        with Image.open(io.BytesIO(base64.b64decode(annotation["imageData"]))) as embedded:
            annotation_size = embedded.size
    if annotation_size != size:
        raise ValueError(f"Image and annotation dimensions disagree: {path.name}")
    if Path(annotation["imagePath"]).name.lower() != image_name.lower():
        raise ValueError(f"Annotation filename does not match image: {path.name}")
    shapes = annotation["shapes"]
    labels = {shape["label"].strip().casefold() for shape in shapes}
    # These are both tumor polygons in the official malignant CystoDS subset.
    if not labels or not labels <= {"tumor", "flat tumor"}:
        raise ValueError(f"Unexpected annotation labels {sorted(labels)}: {path.name}")
    mask = Image.new("1", size)
    draw = ImageDraw.Draw(mask)
    for shape in shapes:
        points = np.asarray(shape["points"], dtype=float)
        if (shape.get("shape_type", "polygon") != "polygon" or len(points) < 3
                or points.shape[1:] != (2,) or not np.isfinite(points).all()
                or (points < 0).any() or (points > [width, height]).any()):
            raise ValueError(f"Invalid or unsupported annotation polygon: {path.name}")
        draw.polygon([tuple(p) for p in points], fill=1)
    target = np.asarray(mask, dtype=bool)
    if not target.any():
        raise ValueError(f"Empty mask: {path.name}")
    return target, " + ".join(sorted(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tiny", "small"], default="tiny")
    parser.add_argument("--limit", type=int, help="Validation-only development check; never a benchmark.")
    parser.add_argument("--run", required=True, help="New folder name inside runs/.")
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in {".", ".."}:
        parser.error("--run must be a simple folder name")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is mandatory; CPU segmentation will not run.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Math attention keeps comparisons on the same deterministic PyTorch path.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)

    data = ROOT / "data"
    metadata = data / "cystods.csv"
    if file_hash(metadata) != META_SHA256:
        raise ValueError("CystoDS metadata does not match pinned OSF version.")
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["json"] == "1" and r["class"] == "Malignant" and r["modality"] == "WLC"]
    patients = sorted({r["pid"] for r in rows})
    if len(patients) < 10 or not all(p.isdigit() for p in patients):
        raise ValueError("Stable, non-empty patient identifiers are required.")
    if len({r["filename"] for r in rows}) != len(rows):
        raise ValueError("Duplicate images in pinned metadata.")
    random.Random(SEED).shuffle(patients)
    val_start, test_start = round(0.70 * len(patients)), round(0.85 * len(patients))
    membership = {p: ("train" if i < val_start else "validation" if i < test_start else "test")
                  for i, p in enumerate(patients)}
    split = [{"filename": r["filename"] + ".png", "pid": r["pid"], "subclass": r["subclass"],
              "split": membership[r["pid"]]} for r in sorted(rows, key=lambda x: x["filename"])]
    chosen = [r for r in split if r["split"] == "validation"]
    chosen = chosen[:args.limit] if args.limit is not None else chosen

    hashes = {(row["folder"], row["name"]): row["sha256"]
              for row in json.loads((data / "verified_files.json").read_text())}
    # Detect exact duplicate pixel arrays across patient splits before evaluation.
    pixel_splits = {}
    annotations = Counter()
    for row in split:
        name = row["filename"]
        ann = Path(name).with_suffix(".json").name
        for folder, file in (("images", name), ("segmentations", ann)):
            if file_hash(data / folder / file) != hashes[(folder, file)]:
                raise ValueError(f"OSF file hash mismatch: {file}")
        with Image.open(data / "images" / name) as raw:
            image = raw.convert("RGB")
            pixel_id = (image.size, hashlib.sha256(image.tobytes()).hexdigest())
            previous = pixel_splits.setdefault(pixel_id, row["split"])
            if previous != row["split"]:
                raise ValueError("Exact duplicate pixels span partitions; audit before training.")
            _, label = read_mask(data / "segmentations" / ann, image.size, name)
            annotations[label] += 1
    print(f"Verified annotations: {dict(annotations)}", flush=True)

    out = ROOT / "runs" / args.run
    out.mkdir(parents=True, exist_ok=False)
    with (out / "split.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(split[0]))
        writer.writeheader()
        writer.writerows(split)

    checkpoint = ROOT / "checkpoints" / f"sam2.1_hiera_{args.model}.pt"
    config = f"configs/sam2.1/sam2.1_hiera_{args.model[0]}.yaml"
    model = build_sam2(config, str(checkpoint), device="cuda", apply_postprocessing=False)
    model.requires_grad_(False)
    predictor = SAM2ImagePredictor(model)
    by_patient = defaultdict(list)
    metrics = []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for i, row in enumerate(chosen, 1):
            name = row["filename"]
            with Image.open(data / "images" / name) as raw:
                image = raw.convert("RGB")
            target, _ = read_mask(data / "segmentations" / Path(name).with_suffix(".json"),
                                  image.size, name)
            y, x = np.where(target)
            box = np.array([x.min(), y.min(), x.max(), y.max()], dtype=np.float32)
            torch.cuda.synchronize()
            started = time.perf_counter()
            predictor.set_image(np.array(image))
            masks, _, _ = predictor.predict(box=box, multimask_output=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            prediction = masks[0].astype(bool)
            intersection = np.count_nonzero(prediction & target)
            dice = 2 * intersection / (prediction.sum() + target.sum())
            iou = intersection / np.count_nonzero(prediction | target)
            metrics.append({**row, "dice": float(dice), "iou": float(iou), "seconds": elapsed,
                            "mask_sha256": hashlib.sha256(prediction.tobytes()).hexdigest()})
            by_patient[row["pid"]].append((float(dice), float(iou)))
            if i % 10 == 0 or i == len(chosen):
                print(f"GPU validation: {i}/{len(chosen)}", flush=True)

    with (out / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    report = {
        "prompt": "ground-truth-derived box; oracle evaluation, not automatic segmentation",
        "model": args.model, "model_config": config, "checkpoint_sha256": file_hash(checkpoint),
        "upstream_commit": META_COMMIT, "dataset_sha256": META_SHA256,
        "split_sha256": file_hash(out / "split.csv"), "seed": SEED,
        "split_images": dict(Counter(r["split"] for r in split)),
        "split_patients": dict(Counter(membership.values())),
        "scored_images": len(metrics), "scored_patients": len(by_patient),
        "validation_only": True, "pilot": args.limit is not None,
        "image_mean_dice": mean(x["dice"] for x in metrics),
        "image_mean_iou": mean(x["iou"] for x in metrics),
        "patient_macro_dice": mean(mean(x[0] for x in v) for v in by_patient.values()),
        "patient_macro_iou": mean(mean(x[1] for x in v) for v in by_patient.values()),
        "gpu": torch.cuda.get_device_name(), "pytorch": torch.__version__,
        "cuda": torch.version.cuda, "python": os.sys.version,
        "median_seconds": float(np.median([x["seconds"] for x in metrics])),
        "peak_cuda_mib": torch.cuda.max_memory_allocated() / (1024**2),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

