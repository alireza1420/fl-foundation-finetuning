"""Centralized CystoDS adaptation of IEEE SAM2LoRA; requires the frozen baseline."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import random
from statistics import mean

# Import baseline first: it configures deterministic cuBLAS before importing torch.
from baseline import ROOT, SEED, file_hash, read_mask
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.utils.transforms import SAM2Transforms

PAPER = "10.1109/ICMLA66185.2025.00039"
AUTHOR_COMMIT = "1f98a239461d0823a0949bb8e347387ab23d6e17"


class LoRALinear(nn.Module):
    """Persist only the low-rank A/B matrices; original weights stay frozen."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.randn(base.in_features, rank) / rank**0.5)
        self.lora_B = nn.Parameter(torch.zeros(rank, base.out_features))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return self.base(x) + 2.0 * self.dropout((x @ self.lora_A) @ self.lora_B)


def image_and_mask(row):
    filename = row["filename"]
    with Image.open(ROOT / "data" / "images" / filename) as raw:
        image = np.array(raw.convert("RGB"))
    h, w = image.shape[:2]
    name = Path(filename).with_suffix(".json")
    mask, _ = read_mask(ROOT / "data" / "segmentations" / name, (w, h), filename)
    yy, xx = np.where(mask)
    box = np.array([xx.min(), yy.min(), xx.max(), yy.max()], dtype=np.float32)
    return image, mask, box


def validate(model, rows):
    model.eval()
    predictor = SAM2ImagePredictor(model)
    results = []
    with torch.inference_mode():
        for row in rows:
            image, mask, box = image_and_mask(row)
            predictor.set_image(image)
            pred, _, _ = predictor.predict(box=box, multimask_output=False)
            pred = pred[0].astype(bool)
            hit = np.count_nonzero(pred & mask)
            results.append({**row, "dice": float(2 * hit / (pred.sum() + mask.sum())),
                            "iou": float(hit / np.count_nonzero(pred | mask)),
                            "mask_sha256": hashlib.sha256(pred.tobytes()).hexdigest()})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--pilot", action="store_true", help="Three training updates only.")
    args = parser.parse_args()
    if args.epochs < 1 or Path(args.run).name != args.run or args.run in {".", ".."}:
        parser.error("Use positive epochs and a simple run folder name.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is mandatory; no CPU segmentation.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This training protocol requires CUDA bfloat16.")
    if not (ROOT / "runs" / "stage1-complete.txt").is_file():
        raise SystemExit("Complete and verify the frozen baseline first.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    baseline = ROOT / "runs" / "small_validation"
    baseline_report = json.loads((baseline / "summary.json").read_text())
    split = baseline / "split.csv"
    assert file_hash(split) == baseline_report["split_sha256"]
    with split.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    train = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    assert {r["pid"] for r in train}.isdisjoint(r["pid"] for r in validation)
    weights = ROOT / "checkpoints" / "sam2.1_hiera_small.pt"
    assert file_hash(weights) == baseline_report["checkpoint_sha256"]

    model = build_sam2(baseline_report["model_config"], str(weights),
                       device="cuda", apply_postprocessing=False)
    model.requires_grad_(False)
    # Match the author's code: fused Hiera QKV and decoder attention projections.
    adapter_names = []
    for name, layer in list(model.named_modules()):
        encoder = name.startswith("image_encoder.") and name.endswith(".attn.qkv")
        decoder = (name.startswith("sam_mask_decoder.transformer.") and "attn" in name
                   and name.rsplit(".", 1)[-1] in {"q_proj", "k_proj", "v_proj", "out_proj"})
        if isinstance(layer, nn.Linear) and (encoder or decoder):
            parent, key = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), key, LoRALinear(layer, 16).cuda())
            adapter_names.append(name)
    if not any(x.startswith("image_encoder.") for x in adapter_names) or not any(
            x.startswith("sam_mask_decoder.") for x in adapter_names):
        raise RuntimeError("LoRA targets not found in both encoder and decoder.")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=3e-4, betas=(0.9, 0.999))
    lr = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=1000)
    transforms = SAM2Transforms(resolution=model.image_size, mask_threshold=0)
    out = ROOT / "runs" / args.run
    out.mkdir(exist_ok=False)
    config = {
        "paper_doi": PAPER, "reference_commit": AUTHOR_COMMIT,
        "baseline_checkpoint_sha256": file_hash(weights), "split_sha256": file_hash(split),
        "seed": SEED, "model": "SAM 2.1 Hiera Small", "rank": 16, "alpha": 32,
        "dropout": 0.1, "batch_size": 1, "train_amp": "bfloat16",
        "validation_precision": "float32", "pilot": args.pilot, "epochs": args.epochs,
        "trainable_parameters": sum(p.numel() for p in params), "lora_modules": adapter_names,
        "changes_from_paper": "Small instead of Large; 1024 Meta transforms, box-only prompts, no augmentations, low-resolution loss, batch one and reduced CystoDS training budget.",
        "checkpoint_selection": "highest validation patient-macro Dice, ties earliest",
        "gpu": torch.cuda.get_device_name(), "pytorch": torch.__version__,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    # Zero-initialized adapters must leave the published baseline predictions unchanged.
    initial = validate(model, validation[:3])
    with (baseline / "per_image.csv").open(newline="", encoding="utf-8") as f:
        baseline_masks = {r["filename"]: r["mask_sha256"] for r in csv.DictReader(f)}
    if any(row["mask_sha256"] != baseline_masks[row["filename"]] for row in initial):
        raise RuntimeError("Untrained LoRA does not match the frozen Small baseline.")

    best = -1.0
    updates = 0
    gen = random.Random(SEED)
    torch.cuda.reset_peak_memory_stats()
    with (out / "train.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "epoch", "loss", "bce", "soft_dice", "focal_tversky", "lr"])
        for epoch in range(1, args.epochs + 1):
            order = list(train)
            gen.shuffle(order)
            model.eval()  # Keep the pretrained stack in inference mode.
            for layer in model.modules():
                if isinstance(layer, LoRALinear):
                    layer.dropout.train()
            for row in (order[:3] if args.pilot else order):
                image, mask, box = image_and_mask(row)
                x = transforms(image).unsqueeze(0).cuda()
                coords = transforms.transform_boxes(torch.tensor(box, device="cuda"),
                                                     normalize=True, orig_hw=mask.shape)
                labels = torch.tensor([[2, 3]], dtype=torch.int, device="cuda")
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    feature_dict = checkpoint(model.forward_image, x, use_reentrant=False)
                    _, feats, _, sizes = model._prepare_backbone_features(feature_dict)
                    if model.directly_add_no_mem_embed:
                        feats[-1] = feats[-1] + model.no_mem_embed
                    features = [f.permute(1, 2, 0).reshape(1, -1, *hw)
                                for f, hw in zip(feats, sizes)]
                    sparse, dense = model.sam_prompt_encoder(points=(coords, labels),
                                                              boxes=None, masks=None)
                    logits, _, _, _ = model.sam_mask_decoder(
                        image_embeddings=features[-1], high_res_features=features[:-1],
                        image_pe=model.sam_prompt_encoder.get_dense_pe(),
                        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                        multimask_output=False, repeat_image=False)
                logits = logits.float()
                y = torch.tensor(mask, device="cuda", dtype=torch.float32)[None, None]
                y = F.interpolate(y, size=logits.shape[-2:], mode="nearest")
                prob = logits.sigmoid()
                tp = (prob * y).sum()
                fn = ((1 - prob) * y).sum()
                fp = (prob * (1 - y)).sum()
                bce = -(y * (prob + 1e-6).log() + (1 - y) * (1 - prob + 1e-6).log()).mean()
                dice_loss = 1 - (2 * tp + 1) / (prob.sum() + y.sum() + 1)
                tversky_loss = (1 - (tp + 1) / (tp + 0.7 * fn + 0.3 * fp + 1)).pow(0.75)
                loss = bce + dice_loss + tversky_loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss; stop without evaluating.")
                loss.backward()
                if updates == 0:
                    gradients = [p.grad for p in params if p.grad is not None]
                    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                        raise RuntimeError("Missing or non-finite LoRA gradients.")
                    if not any(torch.count_nonzero(g) for g in gradients):
                        raise RuntimeError("LoRA adapters received only zero gradients.")
                optimizer.step()
                updates += 1
                writer.writerow([updates, epoch, loss.item(), bce.item(), dice_loss.item(),
                                 tversky_loss.item(), optimizer.param_groups[0]["lr"]])
                stream.flush()
                lr.step()
                if updates == 1 or updates % 25 == 0:
                    print(f"GPU update={updates} epoch={epoch} loss={loss.item():.4f}", flush=True)

            results = validate(model, validation[:3] if args.pilot else validation)
            by_patient = defaultdict(list)
            for row in results:
                by_patient[row["pid"]].append(row)
            macro_dice = mean(mean(r["dice"] for r in v) for v in by_patient.values())
            macro_iou = mean(mean(r["iou"] for r in v) for v in by_patient.values())
            report = {"epoch": epoch, "step": updates, "pilot": args.pilot,
                      "patient_macro_dice": macro_dice, "patient_macro_iou": macro_iou,
                      "image_mean_dice": mean(r["dice"] for r in results),
                      "image_mean_iou": mean(r["iou"] for r in results),
                      "validation_patients": len(by_patient), "validation_images": len(results),
                      "peak_cuda_mib": torch.cuda.max_memory_allocated() / 1024**2,
                      "test_scored": False}
            with (out / "validation.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(report) + "\n")
            if macro_dice > best:
                best = macro_dice
                torch.save({n: p.detach().cpu() for n, p in model.named_parameters()
                            if p.requires_grad}, out / "best_lora.pt")
                with (out / "best_validation.csv").open("w", newline="", encoding="utf-8") as f:
                    val_writer = csv.DictWriter(f, fieldnames=list(results[0]))
                    val_writer.writeheader()
                    val_writer.writerows(results)
                (out / "best_summary.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
            if args.pilot:
                break
    (out / "complete.txt").write_text("Completed without scoring the test set.\n")


if __name__ == "__main__":
    main()

