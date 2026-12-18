"""Plain FedAvg over spatial SAM 2.1 weights on simulated, patient-disjoint clients."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import mean

from train_lora import ROOT, SEED, file_hash, image_and_mask, validate
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from sam2.build_sam import build_sam2
from sam2.utils.transforms import SAM2Transforms


def client_step(model, row, transforms, optimizer):
    """Same image, box, and supervision pipeline used for centralized training."""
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
        raise RuntimeError("Non-finite local loss.")
    loss.backward()
    optimizer.step()
    return loss.item()


def copy_weights(params, state):
    with torch.no_grad():
        for name, tensor in params.items():
            tensor.copy_(state[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or Path(args.run).name != args.run or args.run in {".", ".."}:
        parser.error("Use positive rounds and a simple run name.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("CUDA with bfloat16 is required; CPU fallback prohibited.")
    if not (ROOT / "runs" / "stage2-complete.txt").is_file():
        raise SystemExit("The centralized fine-tuning gate has not passed.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)

    result = ROOT / "runs" / "small_validation"
    baseline = json.loads((result / "summary.json").read_text())
    split = result / "split.csv"
    weights = ROOT / "checkpoints" / "sam2.1_hiera_small.pt"
    assert file_hash(weights) == baseline["checkpoint_sha256"]
    assert file_hash(split) == baseline["split_sha256"]
    with split.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]

    # Split by patient, never by frame. These are four simulated clients at one site.
    patients = sorted({r["pid"] for r in train})
    generator = random.Random(SEED)
    generator.shuffle(patients)
    membership = {p: i % 4 for i, p in enumerate(patients)}
    clients = [[r for r in train if membership[r["pid"]] == i] for i in range(4)]
    if not all(clients) or set(membership) & {r["pid"] for r in rows if r["split"] != "train"}:
        raise RuntimeError("Empty client or patient leakage.")
    model = build_sam2(baseline["model_config"], str(weights),
                       device="cuda", apply_postprocessing=False)
    model.requires_grad_(False)
    model.image_encoder.requires_grad_(True)
    # Hold the checkpoint's bicubically resized positions fixed: the CUDA
    # backward kernel for this tensor is not deterministic in PyTorch 2.7.
    model.image_encoder.trunk.pos_embed.requires_grad_(False)
    model.sam_mask_decoder.requires_grad_(True)
    model.eval()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not all(p.is_cuda for p in params.values()):
        raise RuntimeError("Some trainable weights are not on CUDA.")
    transforms = SAM2Transforms(model.image_size, mask_threshold=0)
    # CPU aggregation only handles weight tensors; every image forward/backward is on GPU.
    state = {name: p.detach().cpu().clone() for name, p in params.items()}
    bytes_per_direction = sum(t.numel() * t.element_size() for t in state.values())
    out = ROOT / "runs" / args.run
    out.mkdir(exist_ok=False)
    config = {
        "method": "FedAvg, local AdamW over image encoder and mask decoder, no adapters",
        "determinism_exception": "Hiera trunk positional background tensor stays frozen to avoid nondeterministic bicubic CUDA backward; deterministic checks stay enabled.",
        "model": "SAM 2.1 Hiera Small", "base_sha256": file_hash(weights),
        "split_sha256": file_hash(split), "seed": SEED, "pilot": args.pilot,
        "rounds": 1 if args.pilot else args.rounds, "local_epochs": 1,
        "client_type": "patient-disjoint simulated clients within a single site",
        "client_patients": dict(Counter(membership.values())),
        "client_frames": [len(c) for c in clients],
        "parameters_shared": sum(p.numel() for p in params.values()),
        "bytes_per_client_each_direction": bytes_per_direction,
        "byte_scope": "trainable parameter tensors only; excludes overhead and shared preload",
        "train_amp": "bfloat16", "validation_precision": "float32",
        "gpu": torch.cuda.get_device_name(), "pytorch": torch.__version__,
        "oracle_prompts": True, "test_scored": False,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    with (out / "clients.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["patient_id", "client"])
        writer.writerows(sorted(membership.items()))

    torch.cuda.reset_peak_memory_stats()
    for round_index in range(1, config["rounds"] + 1):
        next_state = {n: torch.zeros_like(t) for n, t in state.items()}
        count = 0
        local_losses = []
        active = clients[:2] if args.pilot else clients
        for client, group in enumerate(active):
            copy_weights(params, state)
            optimizer = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=3e-4,
                                          betas=(0.9, 0.999), foreach=False)
            ordered = list(group)
            random.Random(SEED + 1000 * round_index + client).shuffle(ordered)
            if args.pilot:
                ordered = ordered[:1]
            losses = []
            for item in ordered:
                losses.append(client_step(model, item, transforms, optimizer))
            for name, param in params.items():
                next_state[name].add_(param.detach().cpu(), alpha=len(ordered))
            count += len(ordered)
            del optimizer
            local_losses.extend(losses)
            print(f"Round {round_index}, client {client}: {len(ordered)} GPU updates", flush=True)

        state = {n: t / count for n, t in next_state.items()}
        copy_weights(params, state)
        scores = validate(model, val[:3] if args.pilot else val)
        by_patient = defaultdict(list)
        for row in scores:
            by_patient[row["pid"]].append(row)
        metrics = {
            "round": round_index, "pilot": args.pilot, "training_frames": count,
            "client_count": len(active), "mean_local_train_loss": mean(local_losses),
            "validation_patients": len(by_patient), "validation_frames": len(scores),
            "patient_macro_dice": mean(mean(r["dice"] for r in group) for group in by_patient.values()),
            "patient_macro_iou": mean(mean(r["iou"] for r in group) for group in by_patient.values()),
            "image_mean_dice": mean(r["dice"] for r in scores),
            "image_mean_iou": mean(r["iou"] for r in scores),
            "up_bytes": bytes_per_direction * len(active), "down_bytes": bytes_per_direction * len(active),
            "peak_cuda_mib": torch.cuda.max_memory_allocated() / 1024**2,
        }
        with (out / "round_metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")
        with (out / f"validation_round_{round_index:02d}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(scores[0]))
            writer.writeheader()
            writer.writerows(scores)
        if not args.pilot:
            pending = out / "server.pending"
            torch.save(state, pending)
            pending.replace(out / "server_latest.pt")
        print(json.dumps(metrics), flush=True)
    (out / "complete.txt").write_text("Completed without scoring the test set.\n")


if __name__ == "__main__":
    main()

