"""Federated SAM2LoRA on simulated, patient-disjoint clients."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import mean

from train_lora import ROOT, SEED, file_hash, validate, LoRALinear
from fedavg import client_step, copy_weights
import numpy as np
import torch
from torch import nn
from sam2.build_sam import build_sam2
from sam2.utils.transforms import SAM2Transforms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--rank", type=int, choices=[8, 16], default=16)
    args = parser.parse_args()
    if args.rounds < 1 or Path(args.run).name != args.run or args.run in {".", ".."}:
        parser.error("Use positive rounds and a simple run name.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("CUDA with bfloat16 is required; CPU fallback prohibited.")
    if not (ROOT / "runs" / "stage3-complete.txt").is_file():
        raise SystemExit("Plain FedAvg must be verified before adapter federation.")
    if args.rank == 8 and not (ROOT / "runs" / "stage4-complete.txt").is_file():
        raise SystemExit("Verify standard rank-16 adapter FL before the rank-8 comparison.")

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
    names = []
    for name, layer in list(model.named_modules()):
        encoder = name.startswith("image_encoder.") and name.endswith(".attn.qkv")
        decoder = (name.startswith("sam_mask_decoder.transformer.") and "attn" in name
                   and name.rsplit(".", 1)[-1] in {"q_proj", "k_proj", "v_proj", "out_proj"})
        if isinstance(layer, nn.Linear) and (encoder or decoder):
            parent, key = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), key, LoRALinear(layer, args.rank).cuda())
            names.append(name)
    if not any(n.startswith("image_encoder.") for n in names) or not any(
            n.startswith("sam_mask_decoder.") for n in names):
        raise RuntimeError("Adapter placement does not match the centralized method.")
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
        "method": "FedAvg over SAM2LoRA A/B matrices; original weights frozen",
        "rank": args.rank, "alpha": 2 * args.rank, "dropout": 0.1, "lora_modules": names,
        "adaptation_source": "10.1109/ICMLA66185.2025.00039",
        "adapter_federation_precedent": "10.1109/TBME.2026.3730634",
        "model": "SAM 2.1 Hiera Small", "base_sha256": file_hash(weights),
        "split_sha256": file_hash(split), "seed": SEED, "pilot": args.pilot,
        "rounds": 1 if args.pilot else args.rounds, "local_epochs": 1,
        "client_type": "patient-disjoint simulated clients within a single site",
        "client_patients": {str(k): v for k, v in Counter(membership.values()).items()},
        "client_frames": [len(c) for c in clients],
        "parameters_shared": sum(p.numel() for p in params.values()),
        "bytes_per_client_each_direction": bytes_per_direction,
        "byte_scope": "trainable parameter tensors only; excludes overhead and shared preload",
        "train_amp": "bfloat16", "validation_precision": "float32",
        "gpu": torch.cuda.get_device_name(), "pytorch": torch.__version__,
        "oracle_prompts": True, "test_scored": False,
    }
    dense = ROOT / "runs" / "fedavg_validation"
    dense_config = json.loads((dense / "config.json").read_text())
    for key in ("base_sha256", "split_sha256", "seed", "client_frames", "client_patients"):
        if config[key] != dense_config[key]:
            raise RuntimeError(f"Unmatched ordinary FedAvg configuration: {key}")
    if not args.pilot and config["rounds"] != dense_config["rounds"]:
        raise RuntimeError("Use the same number of rounds as plain FedAvg.")
    with (dense / "clients.csv").open(newline="", encoding="utf-8") as file:
        dense_membership = {r["patient_id"]: int(r["client"]) for r in csv.DictReader(file)}
    if membership != dense_membership:
        raise RuntimeError("Simulated client assignments differ from Stage 3.")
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
            model.eval()
            for layer in model.modules():
                if isinstance(layer, LoRALinear):
                    layer.dropout.train()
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

