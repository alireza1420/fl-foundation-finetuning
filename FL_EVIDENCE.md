# Federated literature and open questions

The entries below separate published methods or observations from gaps the authors discuss. No gap is treated as proof of a new method, and none authorizes an architectural change by itself.

| Source | What was actually evaluated or reviewed | Author-stated limitation or future work | Boundary for our experiment |
|---|---|---|---|
| McMahan et al., [FedAvg, AISTATS 2017](https://proceedings.mlr.press/v54/mcmahan17a.html); also discussed in the [Elsevier medical-imaging FL review](https://www.sciencedirect.com/science/article/pii/S1546144022002812) | Sample-weighted iterative model averaging on decentralized learning benchmarks (not CystoDS). | Communication is a central constraint. | Use ordinary weighted averaging; measure bytes in both directions. Local AdamW is a clearly declared difference from original local SGD. |
| [Federated Learning for Histopathological Image Segmentation, IEEE](https://ieeexplore.ieee.org/abstract/document/11711506) | The available abstract describes a simulated-client comparison of FedAvg, FedProx and FedOptimizer with conventional segmentation models on EBHI-Seg. | Full-text future-work section not verified. Do not infer it from the abstract. | Supports ordinary FedAvg as a segmentation comparator, not a cystoscopy or SAM 2 result. |
| [Federated Learning in Medical Imaging: Part II, Elsevier](https://www.sciencedirect.com/science/article/pii/S1546144022002812) | Review: explains aggregation, privacy risks, data heterogeneity and communication costs. Not a new training benchmark. | Discusses distribution shifts over time, including changes in patient profiles and disease mix, and the need for models that handle these changes. Warns that model updates alone do not guarantee privacy. | A single-site simulation measures algorithm behavior on this partition, not multi-hospital or temporal robustness. No privacy claim. |
| Wu et al., [FedSAM-3D, IEEE TBME](https://doi.org/10.1109/TBME.2026.3730634) | Reports adapter-only federated transfer with frozen SAM-Med3D in multi-centre 3D medical segmentation. | Full-text future-work section not verified. | Relevant to which parameters to communicate at Stage 4. Different architecture, modality and institutional evidence. Not an accuracy target or a validated CystoDS improvement. |

## Stage 3 implementation record

Four simulated clients, assigned by patient from the existing 32 train patients. Never select by test results. All clients train locally from the same shared global state in each round. The server averages tensors with weights proportional to the number of frames processed. Evaluate the final round on the same validation patients, images and oracle boxes used earlier.

Plain comparator: train the Small model image encoder and mask decoder without adding adapters; freeze prompt and video components. The single spatial background positional embedding is also fixed because PyTorch 2.7 lacks a deterministic CUDA backward kernel for its bicubic resize. Do not turn determinism off or use CPU for segmentation. The original weights, pre-processing, loss, folds and GPU are otherwise matched to Stage 2 as documented. A contrast between Stage 2 LoRA and Stage 3 dense weights changes both the optimization scope and how training is organized, so it cannot isolate the effect of FL.

Hardware/format pilots are not article results. Keep validation/test distinct. CystoDS only demonstrates single-site simulated FL in this setup; a real multi-site test and automatic lesion prompts are separate requirements, not claimed research findings.


## Stage 4: federated fine-tuning of the same SAM 2.1 Small

The published IEEE SAM2LoRA method supplies the central adapter placements and rank-16 architecture; IEEE FedSAM-3D supplies an independent precedent for exchanging only adapted weights while freezing the pre-trained backbone (it is not the same backbone or dataset). Stage 4 averages the A and B tensors directly by training-image count. This is a plain adapter FedAvg comparator, not a reconstruction of the FedSAM-3D adapter. Record trainable weight bytes sent in both directions. Use the same simulated clients, image order, oracle-box validation cohort, local AdamW schedule and three rounds as the dense FedAvg run. Initialize from the original frozen checkpoint, not from already centralized fine-tuned weights.

## Stage 5 pre-specified experiment: adapter-rank ablation

Gap: communication cost was a central concern in the original FedAvg work and the Elsevier medical imaging FL review. IEEE SAM2LoRA's rank ablation used 8, 16, 32 and 64 and did not find one rank consistently best across retinal tasks. This does not establish a good rank for federated cystoscopy. Test the already-published rank 8 against rank 16 while holding all other selections fixed (alpha follows the article's 2×rank scaling so effective factor stays 2). The primary contrast is final-round patient-average Dice and the change in aggregate transmitted tensor bytes; report paired IoU, per-patient differences, all round metrics, and GPU memory as secondary outcomes. Halving tensor bytes is mechanically expected, but accuracy may improve, stay close, or fall. Do not use a raw positive difference as proof of superiority or select a threshold post hoc. A single split with seven validation patients, one seed, and four same-site simulated clients remains exploratory. The held-out test is unscored and automatic prompting is a different task.

