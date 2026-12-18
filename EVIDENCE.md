# Evidence register

## Direct task context, not direct numerical baselines

- **FFB-Former**, Elsevier, https://doi.org/10.1016/j.bspc.2025.108761. White-light bladder tumor segmentation, but evaluated on BC-DB, not CystoDS. Do not rank it against prompted SAM 2 using published numbers.
- **BSU**, Elsevier, https://doi.org/10.1016/j.cmpb.2025.108645. Bladder-tumor segmentation and uncertainty; reported Dice 0.766 internal and 0.848 external on its own cystoscopy datasets. Different test data and workflow, so contextual only.
- **CystoDS**, https://doi.org/10.1038/s41597-026-06887-z, public data https://osf.io/xvdhy/. The paper used patient-level classification splits and did not publish a segmentation score. OSF pinned metadata provides pid and separates WLC from BLC. The selected cohort has 421 WLC frames, 46 patient IDs and two papillary subclasses. The planned seed-17 split is 32 train / 7 validation / 7 test patients, and 333 / 37 / 51 frames; image/hash audit must pass.
- **Prompted baseline precedent**: Elsevier article https://www.sciencedirect.com/science/article/pii/S3050577125000568 compares SAM2 and other foundation models with expert box prompts on prostate cancer metastasis CT. https://www.sciencedirect.com/science/article/pii/S2589004226026362 uses reference-derived box prompts for MedSAM in endoscopy. An oracle box gives away where the lesion is, not its contour. Only compare with prompted methods evaluated on the same examples and exact boxes.

## Central adaptation: candidates, not implemented

- https://doi.org/10.1016/j.ejrai.2025.100034: end-to-end SAM2.1 Base+, 1024 squared, eight-frame sequences, batch one, cosine over 80 epochs, 5e-6 base and 3e-6 vision rates, four A100 GPUs. The CT/MRI accuracy gain is not a forecast for our 6 GB GPU or cystoscopy.
- **Sam2Rad**, https://doi.org/10.1016/j.compbiomed.2025.109725: train prompt predictor only while freezing SAM modules; original results on bone ultrasound. This provides a published route to automatic prompting, not directly a CystoDS baseline or proven transfer.
- **LDS-Net**, https://www.sciencedirect.com/science/article/pii/S2667379726001002: LoRA for DINOv2 and frozen SAM2 shape priors in instrument segmentation. Do not cite this as evidence that LoRA in the SAM2 encoder itself works.
- **PE-MedSAM2**, IEEE https://doi.org/10.1109/TBME.2026.3731109: parameter-efficient MedSAM2 adaptation; distinct starting model. Verify exact adaptation and training details before reproducing.
- **IEEE polyp zero-shot automatic prompting**, https://ieeexplore.ieee.org/document/11058782: classifier localization cues plus detector and SAM2, evaluated on polyp videos. Useful precedent for separating automatic localization and segmentation. Do not claim comparable cystoscopy results.

## Later federated gates

- **Ordinary FL comparison**, IEEE https://ieeexplore.ieee.org/document/11711506: compares FedAvg, FedProx and FedOptimizer for histopathology segmentation with simulated clients. FedAvg is the plain starting comparator; not published CystoDS performance.
- **FedSAM-3D**, IEEE https://doi.org/10.1109/TBME.2026.3730634: aggregates adapters with a frozen SAM-Med3D backbone. This supports evaluating published adapter-only federated adaptation, but it does not establish a 2-D SAM2 architecture or multi-hospital CystoDS performance.
- Stage 5 starts only after the matched central and FL experiments are repeatable. Any architectural change needs a verified eligible publication and a controlled comparison. Clinical validation, privacy guarantees and external generalization are not implied.


- **SAM2LoRA**, IEEE https://ieeexplore.ieee.org/document/11471407, is the closest verified publication to vanilla SAM2 parameter-efficient tuning of 2D medical images: its abstract describes low-rank adapters in both the image encoder and mask decoder with fewer than 5% of the original trainable parameters, tested on retinal fundus segmentation. Obtain the full method before implementation; do not infer module names, rank, loss weights, learning rate, or prompt policy from the abstract. A 6 GB memory fit must be measured, not inferred from parameter count. Unlike the full-model CT/MRI protocol, this is a potentially practical candidate for our laptop; unlike Sam2Rad, it is adaptation of the segmentation model rather than training a separate prompt generator. Do not claim CystoDS performance.


Annotation audit: in this malignant image cohort, some official files contain both Tumor and Flat Tumor polygons. The binary foreground is the union of those two labels; any other label stops the run. The decision was made during data audit, before validation scoring.

## Central fine-tuning implementation record

Mandal, Karthikeyan and Paldhe, IEEE ICMLA 2025, https://doi.org/10.1109/ICMLA66185.2025.00039; [full author version](https://arxiv.org/html/2510.10288v1); [pinned author repository](https://github.com/sayanmndl/SAM2LoRA/tree/1f98a239461d0823a0949bb8e347387ab23d6e17). The paper used all attention projections, rank 16–32 as preferred in its reported ablations, alpha=2×rank, an equal combination of BCE, soft Dice and focal Tversky, and AdamW (1e-4, weight decay 3e-4). Its released encoder adapter wraps fused QKV, not a separate Hiera output projection; our code follows the released module placement and decoder adapters. The focal Tversky parameters (0.7 false-negative weight; exponent 0.75) and 0.1 adapter dropout come from the release. Code runs on the pinned original Meta architecture; only the LoRA matrices train.

Local adaptation, not exact reproduction: CystoDS, Hiera Small, single CUDA image, bfloat16 training with gradient checkpointing, original 1024 SAM preprocessing, loss on native 256 decoder logits, one fixed reference box, no augmentations, 3 epochs (999 updates) rather than the paper’s 20,000. Evaluation uses the same FP32 predictor, split and box prompts as frozen Small. Only train patients update weights. Validation selects the epoch, and test is not scored. A 3-step pilot completed on RTX 3060, peak allocated 3.46 GiB; its numbers are not article results. The planned second run repeats the same seed to test exact reproducibility, not to estimate between-seed variance.

At the FL stage, keep a separate literature table for each paper's explicit limitations, stated future work, assumptions, and the difference between author proposals and methods they actually evaluated. No architectural novelty is introduced solely because it appeared as future work.

