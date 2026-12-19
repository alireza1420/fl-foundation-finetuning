# Milestone 1: reproducible method utilities

This source-only checkpoint publishes the deterministic controls and experiment-planning tools used in the CystoDS research workflow. It does not publish quantitative outcomes, clinical imagery, masks, patient manifests, trained adapters, or manuscript material. It is not proof of clinical or cross-site performance.

## Run locally

Requires Python 3.12. From this directory:

    python -m pip install -r requirements.txt
    python -B -m unittest -v test_client_selection_plan acquisition_corruptions curriculum_corruptions test_segmentation_audit_metrics
    python -B client_selection_plan.py --rank 8 --policy balanced --seed 113

The tests use only generated RGB arrays and synthetic client identifiers. No dataset, model weights, GPU, network call, or private run directory is needed after dependency installation.

## What's included

- **Acquisition controls.** Deterministic, RGB-only motion, defocus, exposure, color-gain, and JPEG controls. Per-frame seeds preserve the corruption realization across paired model comparisons while development role and severity select permitted conditions. No boxes or masks are passed to transforms.
- **Smoke/glare curriculum controls.** Synthetic photometric stress, not a simulator validated against clinical smoke or an assessment of label noise. The source copy contains no local image-preview entry point. User-supplied memberships passed to the implementation must be independently patient- and frame-disjoint.
- **Horizontal FL scheduler.** All-client participation, seeded uniform two-of-four sampling, and coverage-balanced participation with independent optional synthetic availability. Schedules are pre-dispatch and replayable. Adapter-only and explicitly configured inclusive control-byte budgets stay distinct. The scheduler neither reads images nor starts training.
- **Segmentation audit metrics.** Original-grid binary overlap and contour HD95 with explicit undefined/empty-contour handling. Outputs can be aggregated frame-first within patient and equally across patients; no real patient rows are bundled.
- **Tests.** Severity and shape checks, centered impulse/geometry behavior, round replay, forbidden-partition rejection, and byte-cap accounting. The budget values in the source are configured/model tensor arithmetic, not measured network traffic.

## Upstream protocol and limits

The existing repository's model code accompanies this checkpoint separately. The research setup uses frozen Meta SAM 2.1 Hiera Small with LoRA on selected image-encoder and decoder attention projections; reference-mask box prompts evaluate delineation given lesion location, not automatic detection. Compare using patient-disjoint development folds, patient-macro Dice and boundary F1, and independently audited dataset membership. Do not use the locked test set for training, calibration, or tuning. The four horizontal-FL clients are simulated patient groups within one dataset, not four hospitals.

- [CystoDS published dataset](https://doi.org/10.1038/s41597-026-06887-z), [official OSF files](https://osf.io/xvdhy/).
- [Meta SAM 2 pinned public source](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4); [upstream Small checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt). The public upstream checkpoint is referenced, not bundled.
- [SAM2LoRA paper](https://doi.org/10.1109/ICMLA66185.2025.00039), [FairFedCS](https://doi.org/10.1109/ICME55011.2023.00063), [FedDSS](https://doi.org/10.1016/j.ijmedinf.2024.105650): architecture and selection precedents, not results from this study.

Private fold manifests and their consumers, the generated Colab notebooks, ongoing training variants, manuscript sources, and result files are out of scope for this public snapshot.
