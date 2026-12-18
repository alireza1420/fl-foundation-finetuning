# Centralized SAM 2.1 / CystoDS

Open this directory in VS Code. Project installs, caches, data, checkpoints and runs live under E:. The virtual environment uses the existing system CPython 3.12 interpreter.

## Step 1: Segmentation given lesion location

- Source: [CystoDS paper](https://doi.org/10.1038/s41597-026-06887-z), [OSF release](https://osf.io/xvdhy/). The paper benchmarks classification, not segmentation.
- Scope: 421 annotated malignant white-light frames in the pinned metadata; no blue-light frames, benign frames, anatomy, bubbles or unannotated negatives. These are lesion ROIs in malignant-class images, not proof of every masked pixel's pathology or automatic detection.
- Hold out patients using the documented pid, not random frames. Seed 17, approximately 70/15/15 by patient. This is a new fixed split, not the paper's classification split. Fail on exact duplicate pixels across partitions. Keep test scores locked while choosing models.
- Meta [SAM 2.1](https://github.com/facebookresearch/sam2), frozen tiny checkpoint initially, with per-frame boxes from verified reference masks. Related published comparisons use [expert box prompts for SAM2](https://www.sciencedirect.com/science/article/pii/S3050577125000568) and [reference-mask-derived boxes in endoscopy for MedSAM](https://www.sciencedirect.com/science/article/pii/S2589004226026362). Our prompt protocol is oracle, not automated segmentation.
- Compare Dice and IoU on the same images and prompts, with patient-macro scores so patients with many frames do not dominate. Keep per-frame predictions as hashes for exact rerun checks. Do not compare directly to scores from other modalities/datasets or a different prompt protocol.

## Step 1.5: Evaluate alternatives under the same protocol

A paired Tiny/Small comparison within SAM 2.1 used the same validation split; Small was selected for its higher patient-macro Dice, not assumed best among all foundation models. [A surgical endoscopy benchmark](https://doi.org/10.1038/s44484-025-00002-2) is relevant background but not an IEEE/Elsevier method authorization or a CystoDS comparator.

## Stage gates and published methods

2. Fine-tune centrally only once the frozen baseline passes. The [Elsevier SAM2 study](https://doi.org/10.1016/j.ejrai.2025.100034) used end-to-end SAM2.1 Base+ with eight frames and four A100s, not an exact reproducible protocol for this 6 GB laptop. [Sam2Rad](https://doi.org/10.1016/j.compbiomed.2025.109725) tested a lightweight trainable prompt network while freezing SAM modules, in ultrasound. It is a published option for the separate automatic-prompt task, not proof on cystoscopy. [PE-MedSAM2](https://doi.org/10.1109/TBME.2026.3731109) concerns MedSAM2, not vanilla SAM2. No untested method is selected as best.
3. Normal FL only after a matched central result. CystoDS is single-site; report any patient-disjoint experimental clients as simulated, never hospitals.
4. Federated foundation-model adaptation only after a comparable central and ordinary FL baseline. For automatic semantic segmentation, freeze the protocol without reference-derived prompts at prediction time.
5. Improvements must trace to an eligible publication and be compared under matched data, compute and communication conditions.

## Commands

From the VS Code PowerShell terminal in this folder:

    .\.venv\Scripts\python.exe -B download_cystods.py
    .\.venv\Scripts\python.exe -B baseline.py --model tiny --limit 3 --run tiny_pilot
    .\.venv\Scripts\python.exe -B baseline.py --model tiny --run tiny_validation

The predictor exits if CUDA is unavailable. The CPU handles only file I/O, annotation rasterization and metric aggregation. A run is complete only if the corresponding summary.json exists.


## Article outputs and run status
- article_results/stage01_frozen_sam2: verified metrics, run settings, and reproducibility.
- article_results/stage01_5_checkpoint_comparison: matched Tiny–Small table and paired patient plots.
- Stage 2 sources, exact methodological choices, and limits: EVIDENCE.md and references.bib.
- train_lora.py uses only the frozen baseline split, with training on train patients and selection on validation patients. See runs/lora-overnight.log and per-run train.csv / validation.jsonl for progress. Article tables and figures go under article_results/stage02_central_lora after verified completion.
- Full stage 2 finished only when runs/stage2-complete.txt exists. Do not treat pilot runs, intermediate metrics or references as full results. Stage 3 and later stages use independent outputs.

- Stage 3: see FL_EVIDENCE.md, fedavg.py, runs/fedavg-overnight.log, and article_results/stage03_plain_fedavg after successful completion. The simulated clients all come from one site. Check runs/stage3-complete.txt before interpreting results.


- Stage 4: article_results/stage04_federated_lora compares dense FedAvg with matched rank-16 adapter-only FedAvg.
- Stage 5: article_results/stage05_rank_comparison compares ranks 16 and 8. Both ranks were studied by Mandal et al., IEEE ICMLA (2025), DOI 10.1109/ICMLA66185.2025.00039; see FL_EVIDENCE.md for the communication gap, matched comparison, and remaining external-validation limitations.
- Held-out test: score_locked_test.py compares the same five pre-specified saved models without tuning on test. Results, when complete, are in article_results/heldout_oracle_test. Do not select or tune a model based on the test numbers.
- All stages in this folder are box-prompted, binary delineation on malignant white-light CystoDS frames. They do not measure automatic lesion localization or benign/normal false positives. CystoDS comes from one site: simulated clients are not hospitals. Future unprompted or external-site studies require a separate evaluation protocol.

## Published files

This repository contains the experiment code, methodology, and references. All experiment outputs, raw inputs, clinical annotations, and weights are excluded. Obtain CystoDS from the official release and follow its terms.
