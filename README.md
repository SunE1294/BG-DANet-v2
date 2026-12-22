# BG-DANet v2

Code for **BG-DANet v2: A Boundary-Aware Framework for Breast Ultrasound Lesion Segmentation and Explainable Classification**.

[![GitHub](https://img.shields.io/badge/GitHub-BG--DANet--v2-181717?logo=github)](https://github.com/SunE1294/BG-DANet-v2)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebooks-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)

**Repository:** https://github.com/SunE1294/BG-DANet-v2

## What this code does

Breast ultrasound images often contain weak lesion boundaries, speckle, low contrast and non-anatomical overlays. This study evaluates a joint segmentation and classification model designed to delineate breast lesions and distinguish benign from malignant lesions.

It does six things:

1. **Prepares ultrasound images.** Standardizes images and lesion masks to 224 × 224 pixels, detects text and caliper overlays, applies targeted inpainting, and uses paired image–mask augmentation.
2. **Learns boundary-aware segmentation.** A ResNet-34 encoder and adaptive boundary-guided skip refinement (ABRGA) combine attention-based and edge-conditioned features, with explicit edge and intermediate segmentation supervision.
3. **Compares lesion-guided and global-only classification.** The lesion-guided regional classification head (LPCH) combines global features with soft descriptors of the lesion core, boundary, perilesional band and posterior region. Independently trained with-mask and without-mask modes isolate the comparison of the complete regional pathway.
4. **Benchmarks segmentation.** Compares the proposed model with Attention U-Net, U-Net++, DeepLabV3+, FPN and PSPNet on the same fixed BUS-BRA partition.
5. **Tests external transfer and component contributions.** Evaluates the fixed BUS-BRA-trained models on eligible BUSI images without fine-tuning, and examines six component-removal variants.
6. **Examines model explanations.** Uses Grad-CAM++, Score-CAM and grouped SHAP, together with ABRGA mixing maps and localization and insertion/deletion metrics.

The main internal result: BG-DANet v2 with mask achieved **89.14% Dice, 81.82% IoU and 11.51 px HD95**, with **91.98% case-level accuracy and 95.78% AUROC** on the held-out BUS-BRA cases. On BUSI, mask guidance increased sensitivity from 75.60% to 88.04%, but accuracy fell from 78.60% to 76.74%.

**Research use only.** This project is not a clinically validated diagnostic system and must not be used for diagnosis or patient-care decisions.

## What the model is

| Component | Configuration |
|---|---|
| Encoder | ResNet-34 |
| Input | 3 × 224 × 224, replicated grayscale channels |
| Decoder | Four spatial scales with ABRGA-refined skip connections |
| Boundary supervision | Explicit edge prediction and boundary loss |
| Auxiliary supervision | Two intermediate segmentation heads |
| Regional classification | LPCH: core, boundary, perilesional and posterior soft regions |
| Reliability cues | Mask entropy, final–auxiliary decoder agreement and mask occupancy |
| Classifier | 768 input features, 256 hidden units, ReLU, dropout 0.3, two output logits |
| Classification modes | Independently trained global-only (without mask) and region-guided (with mask) |
| Inference | Predicted masks only; no ground-truth mask guidance |

ABRGA learns a spatial mixture of attention and boundary-conditioned skip features. The LPCH modulation weights are learned from prediction-dependent cues; neither these weights nor the ABRGA mixing map are calibrated clinical confidence estimates.

## Where the data comes from

Obtain datasets directly from their original sources and follow the relevant access, licence and data-use conditions.

| Dataset | Role and size | Source |
|---|---|---|
| BUS-BRA | 1,875 images from 1,064 cases (722 benign, 342 malignant); development and internal evaluation | [Zenodo](https://doi.org/10.5281/zenodo.8231412) |
| BUSI | 780 source images; 645 eligible lesion images retained for zero-shot external evaluation (436 benign, 209 malignant) | [Data in Brief dataset article](https://doi.org/10.1016/j.dib.2019.104863) |

The official BUS-BRA K5P case-group assignments define a fixed case-disjoint holdout:

| Partition | Official folds | Images | Cases |
|---|---|---:|---:|
| Training | 3–5 | 1,114 | 639 |
| Validation | 2 | 385 | 213 |
| Internal test | 1 | 376 | 212 |
| External BUSI | Independent dataset | 645 | Not available |

The reported experiment is **one fixed holdout**, not pooled five-fold cross-validation. BUSI normal images were excluded; only benign and malignant lesion images are evaluated. Multiple reference masks were united where applicable. Patient identifiers were not available for BUSI, so external classification is evaluated at image level.

## Running it

The experiments were developed in GPU-enabled Kaggle notebooks rather than as a single local command-line pipeline. The steps below apply once the notebooks have been uploaded. Some experiments depend on checkpoints or preprocessing outputs from earlier notebooks.

### Environment

The manuscript documents Python, PyTorch, OpenCV, Keras-OCR 0.9.3 and segmentation-models-pytorch 0.5.0 for the relevant experiments. A GPU-enabled Kaggle environment was used. The complete pinned environment and repository-level installation command have not been verified.

### Run the experiments

1. Open the [GitHub repository](https://github.com/SunE1294/BG-DANet-v2) and select the notebook for the intended experiment.
2. Open it in Kaggle and attach the original BUS-BRA dataset. Attach BUSI when running external evaluation.
3. Select the GPU runtime and check the notebook's setup cells, expected paths and package versions.
4. Run preprocessing before model training; retain the generated image/mask cache, split metadata and normalization parameters.
5. Run the segmentation warm-up and joint-training experiments. Retain selected checkpoints for both classification modes.
6. Run internal evaluation, followed by external evaluation, ablation experiments and explainability analysis, supplying the required checkpoints and outputs.
7. Preserve generated metrics, predictions and figures for comparison with the manuscript.

Do not assume that an evaluation notebook trains a model or that all notebooks run independently. Follow the input and checkpoint instructions in the notebook itself.

## Experimental setup

| Setting | Configuration |
|---|---|
| Optimizer | AdamW |
| Encoder learning rate | 0.0001 |
| Remaining parameters | 0.0003 |
| Weight decay | 0.0001 |
| Microbatch / accumulation | 8 / 2 |
| Mixed precision | Enabled |
| Gradient clipping | Norm 5 |
| Segmentation warm-up | 20 epochs; 5-epoch LR warm-up followed by cosine decay |
| Joint training | Up to 30 epochs; patience 10 |
| Checkpoint selection | Validation Dice for warm-up; mean of validation Dice and case-level AUROC for joint stage |
| Classification threshold | 0.5 |

Both classification modes begin from the same segmentation warm-up checkpoint and are then trained independently. Teacher masks may be used during joint training of the with-mask mode, but not in validation or inference. The reported training runs do not use a fixed random seed and are not averages over repeated initializations.

## Experiments

| Experiment | What it measures |
|---|---|
| Segmentation benchmarks | Internal lesion overlap and boundary accuracy under a common case-disjoint partition |
| With-mask vs without-mask | Contribution of the complete regional classification pathway |
| Zero-shot BUSI evaluation | Transfer to a separate dataset with unchanged thresholds and no fine-tuning |
| Component ablation | Removal of ABRGA, edge supervision, mask guidance, reliability gate, boundary region or class weighting |
| Explainability analysis | Attribution localization and perturbation-based faithfulness |
| Training behavior | Joint loss, validation Dice and validation case-level AUROC |

## Main results

### Internal segmentation on BUS-BRA

| Model | Dice (%) ↑ | IoU (%) ↑ | HD95 (px) ↓ |
|---|---:|---:|---:|
| Attention U-Net | 87.90 | 79.83 | 11.87 |
| U-Net++ | 88.40 | 80.46 | 11.95 |
| DeepLabV3+ | 88.54 | 80.72 | **10.88** |
| FPN | 87.86 | 79.72 | 11.66 |
| PSPNet | 82.65 | 72.10 | 12.86 |
| BG-DANet v2 (with mask) | **89.14** | **81.82** | 11.51 |

### Internal classification on BUS-BRA (212 cases)

| Mode | Accuracy (%) | AUROC (%) | AUPRC (%) | Macro-F1 (%) | Precision (%) | Sensitivity (%) | Specificity (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Without mask | 91.04 | 95.20 | 92.74 | 89.68 | 86.57 | 85.29 | 93.75 |
| With mask | **91.98** | **95.78** | **93.70** | **90.83** | **86.96** | **88.24** | **93.75** |

### Zero-shot BUSI external segmentation (645 images)

| Mode | Dice (%) | IoU (%) | HD95 (px) | Empty predictions |
|---|---:|---:|---:|---:|
| Without mask | 69.12 | 59.71 | 42.39 | 1 |
| With mask | 70.22 | 61.19 | 40.58 | 7 |

### Zero-shot BUSI external classification (645 images)

| Mode | Accuracy (%) | AUROC (%) | AUPRC (%) | Macro-F1 (%) | Precision (%) | Sensitivity (%) | Specificity (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Without mask | 78.60 | 86.20 | 78.81 | 76.55 | 64.49 | 75.60 | 80.05 |
| With mask | 76.74 | 87.88 | 78.14 | 75.81 | 59.55 | 88.04 | 71.33 |

Mask guidance improves internal performance on multiple metrics, but does not uniformly improve external classification. HD95 is measured on the resized image grid in pixels, excluding undefined distances for empty masks. Classification is case-level for BUS-BRA and image-level for BUSI.

## Repository layout

The workflow is notebook-based. At README preparation, the [GitHub repository](https://github.com/SunE1294/BG-DANet-v2) was empty. Upload the experiment notebooks and their documented dependencies before using this README as a run guide. Once uploaded, use the repository file list for exact filenames and versions.

The logical notebook groups are:

- Dataset preparation and preprocessing
- ResNet-34 segmentation baselines
- BG-DANet v2 training and internal evaluation
- Zero-shot BUSI external evaluation
- Component-wise ablation
- Explainable AI and result visualization

The list above describes experimental dependencies, not a verified filesystem tree.

## Reproducibility and limitations

- The BUS-BRA split is fixed and case-disjoint. Internal classification scores are pooled across available views of a case.
- BUSI is external only; no external fine-tuning or threshold calibration was used.
- Potential BUSI near-duplicate pairs were flagged by perceptual hashing but were not manually adjudicated.
- Overlay removal is automated; residual annotations may remain.
- Ablation variants are individual training runs, and some components are nested.
- XAI evaluates selected cases/images, not the full population, and attribution does not demonstrate clinical reasoning.
- Report both favorable and unfavorable results; the models are not validated for clinical deployment.

## Citation

If using this work, cite the associated manuscript:

> BG-DANet v2: A Boundary-Aware Framework for Breast Ultrasound Lesion Segmentation and Explainable Classification.

Repository: https://github.com/SunE1294/BG-DANet-v2

Formal publication details should be added by the authors once available.

## License

A repository-level code licence was not confirmed from the supplied manuscript. Check the repository for a licence and comply with its terms. Until a licence is confirmed, do not assume permission to redistribute or reuse the code. Dataset licences and access conditions are separate.
