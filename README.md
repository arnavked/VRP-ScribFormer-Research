# VRP-ScribFormer on ACDC: Scribble-Supervised Cardiac MRI Segmentation

A PyTorch reproduction of **VRP-ScribFormer** (IEEE BIBM 2025) on the ACDC cardiac MRI dataset, with three extensions. Everything (data checks, model, training, evaluation, calibration, error analysis) is in one Kaggle notebook.

## In plain English

A doctor-quality heart segmentation (outlining the heart's chambers on an MRI) normally needs someone to **colour in every pixel**. That is slow. Here the model only gets a **few thin scribbles** (about 0.4 % of the pixels) and has to work out the rest.

This project rebuilds a research paper's method (VRP-ScribFormer) and adds three ideas of my own. It labels each MRI pixel as **background, right ventricle (RV), heart muscle (MYO) or left ventricle (LV)**.

### What the model produces

<p align="center">
<img src="assets/qualitative_results.png" width="760" alt="MRI, ground truth and model prediction"><br>
<em>Top: MRI slices. Middle: expert outline (ground truth). Bottom: what the model predicted. Colours: purple = background, blue = RV, green = muscle, yellow = LV.</em>
</p>

### A closer look at one test volume

<p align="center">
<img src="assets/error_analysis.png" width="820" alt="MRI, ground truth, prediction and error overlay"><br>
<em>Rows: MRI slice, expert outline, model prediction, and an error overlay. In the last row, green lines are the true boundary, magenta lines are the prediction, and red marks where they disagree. The disagreement is small and mostly along the edges.</em>
</p>

### How well it did (held-out test patients)

| Test set (30 volumes) | LV | RV | MYO | **Average Dice** |
|---|---|---|---|---|
| **This run** | 0.882 | 0.836 | 0.800 | **0.839** |
| Paper: ScribFormer | 0.922 | 0.871 | 0.871 | 0.888 |
| Paper: VRP-ScribFormer | 0.930 | 0.897 | 0.899 | 0.907 |

*Dice* measures overlap with the expert outline: 1.0 is perfect, 0 is none. This run is below the paper's numbers. My data split differs from the authors', so the comparison is only a rough guide.

<p align="center">
<img src="assets/dice_vs_paper.png" width="640" alt="Dice compared with the paper">
</p>

### The three ideas added on top of the paper
1. **Class-specific prototypes:** the model learns a separate "what RV / muscle / LV looks like" example instead of one blurry foreground example.
2. **Confidence-aware pseudo-labels:** the model's own guesses are used as extra training signal, but only where a slowly-updated copy of the model (the "EMA teacher") is confident.
3. **2.5D context:** the neighbouring slices above and below are given as extra input channels.

> **Status:** one completed run (seed 0). The comparison against plain hard pseudo-labels and the one-idea-at-a-time tests are **not run yet**, so this repo does **not** claim that any of the three ideas helps. See [Limitations](#limitations-and-what-this-does-not-show).

### Quick glossary
| Term | Meaning |
|---|---|
| **ACDC** | A public cardiac MRI dataset with expert outlines. |
| **Scribble supervision** | Training from a few strokes per structure instead of full masks. |
| **Pseudo-label** | The model's own prediction, reused as a training target for pixels that have no scribble. |
| **EMA teacher** | A copy of the model whose weights are a slow running average of the main model, so its guesses are steadier. |
| **Dice** | Overlap score between prediction and truth (higher is better). |
| **HD95** | Boundary distance error in pixels (lower is better). |
| **ECE** | How far the model's confidence is from its actual accuracy (lower is better). |

---

## Contents
1. [Pipeline overview](#pipeline-overview)
2. [Model architecture](#model-architecture)
3. [How the visual reference prototype works](#how-the-visual-reference-prototype-works)
4. [Training objective](#training-objective)
5. [Results](#results)
6. [Limitations and what this does not show](#limitations-and-what-this-does-not-show)
7. [How to run](#how-to-run)
8. [Implementation choices where the paper is silent](#implementation-choices-where-the-paper-is-silent)
9. [References](#references)

---

## Pipeline overview

*Read left to right: data goes in, gets checked and split by patient, trains the model, and is then tested on patients the model never saw.*

```mermaid
flowchart LR
    A[ACDC processed .h5<br/>from WSL4MIS<br/>2102 files, 100 patients] --> B[Audit<br/>label IDs and<br/>scribble vs GT agreement]
    B --> C[Patient-level split<br/>70 / 15 / 15<br/>seed 0]
    C --> D[Training set<br/>35 scribbled scans<br/>28 patients, 319 slices]
    C --> E[Val: 30 volumes]
    C --> F[Test: 30 volumes]
    D --> G[2.5D input<br/>prev / center / next slice<br/>+ flips, rotation, crop]
    G --> H[VRP-ScribFormer<br/>+ EMA teacher]
    H --> I[Validate every 5 epochs<br/>keep best teacher weights]
    E --> I
    I --> J[Test on held-out volumes<br/>3D Dice, HD95]
    F --> J
    J --> K[Calibration, reference<br/>sensitivity, error analysis]
```

## Model architecture

*You can skim this section: it is the technical detail. The key idea is two networks (CNN and Transformer) working side by side, helped by a "reference" example slice.*

Two parallel branches (a CNN and a Transformer) exchange features at every block. A frozen-backbone **Visual Reference Prototype (VRP)** encoder looks at a *reference* slice with scribbles and injects a "what an RV/MYO/LV looks like" signal into the Transformer branch. A **CSAM** side branch adds deep supervision. Trainable parameters: **19.7 M** (ResNet50 inside VRP is frozen).

```mermaid
flowchart TB
    X[Input: 3 channels<br/>slice z-1, z, z+1<br/>256 x 256] --> E1[E1 conv block]
    E1 --> E2[E2 stride 2] --> E3[E3 stride 4]
    E3 --> E4[E4 stride 8]
    E3 -->|patch embed 2x2| TOK[Transformer tokens<br/>32 x 32, dim 256]

    subgraph Coupled[CNN and Transformer coupling x4 blocks]
        direction LR
        CB[CNN block] <-->|1x1 conv + BN| TB[Transformer block]
    end
    E4 --> CB
    TOK --> TB

    E3 -.->|side output 3| M[Pseudo foreground mask<br/>1 - P background<br/>detached]
    M -.-> VRP
    REF[Reference slice<br/>+ scribble masks] --> VRP[VRP encoder<br/>sparse embedding S]
    X -->|center slice| VRP
    VRP -->|add S to tokens| TD[Transformer decoder<br/>3 x upsample]
    TB --> TD
    TD --> PT[Transformer head<br/>4-class logits]

    CB --> E5[E5 stride 16]
    E5 --> CD[CNN decoder<br/>U-Net style, skips E1-E3]
    CD --> PC[CNN head<br/>4-class logits]

    E1 --> C1[CSAM]
    E2 --> C2[CSAM]
    C1 --> S1[Side outputs 1-5]
    C2 --> S1
    E3 --> S1
    CB --> S1
    E5 --> S1

    PC --> FUSE[Fuse at test time<br/>0.5 x CNN + 0.5 x Transformer<br/>average over 3 references]
    PT --> FUSE
    FUSE --> OUT[Segmentation<br/>BG / RV / MYO / LV]
```

**CSAM** (channel and spatial attention module) multiplies a channel-attention vector by a spatial-attention map, smooths the product with a depthwise Gaussian blur (learnable sigma), and adds it back residually. It is applied to the two shallowest encoder levels.

## How the visual reference prototype works

The VRP encoder produces a similarity-weighted "sparse embedding" `S` that tells the segmenter which target features resemble the reference structures. My extension replaces the paper's single foreground prototype with **three class-specific prototypes**.

```mermaid
flowchart LR
    R[Reference slice] --> RB[Frozen ResNet50<br/>layers up to layer3<br/>stride 16, 1024 ch]
    T[Target slice] --> TB2[Frozen ResNet50<br/>same weights]
    RB --> RP[1x1 conv to 256 ch]
    TB2 --> TP[1x1 conv to 256 ch]
    SC[Reference scribbles<br/>RV / MYO / LV masks] --> PR
    RP --> PR[Masked average pooling<br/>one prototype per class]
    TP --> SIM[Cosine similarity of each<br/>target pixel to 3 prototypes<br/>softmax, temperature 0.1]
    PR --> SIM
    SIM --> PM[Target-conditioned<br/>prototype map Pm]
    PM --> FR[Fuse with features<br/>and mask]
    RP --> FR
    TP --> FT[Fuse with features<br/>and pseudo mask]
    PM --> FT
    FR --> CA1[Learnable queries<br/>x-attn to reference<br/>+ self-attn]
    CA1 --> CA2[x-attn to target<br/>+ self-attn]
    FT --> CA2
    CA2 --> S[Sparse embedding S<br/>similarity-weighted queries<br/>16 x 16 map]
```

## Training objective

Per step, the total loss is `0.1 * L_csam + 1.0 * L_scribble + 0.5 * L_pseudo`.

```mermaid
flowchart TB
    IMG[Batch of scribbled slices] --> STU[Student<br/>CNN head, Transformer head,<br/>5 side outputs]
    IMG --> TEA[EMA teacher<br/>decay 0.99]
    STU -->|update teacher<br/>every step| TEA

    STU --> L1[L_scribble<br/>partial cross-entropy<br/>on scribble pixels only<br/>both heads]
    STU --> L2[L_csam<br/>side outputs vs<br/>Transformer argmax]
    TEA --> CONF{Teacher max prob<br/>over threshold<br/>and pixel unlabeled?}
    CONF -->|yes| L3[L_pseudo<br/>soft cross-entropy to<br/>teacher probabilities]
    CONF -->|no| SKIP[Pixel ignored]
    STU --> L3

    L1 --> SUM[Weighted sum<br/>0.1 / 1.0 / 0.5]
    L2 --> SUM
    L3 --> SUM
    SUM --> OPT[AdamW, lr 1e-3<br/>warm-up 5 epochs, cosine decay<br/>AMP, grad-clip 1.0]
```

The confidence threshold ramps **linearly from 0.60 to 0.90** over training. The hard-label baseline (`pseudo_label_mode = "hard_all"`) instead gives every unlabeled pixel an argmax pseudo-label from the fused CNN and Transformer outputs, with no teacher and no mask.

## Results

All numbers come from a single run: seed 0, Tesla T4, 300 epochs (114 min), batch size 4, 35 scribbled training scans. The reported checkpoint is the **EMA teacher** with the best validation Dice (**0.8186**, epoch 275).

### Test set (30 held-out volumes, 15 patients)

| | LV | RV | MYO | Avg |
|---|---|---|---|---|
| Dice | 0.882 | 0.836 | 0.800 | **0.839** |
| HD95 (voxels) | 5.05 | 4.93 | 1.62 | 3.87 |

Patient-cluster bootstrap 95 % CI for average Dice: **0.813 to 0.861** (15 patients).
Mean pseudo-label coverage during training: **0.80** of unlabeled pixels.

### Training behaviour

<p align="center">
<img src="assets/training_diagnostics.png" alt="Training diagnostics">
</p>

Validation Dice is very unstable for roughly the first 200 epochs, with swings between about 0.2 and 0.8. It settles near 0.81 once the cosine schedule has decayed the learning rate, and pseudo-label coverage settles near 1.0 over the same stretch. I have not tested what causes the early instability.

### Calibration

<p align="center">
<img src="assets/reliability_diagram.png" width="360" alt="Reliability diagram">
</p>

Pixelwise **ECE = 0.030**, multiclass **Brier = 0.016**. Most pixels are easy background, so ECE is dominated by them and should be read with that in mind.

### Error analysis

<p align="center">
<img src="assets/error_analysis.png" width="760" alt="Error analysis">
</p>

The four highest-error foreground slices of one test volume. Green contours are ground truth, magenta contours are predictions, red marks disagreement. Even the worst slices here have about 1 % pixel error, with small boundary offsets and a spurious protrusion on the RV in the first slice. Only one volume was inspected, so this shows no systematic failure there but does not rule one out. RV and MYO have the lowest Dice overall.

### Sensitivity to the number of reference slices

<p align="center">
<img src="assets/reference_count_sensitivity.png" width="520" alt="Reference count sensitivity">
</p>

| Refs averaged | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Avg Dice (6 val volumes) | 0.7231 | 0.7230 | 0.7230 | 0.7227 |

Dice is flat from 1 to 8 references. The absolute value is lower than the full-validation 0.8186 because this uses only the first 6 validation volumes. A flat curve means the output barely depends on which reference is used; see the first point under limitations.

## Limitations and what this does not show

- **No ablations yet.** Class prototypes, EMA confidence and 2.5D were all switched on together, so this run cannot say which of them (if any) helped. The flat reference-count curve is a hint that the VRP branch may contribute little, but only a `use_vrp = False` run can confirm that.
- **The hard-all baseline has not been run.** The comparison cell in the notebook skipped it because its result file does not exist. The "EMA vs hard-label" question is therefore open.
- **Single seed.** The bootstrap interval covers test-patient sampling only, not training randomness.
- **Not the authors' split.** I use a seeded 70/15/15 patient-level split, and "35 scribbles" is interpreted as 35 scribble-annotated scans. The 0.07 average Dice gap to the paper may come from the split, the architecture details I had to guess (below), or training choices.
- **Noisy checkpoint selection.** Best epoch is chosen by validation Dice, which fluctuates a lot, so the test score can be slightly optimistic or pessimistic.
- HD95 is in voxel units because the H5 files have no spacing.

## How to run

1. Open the notebook on Kaggle and set the accelerator to **GPU** (a T4 is enough; the full run took about 2 hours).
2. Turn **Internet on** for the first run. The notebook sparse-clones the processed ACDC `.h5` files from [WSL4MIS](https://github.com/HiLab-git/WSL4MIS) and downloads ImageNet ResNet50 weights. Alternatively attach a Kaggle dataset containing `ACDC_training_slices` and `ACDC_training_volumes`.
3. Use **Save Version, then Save & Run All**.
4. To run the baseline, set `CFG["pseudo_label_mode"] = "hard_all"` in the setup cell and rerun with everything else unchanged. Each mode writes to its own folder, and the comparison cell reads whichever folders exist.

The notebook stops with an error when not running on Kaggle. Outputs are written to `/kaggle/working/vrp_scribformer_kaggle/run_<mode>_seed<seed>/` (`best.pt`, `history.json`, `test_results.json`, figures).

Key settings (`CFG`): image size 256, `lr` 1e-3, AdamW, `epochs` 300, batch 4, `n_ref` 8, `n_test_refs` 3, EMA decay 0.99, confidence 0.60 to 0.90.

## Implementation choices where the paper is silent

| Topic | Choice made here |
|---|---|
| Query chaining | Follows the paper's Fig. 1: queries go to reference, then target |
| Sparse embedding `S` | Similarity-weighted queries at 16x16, upsampled to 32x32, **added** to the Transformer decoder input |
| CSAM | `x + x * Gaussian(ChannelAttn * SpatialAttn)`, residual form is my choice; used on E1 and E2 only |
| Target pseudo-mask | Detached `1 - P(background)` from side output 3 |
| Loss weights | `(0.1, 1, 0.5)` for (CSAM, scribble, pseudo-label), side-output weights all 1 |
| Not in the paper | Linear warm-up plus cosine LR, grad-clip 1.0, weight decay 1e-4, mixed precision |
| Class order | 0 = background, 1 = RV, 2 = MYO, 3 = LV, scribble value 4 = unlabeled |

My additions: class-specific prototypes, EMA-teacher confidence loss, and 2.5D context.

## References

- ACDC: Bernard et al., *Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?*, IEEE TMI, 2018.
- ACDC scribble annotations: Valvano et al., *Learning to Segment from Scribbles using Multi-scale Adversarial Attention Gates*, IEEE TMI, 2021.
- Processed `.h5` data: [WSL4MIS](https://github.com/HiLab-git/WSL4MIS).
- ScribFormer: Li et al., IEEE TMI, 2024.
- VRP-ScribFormer: *[add full citation of the paper you reproduce]*, IEEE BIBM 2025.

This is an independent reproduction and extension, not the authors' code.
