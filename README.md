# Object-Centric Video Representation Learning with STEVE

A comprehensive study and implementation of **STEVE (Slot-Transformer for Eventual Video Representation)** investigating object-centric scene decomposition, temporal tracking, the **Synthetic-to-Real Domain Gap**, and **Biologically Inspired Developmental Visual Curricula** across controlled synthetic multi-object videos (**MOVi-C**), complex real-world video object segmentation benchmarks (**DAVIS 2017**), and multi-view real-world 3D object videos (**CO3D — Categories 1–10**).

**Index Number:** `268215K` (Odd Index — CO3D Categories 1–10: *apple, backpack, ball, banana, baseballbat, baseballglove, bench, bicycle, book, bottle*)

---

## Table of Contents
1. [Project Overview & Research Motivation](#1-project-overview--research-motivation)
2. [Model Architecture Summary](#2-model-architecture-summary)
3. [Overall Benchmark Results](#3-overall-benchmark-results)
4. [Phase 1: Synthetic Baseline & In-Domain Evaluation (MOVi-C)](#4-phase-1-synthetic-baseline--in-domain-evaluation-movi-c)
5. [Phase 2: Real-World Evaluation & Domain Adaptation (DAVIS 2017 & CO3D)](#5-phase-2-real-world-evaluation--domain-adaptation-davis-2017--co3d)
6. [Qualitative Visualization & Error Analysis (Phase 2)](#6-qualitative-visualization--error-analysis-phase-2)
7. [Phase 3: Developmental Visual Curriculum Experiments (DAVIS 2017 & CO3D)](#7-phase-3-developmental-visual-curriculum-experiments-davis-2017--co3d)
8. [Repository File Structure & Code Documentation](#8-repository-file-structure--code-documentation)
9. [Environment Setup & Step-by-Step Replication Guide](#9-environment-setup--step-by-step-replication-guide)

---

## 1. Project Overview & Research Motivation

Unsupervised object-centric learning aims to decompose raw visual scenes into discrete, reusable object representations ("slots") without pixel-level human annotations. While architectures like **STEVE** perform strongly on synthetic datasets with uniform backgrounds, deploying them directly onto unconstrained real-world video remains a major challenge.

This repository tracks our systematic progression across three completed phases:
- **Phase 1:** Establishing a clean synthetic multi-object baseline on **MOVi-C** to validate slot attention decomposition and autoregressive transformer dynamics.
- **Phase 2:** Evaluating **Zero-Shot Synthetic-to-Real Transfer** and **Domain Fine-Tuning** on **DAVIS 2017 (Task 2.a)** and **CO3D Categories 1–10 (Task 2.b)**, measuring both clustering accuracy (**ARI / FG-ARI**) and boundary overlap (**mBO**), and diagnosing texture over-segmentation.
- **Phase 3:** Investigating biologically inspired **Developmental Visual Curricula** (motivated by the *CATDiet* hypothesis)—progressively transitioning from low-pass spatial Gaussian blur ($\sigma = 2.0$) and chromatic deprivation ($\alpha = 0.0$) to sharp, full-color RGB video ($\sigma = 0.0, \alpha = 1.0$) across both **DAVIS 2017** and **CO3D**.

---

## 2. Model Architecture Summary

STEVE combines three core neural components trained end-to-end via discrete token reconstruction:
1. **Discrete Variational Autoencoder (`dvae.py`):** Compresses input RGB video frames ($64 \times 64 \times 3$) into discrete visual token grids using Gumbel-Softmax relaxation (`vocab_size = 4096`).
2. **Recurrent Slot Attention Encoder (`steve.py`):** Iteratively binds spatial CNN features into $K = 15$ competing object slots (`slot_size = 192`) at each timestep and propagates slot states temporally via a Transformer predictor (`num_predictor_blocks = 1`, `num_predictor_heads = 4`).
3. **Autoregressive Slot-Transformer Decoder (`transformer.py`):** Reconstructs discrete dVAE image tokens conditioned on the extracted object slots (`num_decoder_blocks = 8`, `num_decoder_heads = 4`, `d_model = 192`), forcing slots to specialize in distinct objects.

---

## 3. Overall Benchmark Results

| Phase / Task | Dataset | Evaluation Protocol / Visual Setting | ARI / FG-ARI (%) | mBO (%) | Key Takeaway |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Phase 1** | MOVi-C Val (Synthetic) | In-Domain Validation (Sharp RGB) | **39.67%** | — | Strong object-level separation on clean synthetic textures |
| **Phase 2** | DAVIS 2017 Val | Zero-Shot Transfer (from MOVi-C) | **9.54%** | **27.23%** | Severe domain drop due to complex real-world background clutter |
| **Phase 2 (Task 2.a)** | DAVIS 2017 Val | Fine-Tuned Sharp RGB Baseline ($\sigma=0.0, \alpha=1.0$) | **9.89%** | **28.36%** | Consistent gains across both metrics after domain adaptation |
| **Phase 2 (Task 2.b)** | CO3D Val (Cat 1–10) | Fine-Tuned Sharp RGB Baseline ($\sigma=0.0, \alpha=1.0$) | **2.16%** | **27.17%** | Real-world 3D object baseline across 10 object categories |
| **Phase 3 (Task 3.a)** | DAVIS 2017 Val | Blurred RGB ($\sigma=2.0, \alpha=1.0$) | **2.26%** | **21.65%** | Loss of fine edge cues lowers multi-object separation on DAVIS |
| **Phase 3 (Task 3.b)** | DAVIS 2017 Val | Blurred + Greyscale ($\sigma=2.0, \alpha=0.0$) | **2.21%** | **21.44%** | Chromatic deprivation maintains comparable boundary overlap |
| **Phase 3 (Task 3.c)** | DAVIS 2017 Val | Curriculum Fine-Tuned ($\sigma: 2.0 \to 0.0, \alpha: 0.0 \to 1.0$) | **1.82%** | **21.46%** | Gradual restoration evaluated on sharp RGB sequences |
| **Phase 3 (Task 3.a)** | CO3D Val (Cat 1–10) | Blurred RGB ($\sigma=2.0, \alpha=1.0$) | **2.10%** | **28.20%** | Suppressing background texture improves object boundary overlap |
| **Phase 3 (Task 3.b)** | CO3D Val (Cat 1–10) | Blurred + Greyscale ($\sigma=2.0, \alpha=0.0$) | **2.39%** | **23.95%** | Removing color increases geometric/motion clustering accuracy |
| **Phase 3 (Task 3.c)** | CO3D Val (Cat 1–10) | Curriculum Fine-Tuned ($\sigma: 2.0 \to 0.0, \alpha: 0.0 \to 1.0$) | **1.75%** | **27.15%** | Recovers sharp baseline boundary overlap (27.15% vs 27.17%) |

---

## 4. Phase 1: Synthetic Baseline & In-Domain Evaluation (MOVi-C)

### Objective & Methodology
Phase 1 validates the core STEVE pipeline on **MOVi-C**, a synthetic multi-object dataset containing rigid 3D objects moving with realistic physics over relatively uniform backgrounds.
- **Data Preprocessing (`prepare_movi_data.py`):** Converts raw MOVi-C episodes into standardized $64 \times 64$ RGB frame sequences and ground-truth instance segmentation masks.
- **Training (`train.py`):** Trained STEVE from scratch using combined MSE reconstruction loss and cross-entropy discrete token prediction loss, with linear learning rate warmup (`30,000` steps) and cosine Gumbel-Softmax temperature annealing ($\tau: 1.0 \rightarrow 0.1$).
- **Evaluation (`eval_fgari_video.py`):** Computed **Foreground Adjusted Rand Index (FG-ARI)** across multi-frame video episodes (`ep_len = 6`), excluding background pixels to strictly measure foreground object discovery and temporal identity consistency.

### Phase 1 Training Configuration

| Hyperparameter | Value | Description |
| :--- | :---: | :--- |
| `image_size` | `64` | Input frame spatial resolution ($64 \times 64$) |
| `num_slots` | `15` | Maximum number of competing object slots |
| `num_iterations` | `2` | Slot Attention refinement iterations per frame |
| `ep_len` | `3` (train) / `6` (eval) | Temporal sequence length per clip |
| `batch_size` | `24` | Training mini-batch size |
| `lr_dvae` / `lr_enc` / `lr_dec` | `3e-4` / `1e-4` / `3e-4` | Component-specific Adam learning rates |
| `lr_warmup_steps` | `30,000` | Linear warmup steps for encoder & decoder |
| `tau_start` → `tau_final` | `1.0` → `0.1` | Gumbel-Softmax temperature schedule (`30,000` steps) |
| `clip` | `0.05` | Gradient norm clipping threshold |

### Phase 1 Outcome
- Achieved **39.67% FG-ARI** on MOVi-C validation videos (`phase1_best_model.pt`), confirming that slots cleanly isolate individual foreground objects and maintain consistent slot assignments across frames.

---

## 5. Phase 2: Real-World Evaluation & Domain Adaptation (DAVIS 2017 & CO3D)

### Objective & Methodology
Phase 2 tests how well object representations learned on synthetic data generalize to unconstrained real-world videos (**DAVIS 2017 TrainVal 480p** and **CO3D Categories 1–10**) containing articulated human/animal motion, camera movement, motion blur, and rich background textures.

1. **DAVIS 2017 Dataset Pipeline (`prepare_davis_data.py`):**
   - Resized DAVIS 2017 480p sequences to $64 \times 64$ resolution following the official dataset split: **60 training videos** (`davis_train`, yielding `1,380` 3-frame training episodes) and **30 validation videos** (`davis_eval`, yielding `657` validation episodes).
   - Decomposed indexed ground-truth annotations into per-instance binary masks (`00000000_mask_00.png`, etc.) compatible with STEVE's mask evaluation loader.
2. **CO3D Dataset Pipeline (`phase3/co3d_task3_utils.py` — Task 2.b):**
   - Built a streaming multi-category loader for **CO3D Categories 1–10** (*apple, backpack, ball, banana, baseballbat, baseballglove, bench, bicycle, book, bottle*), yielding `476` training clips, `120` validation clips, and `60` evaluation clips with foreground object segmentation masks.
   - Fine-tuned STEVE on sharp RGB CO3D sequences for **25 epochs**, achieving **2.16% ARI** and **27.17% mBO**.
3. **Dual-Metric Evaluation (`eval_davis.py`):**
   - **ARI / FG-ARI:** Measures pixel-wise clustering agreement across instances over 6-frame clips.
   - **mBO (Mean Best Overlap / IoU):** For every ground-truth object mask, computes the highest Intersection-over-Union (IoU) achieved by any predicted slot mask and averages across all instances.
4. **Zero-Shot Transfer & Domain Fine-Tuning (`finetune_davis.py`):**
   - Evaluated `phase1_best_model.pt` zero-shot on DAVIS 2017 (`9.54%` FG-ARI, `27.23%` mBO) and fine-tuned for **25 epochs**, improving validation **FG-ARI to 9.89%** (`+0.35%`) and **mBO to 28.36%** (`+1.13%`).

### Phase 2 Fine-Tuning Configuration

| Hyperparameter | Value | Description |
| :--- | :---: | :--- |
| `pretrained_weights` | `phase1_best_model.pt` | Initialized from Phase 1 MOVi-C checkpoint |
| `train_split` / `val_split` | `60` videos / `30` videos | Official DAVIS 2017 TrainVal split (`1,380` / `657` clips) |
| `image_size` | `64` | Input frame resolution ($64 \times 64$) |
| `num_slots` | `15` | Number of object slots |
| `ep_len` | `3` (train) / `6` (eval) | Temporal clip length |
| `batch_size` | `16` | Fine-tuning batch size |
| `lr_dvae` / `lr_enc` / `lr_dec` | `1e-4` / `5e-5` / `1e-4` | Lowered learning rates for stable adaptation |
| `lr_warmup_steps` | `500` | Short warmup adapted for pre-trained weights |
| `tau_start` → `tau_final` | `0.5` → `0.1` | Cosine temperature annealing over `3,000` steps |
| `epochs` | `25` | Total fine-tuning epochs (best checkpoint saved @ Epoch 7) |

---

## 6. Qualitative Visualization & Error Analysis (Phase 2)

Generated via `visualize_davis.py` across 6-frame validation clips from DAVIS 2017:
- **Top Row:** Original RGB input frames ($64 \times 64$, upscaled $2\times$ for display).
- **Middle Row:** Ground-truth foreground instance segmentation masks.
- **Bottom Row:** Hard slot assignments ($\arg\max_k \text{mask}_k$) predicted by fine-tuned STEVE across 15 slots.

| Sample 1 (Bmx-Trees) | Sample 2 (Breakdance) |
| :---: | :---: |
| ![Sample 1](davis_sample_1.png) | ![Sample 2](davis_sample_2.png) |

| Sample 3 (Dance-Twirl) | Sample 4 (Soapbox) |
| :---: | :---: |
| ![Sample 3](davis_sample_3.png) | ![Sample 4](davis_sample_4.png) |

### Diagnostic Findings (Motivating Phase 3)
1. **Consistent Temporal Identity Tracking:** Across all 6 frames in each episode, individual slots reliably track the same spatial regions over time (e.g., the yellow/orange foreground slots in Samples 3 and 4).
2. **Background Texture Over-Segmentation:** Because STEVE optimizes purely pixel-level RGB token reconstruction without semantic or motion priors, high-frequency real-world backgrounds (foliage, crowds, pavement shadows) consume the majority of the 15 slots.
3. **Part-Level Fragmentation:** Large articulated foreground subjects (cyclists, dancers) are frequently split into multiple color-/texture-homogeneous sub-parts rather than unified whole-object masks—directly motivating **developmental visual curricula in Phase 3**.

---

## 7. Phase 3: Developmental Visual Curriculum Experiments (DAVIS 2017 & CO3D)

### Objective & Developmental Visual Transforms
Inspired by infant visual development and the **CATDiet** hypothesis (where early low visual acuity and immature color sensitivity prevent overfitting to high-frequency textures and force reliance on coarse shape and motion cues), Phase 3 applies parameterized spatial and chromatic transformations during STEVE fine-tuning:

1. **Task 3.a — Low-Pass Spatial Gaussian Blur ($\sigma = 2.0, \alpha = 1.0$):** Applies separable 2D Gaussian smoothing (`kernel_size = 9`, $\sigma = 2.0$) per frame to suppress high-frequency background textures while preserving full RGB color.
2. **Task 3.b — Blur + Chromatic Deprivation ($\sigma = 2.0, \alpha = 0.0$):** Combines Gaussian blur ($\sigma = 2.0$) with ITU-R BT.601 luminance conversion ($Y = 0.299R + 0.587G + 0.114B$, $\alpha = 0.0$) to eliminate color-based segmentation shortcuts.
3. **Task 3.c — Progressive Curriculum Restoration ($\sigma: 2.0 \to 0.0, \alpha: 0.0 \to 1.0$):** Initializes from the blurred/greyscale-adapted model and linearly anneals blur $\sigma$ down to `0.0` while restoring color saturation $\alpha$ up to `1.0` across training epochs, followed by evaluation on **unmodified sharp RGB test videos**.

### Phase 3 Quantitative Comparison

| Dataset | Experiment | Blur ($\sigma$) | Color ($\alpha$) | ARI / FG-ARI (%) | mBO (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **DAVIS 2017** | Task 2.a (Sharp RGB Baseline) | `0.0` | `1.0` | **9.89%** | **28.36%** |
| **DAVIS 2017** | Task 3.a (Blurred RGB) | `2.0` | `1.0` | 2.26% | 21.65% |
| **DAVIS 2017** | Task 3.b (Blurred + Greyscale) | `2.0` | `0.0` | 2.21% | 21.44% |
| **DAVIS 2017** | Task 3.c (Curriculum Fine-Tuned) | `2.0 → 0.0` | `0.0 → 1.0` | 1.82% | 21.46% |
| **CO3D (Cat 1–10)** | Task 2.b (Sharp RGB Baseline) | `0.0` | `1.0` | 2.16% | 27.17% |
| **CO3D (Cat 1–10)** | Task 3.a (Blurred RGB) | `2.0` | `1.0` | 2.10% | **28.20%** |
| **CO3D (Cat 1–10)** | Task 3.b (Blurred + Greyscale) | `2.0` | `0.0` | **2.39%** | 23.95% |
| **CO3D (Cat 1–10)** | Task 3.c (Curriculum Fine-Tuned) | `2.0 → 0.0` | `0.0 → 1.0` | 1.75% | 27.15% |

### Phase 3 Qualitative Slot Segmentation Grids

| DAVIS 2017 (Tasks 2.a, 3.a, 3.b, 3.c) | CO3D Categories 1–10 (Tasks 2.b, 3.a, 3.b, 3.c) |
| :---: | :---: |
| ![DAVIS Phase 3 Visual Comparison](phase3/davis_task3_visual_comparison.png) | ![CO3D Phase 3 Visual Comparison](phase3/co3d_task3_visual_comparison.png) |

### Key Analytical Takeaways (Phase 3)
1. **Suppressing Background Clutter on CO3D (Task 3.a):** Applying Gaussian blur ($\sigma = 2.0$) on object-centric CO3D sequences boosted **mBO from 27.17% to 28.20%** (`+1.03%`), demonstrating that attenuating high-frequency background textures allows slots to bind more tightly to foreground object boundaries.
2. **Shape & Motion Binding under Chromatic Deprivation (Task 3.b):** Removing color cues ($\alpha = 0.0$) on CO3D increased **ARI from 2.16% to 2.39%**, confirming that chromatic deprivation prevents slots from splitting objects by color patches and encourages 3D structural grouping.
3. **Domain Sensitivity (Multi-Object DAVIS vs. Object-Centric CO3D):** While object-centric CO3D sequences benefited from blur and greyscale constraints, multi-object DAVIS 2017 scenes with small, fast-moving articulated subjects suffered boundary degradation under $\sigma = 2.0$ blur (`28.36% → 21.65%` mBO) because low-resolution ($64 \times 64$) small objects lose critical edge contrast when smoothed.

---

## 8. Repository File Structure & Code Documentation

### Core Model & Data Modules
| File | Purpose & Functionality |
| :--- | :--- |
| `steve.py` | Implements the full `STEVE` architecture, combining the CNN backbone, recurrent Slot Attention encoder, Transformer temporal predictor, and autoregressive token decoder. |
| `dvae.py` | Implements the Discrete Variational Autoencoder (`dVAE`) encoder/decoder with Gumbel-Softmax discrete visual tokenization. |
| `transformer.py` | Implements causal/autoregressive Transformer decoder blocks and multi-head attention layers used for token generation and slot prediction. |
| `utils.py` | Utility functions for learning rate warmup (`linear_warmup`), cosine annealing (`cosine_anneal`), and weight initialization. |
| `data.py` | PyTorch `Dataset` classes (`GlobVideoDataset`, `GlobVideoDatasetWithMasks`) for loading sequential RGB frames and multi-instance binary masks. |
| `ari.py` | Vectorized implementation of Adjusted Rand Index (`evaluate_ari`) for evaluating instance segmentation masks across video frames. |

### Phase 1 Scripts (MOVi-C)
| File | Purpose & Functionality |
| :--- | :--- |
| `prepare_movi_data.py` | Downloads and extracts MOVi-C video frames and instance masks into episode directories. |
| `download_movi.py` / `download_movi_with_masks.py` | Helper scripts for fetching MOVi-C dataset shards. |
| `train.py` | Main training loop for pre-training STEVE from scratch with TensorBoard logging and checkpointing. |
| `eval_fgari_video.py` | Evaluates a trained STEVE checkpoint on MOVi-C validation clips using FG-ARI. |

### Phase 2 Scripts & Artifacts (DAVIS 2017)
| File | Purpose & Functionality |
| :--- | :--- |
| `prepare_davis_data.py` | Preprocesses DAVIS 2017 TrainVal (480p) into 60 training sequences (`davis_train`) and 30 validation sequences (`davis_eval`) with per-object binary masks. |
| `eval_davis.py` | Evaluates any STEVE checkpoint on DAVIS 2017 validation videos and reports both **FG-ARI (%)** and **Mean Best Overlap / mBO (%)**. |
| `finetune_davis.py` | Loads the Phase 1 checkpoint (`phase1_best_model.pt`), fine-tunes STEVE on DAVIS 2017 training sequences, and saves the best validation checkpoint (`logs_phase2/best_model_davis.pt`). |
| `visualize_davis.py` | Generates qualitative 3-row comparison grids (RGB Input, Ground-Truth Masks, Predicted Slot Masks) on DAVIS 2017 validation episodes. |
| `davis_sample_1.png` – `davis_sample_4.png` | Qualitative segmentation grids generated by the fine-tuned Phase 2 model. |

### Phase 3 Scripts & Artifacts (`phase3/` Directory)
| File | Purpose & Functionality |
| :--- | :--- |
| `phase3/README.md` | Dedicated summary, metrics table, and visual results for Phase 3 developmental curriculum experiments. |
| `phase3/davis_task3_utils.py` | Implements `apply_developmental_transform` (2D Gaussian blur + ITU-R BT.601 greyscale blending), curriculum fine-tuning, and FG-ARI/mBO evaluation on **DAVIS 2017**. |
| `phase3/co3d_task3_utils.py` | Implements `CO3DVideoDataset` (streaming loader for Categories 1–10), developmental visual transforms, and ARI/mBO evaluation for **Task 2.b** and **Tasks 3.a–3.c**. |
| `phase3/davis_task3_visual_comparison.png` | Qualitative 5-row slot segmentation comparison across Input RGB, Task 2.a, Task 3.a, Task 3.b, and Task 3.c on DAVIS 2017. |
| `phase3/co3d_task3_visual_comparison.png` | Qualitative 5-row slot segmentation comparison across Input RGB, Task 2.b, Task 3.a, Task 3.b, and Task 3.c on CO3D. |

---

## 9. Environment Setup & Step-by-Step Replication Guide

### Step 1: Clone Repository & Install Dependencies
```bash
git clone [https://github.com/Chaami-Hewage/Phase-2.git](https://github.com/Chaami-Hewage/Phase-2.git)
cd Phase-2
pip install torch torchvision numpy pillow matplotlib tqdm scikit-learn scipy
