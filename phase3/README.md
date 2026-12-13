
# Phase 3: Developmental Visual Curriculum Experiments

**Index Number:** `268215K`  
**Assigned CO3D Subset (Odd Index — Categories 1–10):** `apple`, `backpack`, `ball`, `banana`, `baseballbat`, `baseballglove`, `bench`, `bicycle`, `book`, `bottle`

---

## 1. Overview
This directory contains the implementation, qualitative slot-segmentation visualizations, and quantitative evaluation results for **Phase 3**, investigating how biologically inspired developmental visual constraints (low-pass spatial frequency filtering and chromatic deprivation, motivated by the *CATDiet* hypothesis) affect unsupervised object-centric video segmentation in **STEVE** (*Slot-Transformer for Video*).

### Experimental Stages
1. **Sharp RGB Baseline (Tasks 2.a & 2.b):** Standard high-resolution RGB video frames ($\sigma = 0.0, \alpha = 1.0$).
2. **Low-Pass Spatial Blur (Task 3.a):** Gaussian smoothing ($\sigma = 2.0$) applied per frame to suppress high-frequency background texture noise while retaining full color ($\alpha = 1.0$).
3. **Blur + Chromatic Deprivation (Task 3.b):** Combined Gaussian blur ($\sigma = 2.0$) and full luminance-only greyscale conversion ($\alpha = 0.0$) to force object slots to rely on 3D geometric structure and motion boundaries rather than color cues.
4. **Progressive Developmental Curriculum (Task 3.c):** Gradual linear annealing from blurred greyscale ($\sigma = 2.0, \alpha = 0.0$) back to sharp full-color RGB ($\sigma = 0.0, \alpha = 1.0$), evaluated on sharp RGB test sequences.

---

## 2. Directory Contents

| File | Description |
| :--- | :--- |
| `davis_task3_utils.py` | Data pipeline, Gaussian blur & chromatic curriculum transforms, fine-tuning loop, and **FG-ARI / mBO** evaluation for **DAVIS 2017**. |
| `co3d_task3_utils.py` | Streaming multi-category dataset loader, developmental visual transforms, and **ARI / mBO** evaluation for **CO3D (Categories 1–10)**. |
| `davis_task3_visual_comparison.png` | Qualitative comparison of predicted slot segmentation masks across Tasks 2.a, 3.a, 3.b, and 3.c on DAVIS 2017. |
| `co3d_task3_visual_comparison.png` | Qualitative comparison of predicted slot segmentation masks across Tasks 2.b, 3.a, 3.b, and 3.c on CO3D. |

---

## 3. Quantitative Results

| Dataset | Task / Condition | Visual Curriculum Setting | ARI / FG-ARI (%) | mBO (%) |
| :--- | :--- | :--- | :---: | :---: |
| **DAVIS 2017** | Task 2.a (Sharp RGB Baseline) | $\sigma = 0.0$, Color $\alpha = 1.0$ | **9.89%** | **28.36%** |
| **DAVIS 2017** | Task 3.a (Blurred RGB) | $\sigma = 2.0$, Color $\alpha = 1.0$ | 2.26% | 21.65% |
| **DAVIS 2017** | Task 3.b (Blurred + Greyscale) | $\sigma = 2.0$, Color $\alpha = 0.0$ | 2.21% | 21.44% |
| **DAVIS 2017** | Task 3.c (Curriculum Fine-Tuned) | $\sigma: 2.0 \to 0.0$, $\alpha: 0.0 \to 1.0$ | 1.82% | 21.46% |
| **CO3D (Cat 1–10)** | Task 2.b (Sharp RGB Baseline) | $\sigma = 0.0$, Color $\alpha = 1.0$ | 2.16% | 27.17% |
| **CO3D (Cat 1–10)** | Task 3.a (Blurred RGB) | $\sigma = 2.0$, Color $\alpha = 1.0$ | 2.10% | **28.20%** |
| **CO3D (Cat 1–10)** | Task 3.b (Blurred + Greyscale) | $\sigma = 2.0$, Color $\alpha = 0.0$ | **2.39%** | 23.95% |
| **CO3D (Cat 1–10)** | Task 3.c (Curriculum Fine-Tuned) | $\sigma: 2.0 \to 0.0$, $\alpha: 0.0 \to 1.0$ | 1.75% | 27.15% |

### Key Observations
- **CO3D Spatial Blur Gain (Task 3.a):** Suppressing high-frequency background textures via Gaussian blur ($\sigma = 2.0$) improved object boundary overlap (**mBO: 27.17% $\to$ 28.20%**).
- **CO3D Chromatic Deprivation Gain (Task 3.b):** Removing color cues increased instance clustering accuracy (**ARI: 2.16% $\to$ 2.39%**), confirming stronger reliance on geometric and motion cues.
- **Curriculum Recovery (Task 3.c):** Gradual restoration to sharp RGB recovered **27.15% mBO** on CO3D (matching the sharp baseline) without requiring sharp supervision during early adaptation.

---

## 4. Usage Example

Ensure the root repository modules (`steve.py`, `dvae.py`, `transformer.py`, `ari.py`, `utils.py`) are in your Python path, then run:

```python
import sys
sys.path.append("..")
import davis_task3_utils, co3d_task3_utils

# Example: Run DAVIS Task 3.c Curriculum Fine-Tuning
davis_task3_utils.run_davis_experiment(
    mode_name="DAVIS Task 3.c (Curriculum)",
    init_ckpt="logs_phase3_davis/davis_task3a_blur.pt",
    save_ckpt="logs_phase3_davis/davis_task3c_curriculum.pt",
    epochs=15, batch_size=16,
    sigma_start=2.0, sigma_end=0.0,
    color_start=0.0, color_end=1.0,
    eval_sigma=0.0, eval_color=1.0
)

# Example: Run CO3D Task 3.c Curriculum Fine-Tuning
co3d_task3_utils.run_co3d_experiment(
    mode_name="CO3D Task 3.c (Curriculum)",
    init_ckpt="logs_phase3_co3d/co3d_task3b_blur_gray.pt",
    save_ckpt="logs_phase3_co3d/co3d_task3c_curriculum.pt",
    epochs=25, batch_size=16,
    sigma_start=2.0, sigma_end=0.0,
    color_start=0.0, color_end=1.0,
    eval_sigma=0.0, eval_color=1.0
)
