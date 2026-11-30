# SpectralGate-Net

[![Latest Release v3.0](https://img.shields.io/badge/release-v3.0%20Bio--AI%20(Revised)-blue)](https://github.com/atulsingh369/SpectralGate-Net/releases/tag/v3.0)
[![Tag v2.0](https://img.shields.io/badge/tag-v2.0%20Bio--AI%20Conclave-informational)](https://github.com/atulsingh369/SpectralGate-Net/releases/tag/v2.0)
[![Tag v1.0](https://img.shields.io/badge/tag-v1.0%20NCEDT--2027-lightgrey)](https://github.com/atulsingh369/SpectralGate-Net/releases/tag/v1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code, thermal crossover simulations, real RGB–thermal validation, and raw experiment logs for our research on **RGB–Thermal (RGB–T) camouflaged object segmentation**.

When an animal reaches the same temperature as its surroundings (**thermal crossover**, contrast `δ = 0 K`), thermal cameras stop showing the animal and only output background clutter. Standard RGB–T fusion models become over-reliant on thermal cues and perform **worse than using RGB alone**. This repository tracks all three tagged versions of the project:

---

## Studies & Tagged Versions

### 1. Bio-AI Conclave 2026 — Tags [`v2.0`](https://github.com/atulsingh369/SpectralGate-Net/tree/v2.0) & [`v3.0`](https://github.com/atulsingh369/SpectralGate-Net/tree/v3.0)
*Paper: "Mitigating Modality Over-Reliance at Thermal Crossover: A Controlled RGB–T Study for Camouflaged Animal Segmentation"*

* **Tag `v2.0` ([Release: Bio-AI Conclave - 2026](https://github.com/atulsingh369/SpectralGate-Net/releases/tag/v2.0)):**  
  Initial 3-seed ResNet-18 study on simulated **COD10K** (`phase1.py`). Showed that early RGB–T concatenation drops 4.4 mIoU points below an RGB-only baseline at `δ = 0 K`, that learned global scalar gates (both unsupervised and supervised) fail to prevent this drop, and that training with crossover dropout (`δ = 0` augmentation) restores accuracy.
* **Tag `v3.0` ([Release: Bio-AI (Revised) - 2026](https://github.com/atulsingh369/SpectralGate-Net/releases/tag/v3.0)) — Latest:**  
  Full revised study (`bioai_paper.tex`) expanding `v2.0` with:
  * **5-seed COD10K runs** on the idealised simulator (`phase1_resnet18_orig`).
  * **Perturbed realistic thermal simulator** (`--sim hard`, `phase1_resnet18_hard`) removing exact silhouette leakage.
  * **ResNet-50 generalisation** (`--backbone resnet50`, `phase1_resnet50_orig`) confirming the failure is not specific to ResNet-18.
  * **Zero-thermal probing** (`--diag_rgb`) showing evidence of RGB-branch under-training.
  * **Real RGB–thermal validation on Camo-M3FD** (`camo_m3fd_eval.py`, `phase1_camo_erased`) using a same-scene target-erased proxy (`TELEA` inpainting + local sensor grain) and **smooth-background dropout** (`12×16` pooled LWIR + noise), which more than doubles target-erased recovery compared to blank-zero dropout.

### 2. NCEDT 2027 — Tag [`v1.0`](https://github.com/atulsingh369/SpectralGate-Net/tree/v1.0)
*Paper: "SpectralGate-Net: Wavelet-Domain Reliability Gating for RGB-Thermal Camouflaged Object Segmentation under Simulated Thermal Crossover"*

* **Tag `v1.0` ([Release: NICEDT-2027 Submission Archive](https://github.com/atulsingh369/SpectralGate-Net/releases/tag/v1.0)):**  
  Original wavelet-domain fusion architecture (`sgn.py` using Haar DWT + B-HFCA) and dynamic reliability gating (`spectral-wavelet.ipynb` Versions 1–4; later updated through Version 9 prior to `v3.0`).

---

## Key Findings (`v3.0`)

| Benchmark / Suite | Seeds | RGB Only | Concat (Early Fusion) | Crossover / Smooth Dropout | Scalar Gate (Unsup. / Oracle) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **COD10K ResNet-18, Idealised** (`δ = 8 K → 0 K`) | 3–5 | `46.7%` | `87.8% → 42.2%` (`-4.5`) | `47.0%` (`p = 0.50`) | `42.3%` / `43.9%` |
| **COD10K ResNet-18, Perturbed** (`δ = 0 K` / Zero-Th.) | 3 | `46.6%` | `45.5%` / `43.3%` | `47.6%` / `46.5%` (`p = 0.50`) | `45.8%` (sup.) / `46.3%` |
| **COD10K ResNet-50, Idealised** (`δ = 8 K → 0 K`) | 3–4 | `56.5%` | `88.0% → 52.4%` (`-4.1`) | `55.0%` (`p = 0.25`) | `—` / `53.1%` |
| **Camo-M3FD Official Test** (Normal / Erased Xover) | 5 | `23.4% / 23.4%` | `34.1% / 1.2%` | `29.3% / 17.4%` (Smooth `0.50`) | `34.6% / 1.4%` (unsup.) |
| **Camo-M3FD Val+Test** (Normal / Erased Xover) | 5 | `26.5% / 26.5%` | `34.9% / 1.5%` | `32.2% / 20.0%` (Smooth `0.50`) | `35.2% / 1.9%` (unsup.) |

---

## Installation & Data Requirements

```bash
pip install -r requirements.txt
```

This repository does not redistribute dataset images. Both datasets are expected locally (or via `COD10K_ROOT` / `CAMO_M3FD_ROOT` / `--root`):

### 1. COD10K (Simulated LWIR Benchmark)
Camouflaged subset (`3040` train / `2026` test images) from **COD10K** (Fan et al., CVPR 2020):
* `COD10K-v3/Train/Image`
* `COD10K-v3/Train/GT_Object`
* `COD10K-v3/Test/Image`
* `COD10K-v3/Test/GT_Object`

The 8-bit LWIR channel is synthesised dynamically during training and evaluation under two protocols:
* **Idealised (`--sim orig`)**: 8–14 µm Planck radiance from smooth background clutter + luminance correlation + `δ` K target offset, 1 px Gaussian PSF, and 50 mK NETD noise.
* **Perturbed Realistic (`--sim hard`)**: adds random mask erosion/dilation (`r ∈ [-3, +3] px`), non-uniform internal thermal texture (`[0.4, 1.3]`), variable optical blur (`σ ~ U[1.5, 3.5] px`), and spatial misregistration (`Δx, Δy ∈ [-3, +3] px`).

### 2. Camo-M3FD (Real Registered RGB–LWIR Validation)
Registered RGB–LWIR pairs (`491` train / `61` val / `62` test) from **Camo-M3FD** (Velesaca et al., 2026):
* `Camo-M3FD/{train,val,test}/Imgs`
* `Camo-M3FD/{train,val,test}/Thermal`
* `Camo-M3FD/{train,val,test}/GT`

---

## Running Bio-AI 2026 Experiments (`v3.0`)

### 1. COD10K Idealised & Perturbed Suites (`phase1.py`)

```bash
# Quick offline/subset sanity check
python -u phase1.py --smoke

# ResNet-18, Idealised Simulator (5 seeds for core configs)
python -u phase1.py --configs rgb_only,concat,concat_drop_d0,concat_d0_p50,gate_sup,gate_oracle \
  --seeds 0,1,2,3,4 --root /path/to/COD10K-v3
python -u phase1.py --configs concat_drop,concat_d0_p10,gate_raw,gate_sup_drop \
  --seeds 0,1,2 --root /path/to/COD10K-v3
python -u phase1.py --rule --seeds 0,1,2 --root /path/to/COD10K-v3

# ResNet-18, Perturbed Realistic Simulator + Zero-Thermal Probing
python -u phase1.py --sim hard --configs rgb_only,concat,concat_drop_d0,concat_d0_p50,gate_sup,gate_oracle \
  --seeds 0,1,2 --root /path/to/COD10K-v3
python -u phase1.py --diag_rgb --sim hard --seeds 0,1,2 --root /path/to/COD10K-v3

# ResNet-50 Backbone Generalisation (Idealised Simulator)
python -u phase1.py --backbone resnet50 --configs rgb_only,concat,concat_drop_d0,gate_oracle \
  --seeds 0,1,2 --root /path/to/COD10K-v3
```

### 2. Real RGB–Thermal Camo-M3FD (`camo_m3fd_eval.py`)

Evaluates empirical contrast terciles (`Low-c`, `Mid-c`, `High-c`), smooth-background dropout (`concat_sm_p25`, `concat_sm_p50`), blank-thermal dropout (`concat_drop`), unsupervised scalar gating (`gate_raw`), and the same-scene target-erased proxy (`erased_xover` via `cv2.INPAINT_TELEA` + local sensor grain):

```bash
python -u camo_m3fd_eval.py --root /path/to/Camo-M3FD --seeds 0,1,2,3,4
```

### 3. Reproducing Reported Tables from Archived Logs

```bash
python phase1.py --report --out_dir results/phase1_resnet18_orig
python phase1.py --report --out_dir results/phase1_resnet18_hard
python phase1.py --report --out_dir results/phase1_resnet50_orig
python camo_m3fd_eval.py --report --out_dir results/phase1_camo_erased
```

---

## Running Wavelet Architecture (`sgn.py`, `v1.0`)

```bash
python sgn.py train --mode full   --root /path/to/COD10K-v3 --epochs 12
python sgn.py train --mode fixed  --root /path/to/COD10K-v3
python sgn.py train --mode concat --root /path/to/COD10K-v3
python sgn.py train --mode rgb    --root /path/to/COD10K-v3
python sgn.py train --mode full --lgate 0 --root /path/to/COD10K-v3
python sgn.py train --mode full --lgate 0 --raw_desc --root /path/to/COD10K-v3
python sgn.py report
```

---

## Repository Layout

* `phase1.py` — COD10K two-stream ResNet-18/50 training, idealised & perturbed simulators, zero-thermal probing, threshold rule, and Welch *t*-test reporting.
* `camo_m3fd_eval.py` — Camo-M3FD training/evaluation with empirical contrast stratification, smooth-background dropout, and TELEA target-erased crossover proxy.
* `sgn.py` — Core Planck radiance physics + `v1.0` Haar-wavelet / D-DRG pipeline (`spectral-wavelet.ipynb` contains the Kaggle notebook, synced through Version 9).
* `bioai_paper.tex` — Revised Springer LNCS manuscript (`BioAi-2026_Paper_014_Revised`).
* `figures/` — Publication PDF figures (`fig_miou.pdf`, `fig_tradeoff.pdf`, `fig_alpha.pdf`, `fig_camo_m3fd.pdf`).
* `results/` — Raw JSONL experiment logs:
  * `phase1_resnet18_orig/results.jsonl` (48 runs — Table 1, Figs. 1–3)
  * `phase1_resnet18_hard/results.jsonl` (18 runs — Table 2)
  * `phase1_resnet50_orig/results.jsonl` (13 runs — Table 3)
  * `phase1_camo_erased/results.jsonl` (30 runs — Table 4, Fig. 4)
  * `phase1_camo_m3fd/results.jsonl` (30 runs — earlier cross-frame thermal shuffle baseline)
  * Legacy `sgn.py` `v1.0` logs and LaTeX tables (`results_*.json`, `table_*.tex`, `gpu*.log`).

---

## Releases, Tags & Changelog

| Tag | Release Name | Key Commits | Summary | Diff |
| :--- | :--- | :--- | :--- | :--- |
| **[`v3.0`](https://github.com/atulsingh369/SpectralGate-Net/tree/v3.0)** | **[Bio-AI (Revised) - 2026](https://github.com/atulsingh369/SpectralGate-Net/releases/tag/v3.0)** | `3c145a8..c61e110`, `b7f7480` | 5-seed COD10K, perturbed simulator, ResNet-50, zero-thermal probing, Camo-M3FD target-erased proxy & smooth-background dropout (`camo_m3fd_eval.py`), Kaggle Notebook Versions 5–9, updated figures/logs/TeX. | [v2.0...v3.0](https://github.com/atulsingh369/SpectralGate-Net/compare/v2.0...v3.0) |
| **[`v2.0`](https://github.com/atulsingh369/SpectralGate-Net/tree/v2.0)** | **[Bio-AI Conclave - 2026](https://github.com/atulsingh369/SpectralGate-Net/releases/tag/v2.0)** | `0861ebd`, `425b037`, `cb9a123` | Initial 3-seed ResNet-18 COD10K crossover study (`phase1.py`), crossover dropout, gate baselines, and threshold rule. | [v1.0...v2.0](https://github.com/atulsingh369/SpectralGate-Net/compare/v1.0...v2.0) |
| **[`v1.0`](https://github.com/atulsingh369/SpectralGate-Net/tree/v1.0)** | **[NICEDT-2027 Submission Archive](https://github.com/atulsingh369/SpectralGate-Net/releases/tag/v1.0)** | `f3a1b98` | Original wavelet-domain SpectralGate-Net (`sgn.py`) and Kaggle Notebook Versions 1–4. | [commits/v1.0](https://github.com/atulsingh369/SpectralGate-Net/commits/v1.0) |

---

## License

Code and experiment logs are released under the **MIT License**. COD10K and Camo-M3FD retain their respective dataset licenses.
