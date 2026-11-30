# SpectralGate-Net (v3.0)

Code, thermal crossover simulations, real RGB–thermal validation, and experiment logs for two studies on RGB–Thermal camouflaged object segmentation:

1. **Bio-AI Conclave 2026 (Revised)**  
   *Mitigating Modality Over-Reliance at Thermal Crossover: A Controlled RGB–T Study for Camouflaged Animal Segmentation*  
   Diagnoses why standard RGB–T concatenation drops below RGB-only when target thermal contrast vanishes ($\delta = 0\,$K), tests robustness under a perturbed thermal simulator and ResNet-50 backbone, evaluates zero-thermal probing, proves negative results for global scalar reliability gates (unsupervised, supervised, and oracle), and validates smooth-background dropout on real paired **Camo-M3FD** imagery under a same-scene target-erased proxy.

2. **NCEDT 2027**  
   *SpectralGate-Net: Wavelet-Domain Reliability Gating for RGB-Thermal Camouflaged Object Segmentation under Simulated Thermal Crossover*  
   Wavelet-domain architecture (Haar DWT + B-HFCA) and dynamic reliability gating (`sgn.py`).

---

## Data Requirements

This repository does not redistribute dataset images. Both datasets are expected locally (or via `COD10K_ROOT` / `CAMO_M3FD_ROOT` / `--root`):

### 1. COD10K (Simulated LWIR Benchmark)
Camouflaged subset (`3040` train / `2026` test images) from **COD10K** (Fan et al., CVPR 2020):
* `COD10K-v3/Train/Image`
* `COD10K-v3/Train/GT_Object`
* `COD10K-v3/Test/Image`
* `COD10K-v3/Test/GT_Object`

The 8-bit LWIR channel is synthesised dynamically during training and evaluation under two protocols:
* **Idealised (`--sim orig`)**: 8–14 $\mu$m Planck radiance from smooth background clutter + luminance correlation + $\delta\,$K target offset, 1 px Gaussian PSF, and 50 mK NETD noise.
* **Perturbed Realistic (`--sim hard`)**: adds random mask erosion/dilation ($r \in \{-3,\dots,+3\}$ px), non-uniform internal thermal texture ($[0.4, 1.3]$), variable optical blur ($\sigma \sim \mathcal{U}[1.5, 3.5]$ px), and spatial misregistration ($\Delta x, \Delta y \in \{-3,\dots,+3\}$ px).

### 2. Camo-M3FD (Real Registered RGB–LWIR Validation)
Registered RGB–LWIR pairs (`491` train / `61` val / `62` test) from **Camo-M3FD** (Velesaca et al., 2026):
* `Camo-M3FD/{train,val,test}/Imgs`
* `Camo-M3FD/{train,val,test}/Thermal`
* `Camo-M3FD/{train,val,test}/GT`

---

## Running Bio-AI 2026 Experiments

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

Evaluates empirical contrast terciles (`Low-c`, `Mid-c`, `High-c`), smooth-background dropout (`concat_sm_p25`, `concat_sm_p50`), blank-thermal dropout (`concat_drop`), unsupervised scalar gating (`gate_raw`), and the same-scene target-erased proxy (`erased_xover` via TELEA inpainting + local sensor grain):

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

## Running SpectralGate-Net v1.0: Wavelet Architecture (`sgn.py`)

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
* `sgn.py` — Core Planck radiance physics + v1.0 Haar-wavelet / D-DRG pipeline (`spectral-wavelet.ipynb` contains the original Kaggle notebook).
* `bioai_paper.tex` — Revised Springer LNCS manuscript (`BioAi-2026_Paper_014_Revised`).
* `figures/` — Publication PDF figures (`fig_miou.pdf`, `fig_tradeoff.pdf`, `fig_alpha.pdf`, `fig_camo_m3fd.pdf`).
* `results/` — Raw JSONL experiment logs:
  * `phase1_resnet18_orig/results.jsonl` (48 runs — Table 1, Figs. 1–3)
  * `phase1_resnet18_hard/results.jsonl` (18 runs — Table 2)
  * `phase1_resnet50_orig/results.jsonl` (13 runs — Table 3)
  * `phase1_camo_erased/results.jsonl` (30 runs — Table 4, Fig. 4)
  * `phase1_camo_m3fd/results.jsonl` (30 runs — earlier cross-frame thermal shuffle baseline)
  * Legacy `sgn.py` v1.0 logs and LaTeX tables (`results_*.json`, `table_*.tex`, `gpu*.log`).

---

## License

Code and experiment logs are released under the **MIT License**. COD10K and Camo-M3FD retain their respective dataset licenses.
