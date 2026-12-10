# AntennaNet (Antenna-U-Net)

Phase-only hologram generation with a complex-valued U-Net whose bottleneck is
modulated by an analytic angular-spectrum propagation operator.

## Code map

### Main method (project root)

| File | What it does |
| --- | --- |
| `model.py` | Complex-valued U-Net; applies the analytic ASM operator at the bottleneck and again at two decoder scales; outputs the phase map. |
| `train.py` | Training entry point. |
| `load.py` | Evaluation on DIV2K-style images or the USAF-1951 target (phase maps, reconstructions, metrics, timing). |
| `loss.py` | `NPCC`, `ReconstructionLoss`, `HologramLoss` (phase → ASM reconstruction → reconstruction loss). |
| `ASM.py` | Band-limited angular-spectrum propagation used for numerical reconstruction. |
| `tools.py` | Image loading and colour helpers. |
| `training_plots.py` | Loss-curve plotting. |
| `requirements.txt` | Python dependencies. |
| `complexPyTorch/` | Complex-valued convolution layers. |

### Dual-plane experiment (`dual_plane/`)

| File | What it does |
| --- | --- |
| `load_halfband.py` | Places one image in one half of a 4K canvas, generates its POH and reconstructs it. |

### Baselines (`Comparison_methods/`)

| Directory | Baseline | Entry scripts |
| --- | --- | --- |
| `cnh_based/` | CNH (Augmented HoloNet) | `train.py`, `eval.py`, `eval_usaf.py` |
| `ryu_based/` | Ryu with a depth-embedding block | `train.py`, `load.py`, `load_ryu_holonet_usaf.py` |
| `sfo_based/` | SFO-solver | `flex_train.py`, `eval_test.py`, `load_usaf.py` |

### Native baselines (`Native_methods/`)

Includes three learned baselines (CNH, Ryu, and SFO) and two
non-learning baselines (DPM and SGD).

## Running

```powershell
pip install -r requirements.txt

python train.py
python load.py

cd dual_plane
python load_halfband.py

cd ..\Comparison_methods\cnh_based
python train.py
python eval.py
```

Set `USAF = True` in `load.py` to evaluate the USAF-1951 target.

The Comparison and Native CNH `eval.py` scripts conjugate the phase by default.
Pass `--no-conj` for the original phase, or `--z-mm 205` in Native CNH to
evaluate only at 205 mm.

`checkpoints/` and `model_pth_saved/` hold the training state and the final
weights; `pic/` holds the evaluation images.
