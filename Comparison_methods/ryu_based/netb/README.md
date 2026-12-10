# Net-B cascade (Ryu et al. 2022, net B)

Two-subnetwork HoloNet cascade with three parameter embedding blocks at each
bottleneck (depth / wavelength / pitch). This folder is the ported,
cleaned-up version of the Net-B implementation; it is the only baseline here
that contains the full pipeline (initial phase -> propagation to the SLM plane
-> final phase).

## Structure

| file | content |
|---|---|
| `holonet_unet.py` | encoder/decoder U-Net with an explicit bottleneck (HoloNet block layout) |
| `depth_embedding.py` | `1 -> 256 -> 256 -> 256` MLP, no bias, ReLU after every layer (131,328 params) |
| `ryu_net.py` | `HoloNetSubnetwork`, the two-subnetwork cascade, padding/cropping |
| `propagation.py` | band-limited ASM and Fresnel transfer-function operators |
| `ASM.py` | `ASM_Band_limit` |
| `loss.py` | `NPCC` / `ReconstructionLoss`, `VGGPerceptualLoss` / `PaperStyleLoss`, `build_loss`, `HologramLoss` (phase -> propagation -> loss) |
| `model.py` | facade: `RyuHoloNet`, `DepthEmbeddingBlock`, `NET_KWARGS` |
| `config.py` | shared `NET_KWARGS`, wavelength / pitch / distance grids |
| `train.py`, `load.py` | training and DIV2K evaluation |
| `check_model.py` | structural smoke test (no data needed) |

## Default configuration

* stride 4, 4 downsampling levels, channels `16 -> 128 -> 256 -> 256 -> 256`
* bottleneck 256 channels; at a 1024x1024 input it is exactly `4x4x256`
* three embeddings per subnetwork (depth, wavelength, pitch), summed and added
  to the bottleneck (not concatenated); each block is `1 -> 256 -> 256 -> 256`
* subnetwork 1: amplitude -> initial phase; the field `A * exp(j * phase)` is
  propagated to the SLM plane; subnetwork 2 takes `[|E|, angle(E)]` -> final phase
* output activation `Hardtanh(-pi, pi)`
* total 61,428,466 trainable parameters (787,968 in embeddings)

## Run

```powershell
python check_model.py   # structure / parameter check
python train.py         # DIV2K d1, 40 epochs, out_netb_rgb/
python load.py          # PSNR / SSIM vs depth, out_netb_rgb/
```

## Notes

* The authors did not release code. The per-level channel widths follow the
  paper's Fig. 3; block internals are `conv -> ReLU -> BN` as described there.
* This implementation trains at 2160x3840 (padded to 2304x3840), so the
  bottleneck is `9x15x256`; the paper's `4x4x256` holds at 1024x1024.
* The scalars are normalized to `[-1, 1]` over the training ranges before the
  fully connected layers. The reconstruction operator defaults to band-limited
  ASM (`PROP_BACKEND = "asm"`); `"fresnel"` reproduces Eq. (2) of the paper.
* The paper's Net-B conditions on depth only; the wavelength and pitch
  embeddings are an extension for the multi-condition comparison.
* Training, validation, and evaluation use blue at 473 nm, green at 532 nm,
  and red at 660 nm. Retrain for the corrected RGB targets; weights from the
  old `out_netb/` run were trained on green targets at all three wavelengths.
* The GPU memory cost is high: two 60M-parameter subnetworks at 4K input.

U-Net block layout follows HoloNet (Peng et al., ACM TOG 2020).
