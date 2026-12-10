"""Evaluate native CNH with optional phase conjugation."""

import argparse
import math
import os
import time

# Parse options before loading evaluation dependencies.
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--conj", action=argparse.BooleanOptionalAction, default=True,
    help="Conjugate the saved phase and reconstruct at -z (default).",
)
parser.add_argument(
    "--z-mm", type=float, metavar="MM",
    help="Evaluate one distance instead of the full sweep.",
)
args = parser.parse_args()
if args.z_mm is not None and (not math.isfinite(args.z_mm) or args.z_mm <= 0):
    parser.error("--z-mm must be finite and positive.")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from config import HERE, eval_paths
from holonet import HoloZonePlateNet, InitialDoubleUnet, FinalPhaseOnlyUnet
from utils.pytorch_prototyping.pytorch_prototyping import (
    CHECKPOINT_DEPTHS,
    UNET_BACKEND,
    UNET_FORWARD,
    USE_CHECKPOINTING,
    _checkpoint_active,
)
from propagation_ASM import (
    PROP_BACKEND,
    SIGN_CONVENTION,
    describe_propagation,
    make_zone_plate,
    propagate,
    propagate_reconstruct,
)

imgpath, MODEL_PATH, MODEL_SOURCE = eval_paths()

# Optical setup (OpenCV channels are B, G, R)
CHANNEL = 0               # 0=473 nm | 1=532 nm | 2=660 nm
CHANNEL_TO_WAVELENGTH = {0: 473e-9, 1: 532e-9, 2: 660e-9}
wavelength = CHANNEL_TO_WAVELENGTH[CHANNEL]

pitch = 3.6e-6

n, m = 2160, 3840
pad_n = 2304
pad_top = (pad_n - n) // 2
pad_bottom = pad_n - n - pad_top

# Match the half-wavelength offset used during training.
START_DIS = 0.18
ALPHA = 0.5
END_DIS = 0.05 / wavelength   # 跨度恰为 50 mm → [180.000266, 230.000266] mm，101 点；官方默认 200000
NUM_SPLIT = 100
distance_start = START_DIS + ALPHA * wavelength
distance_end = distance_start + END_DIS * wavelength
distance_values = [
    distance_start + (distance_end - distance_start) * i / NUM_SPLIT
    for i in range(NUM_SPLIT + 1)
]
if args.z_mm is not None:
    distance_values = [args.z_mm * 1e-3]
convert = False

PLATE_NORM = "minmax"

# Keep conjugate, original, and single-distance results separate.
output_suffix = "_conj" if args.conj else ""
if args.z_mm is not None:
    output_suffix = f"{output_suffix or '_orig'}_z{args.z_mm:g}"
output_tag = f"cnh{output_suffix}"
OUT_DIR = HERE / "pic" / f"eval{output_suffix}"
os.makedirs(OUT_DIR, exist_ok=True)
psnr_filename = OUT_DIR / f"psnr_values_{output_tag}.txt"
ssim_filename = OUT_DIR / f"ssim_values_{output_tag}.txt"
time_filename = OUT_DIR / f"time_values_{output_tag}.txt"
SAVE_PHASE = True
SAVE_RECON = False       # 一张 4K png 不小，默认只存相位

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    return 100 if mse < 1e-10 else 20 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    return ssim(img1, img2, data_range=img1.max() - img1.min())


def loadimage(path, channel=2, flip=0, m=3840, n=2160, convert=False):
    """单图 loader，与官方 tools.Loadimage 逐行一致（内联在此，不新增文件）。

    注意与 train.py 里内联的那个不同：官方 tools.Loadimage（本函数）在
    **numpy 阶段**做 srgb→lin，官方 tools.loadimage（train.py 那个）在
    **cuda tensor 阶段**做。本目录 convert 恒为 False，两者数值一致，
    但分支顺序保持各自原样以免埋坑。
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(
            f"cv2.imread 读不到：{path}\n"
            f"  文件存在？ {os.path.isfile(path)}（当前 imgpath = {imgpath}）"
        )
    img2 = cv2.resize(img, (m, n))
    gray = cv2.split(img2)[channel]

    flip = flip % 4
    if flip == 1:
        gray = cv2.flip(gray, flipCode=1)
    if flip == 2:
        gray = cv2.flip(gray, flipCode=0)
    if flip == 3:
        gray = cv2.flip(gray, flipCode=-1)

    gray = gray / 255.0

    if convert is True:
        gray = srgb_to_lin(gray)

    return torch.from_numpy(gray).to(device).float()


def srgb_to_lin(image):
    thresh = 0.04045
    if torch.is_tensor(image):
        low_val = image <= thresh
        im_out = torch.zeros_like(image)
        im_out[low_val] = 25 / 323 * image[low_val]
        im_out[torch.logical_not(low_val)] = (
            (200 * image[torch.logical_not(low_val)] + 11) / 211
        ) ** (12 / 5)
    else:
        im_out = np.where(image <= thresh,
                          image / 12.92,
                          ((image + 0.055) / 1.055) ** (12 / 5))
    return im_out


WARMUP_ITERATIONS = 3

TIME_FILE_HEADER = (
    "POH Generation Time (ms) - CNH v3 (official Augmented HoloNet, two-net, "
    "upstream-style singlecond assembly)\n"
    + "-" * 60 + "\n"
    + "Scope: condition encoding + input assembly + network forward\n"
    + "  v11 / CCNN : input assembly (analytic filter lives inside net.forward)\n"
    + "  CNH        : input assembly + pad + zone plate (point-source band-limited ASM)\n"
    + "  LPLN       : input assembly + learned initial phase\n"
    + "Excluded: image loading, file writing, ASM reconstruction, PSNR/SSIM; no caching.\n"
    + f"Warmup: first {WARMUP_ITERATIONS} forward passes discarded.\n"
    + "Each line = total time of one sample; summary at the end.\n"
    + "-" * 60 + "\n"
)


def timed_poh(build_inputs, run_network):
    """返回 (网络输出, 总耗时 ms, 条件编码耗时 ms)。"""
    if torch.cuda.is_available():
        start_event = torch.cuda.Event(enable_timing=True)
        mid_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        net_inputs = build_inputs()
        mid_event.record()
        output = run_network(*net_inputs)
        end_event.record()
        torch.cuda.synchronize()
        return (
            output,
            start_event.elapsed_time(end_event),
            start_event.elapsed_time(mid_event),
        )

    start = time.perf_counter()
    net_inputs = build_inputs()
    mid = time.perf_counter()
    output = run_network(*net_inputs)
    end = time.perf_counter()
    return output, (end - start) * 1000.0, (mid - start) * 1000.0


for filename, header in ((psnr_filename, ""), (ssim_filename, ""), (time_filename, TIME_FILE_HEADER)):
    with open(filename, "w") as file:
        file.write(header)


# Network assembly
net = HoloZonePlateNet(
    wavelength=wavelength,                # 单条件：λ 固化在实例上（官方原样）
    feature_size=pitch,
    initial_phase=InitialDoubleUnet(6, 16),
    final_phase_only=FinalPhaseOnlyUnet(8, 32, num_in=2),
    distace_box=[distance_values[0]],     # 官方原拼写 distace_box
    target_shape=[1, 1, pad_n, m],
).to(device)

_loaded = torch.load(MODEL_PATH, map_location=device, weights_only=False)
if isinstance(_loaded, dict) and "model_state_dict" in _loaded:
    print(f"已加载训练断点 {MODEL_PATH}（epoch={_loaded.get('epoch')}, "
          f"loss 条目={len(_loaded.get('loss_list', []))}）")
    _loaded = _loaded["model_state_dict"]
net.load_state_dict(_loaded)
net.eval()

n_init = sum(p.numel() for p in net.initial_phase.parameters())
n_final = sum(p.numel() for p in net.final_phase_only.parameters())
print("=" * 62)
print(f"CNH v3 (官方 Augmented HoloNet, 两网络): "
      f"InitialDoubleUnet(6,16) {n_init:,} + "
      f"FinalPhaseOnlyUnet(8,32,2) {n_final:,} = {n_init + n_final:,} 参数")
print(f"  权重文件                  : {MODEL_PATH}")
print(f"  权重来源                  : {MODEL_SOURCE}")
print(f"  phase conjugation         : {args.conj} (-z reconstruction when enabled)")
print(f"  UNET_BACKEND              : {UNET_BACKEND}")
print(f"  UNET_FORWARD              : {UNET_FORWARD}（USE_CHECKPOINTING={USE_CHECKPOINTING}）")
print(f"  CHECKPOINT_DEPTHS         : {CHECKPOINT_DEPTHS}")
print(f"  SIGN_CONVENTION           : {SIGN_CONVENTION}")
print(f"  PROP_BACKEND              : {PROP_BACKEND}")
print(f"  检查点当前是否生效        : {_checkpoint_active() and net.training}"
      f"（net.eval() → 检查点自动关闭，不影响数值）")
print("=" * 62)
describe_propagation()
if PROP_BACKEND == "official":
    print("!! PROP_BACKEND='official'：本次 PSNR 用的是官方 ASM 重建尺子，")
    print("   与 v11/LPLN/CCNN 主表不同，不可直接并列比较。")


# Condition injection
def apply_condition(network, z_value, wavelength, pitch_value):
    """把"当前这一个条件"写进实例上固化的属性，然后 forward 用 ikk=0 索引。

    官方把 λ / pitch / distance_box 固化在实例上，是为了一次评测只覆盖
    "一个波长 + 一个 pitch + 一组距离桶"。本版就是单条件：λ / pitch 已在
    构造时固化，这里只逐样本改写 distance_box（保留官方写法的调用形式）。
    """
    network.wavelength = wavelength
    network.feature_size = [pitch_value, pitch_value]
    network.distance_box = [z_value]
    network.linear_conv = True


def forward_holo(network, input_amp, plate, z_value, wavelength, pitch_value):
    """[原版写法] 条件写进实例属性 → forward(target, trush, ikk, preHb)，ikk 恒为 0。"""
    apply_condition(network, z_value, wavelength, pitch_value)
    return network(input_amp, plate, 0, None)


with torch.no_grad():
    _warm_input = F.pad(
        torch.zeros((1, 1, n, m), dtype=torch.float32, device=device),
        (0, 0, pad_top, pad_bottom), mode="constant", value=0,
    )
    _warm_plate = make_zone_plate(distance_values[0], wavelength, pitch, pad_n, m)
    if PLATE_NORM == "minmax":
        _warm_plate = (_warm_plate - _warm_plate.min()) / (
            _warm_plate.max() - _warm_plate.min() + 1e-8
        )
    else:
        _warm_plate = ((_warm_plate + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
    for _ in range(WARMUP_ITERATIONS):
        timed_poh(
            lambda: (_warm_input, _warm_plate, distance_values[0], wavelength, pitch),
            lambda inp, plate, zz, ww, pp: forward_holo(net, inp, plate, zz, ww, pp),
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)

psnr_values = []
ssim_values = []
all_poh_times = []
all_cond_times = []

wl_nm = int(round(wavelength * 1e9))
pitch_um = pitch * 1e6

input_gray = loadimage(imgpath, channel=CHANNEL, flip=0, m=m, n=n, convert=convert)
target_amp = input_gray.sqrt().view(1, 1, n, m)

for z in tqdm(distance_values, desc=f"CNH v3 SC {pitch_um:.2f}um {wl_nm}nm"):
    with torch.no_grad():
        def _build_inputs():
            input_amp = F.pad(target_amp, (0, 0, pad_top, pad_bottom),
                              mode="constant", value=0)
            plate = make_zone_plate(z, wavelength, pitch, pad_n, m)
            if PLATE_NORM == "minmax":
                plate = (plate - plate.min()) / (plate.max() - plate.min() + 1e-8)
            else:
                plate = ((plate + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
            return input_amp, plate, z, wavelength, pitch

        holo_phase_pad, poh_time_ms, cond_time_ms = timed_poh(
            _build_inputs,
            lambda inp, plate, zz, ww, pp: forward_holo(net, inp, plate, zz, ww, pp),
        )
        all_poh_times.append(poh_time_ms)
        all_cond_times.append(cond_time_ms)

        with open(time_filename, "a") as time_file:
            time_file.write(f"pitch={pitch_um:.2f}um, {wl_nm}nm, "
                            f"{z * 1000:.2f}mm: {poh_time_ms:.2f} ms\n")

        holo_phase = holo_phase_pad[:, :, pad_top:pad_n - pad_bottom, :]
        if args.conj:
            holo_phase = -holo_phase

        if SAVE_PHASE:
            phase_norm = ((holo_phase.squeeze() + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
            cv2.imwrite(
                os.path.join(OUT_DIR,
                             f"phase_{output_tag}_p{pitch_um:.2f}_{wl_nm}nm_{int(z * 1000)}mm.png"),
                np.uint8(phase_norm.cpu().numpy() * 255),
            )

        slm_complex = torch.complex(torch.cos(holo_phase), torch.sin(holo_phase))
        if args.conj:
            recon_complex = propagate(slm_complex, -z, wavelength, pitch)
        else:
            recon_complex = propagate_reconstruct(slm_complex, z, wavelength, pitch)
        recon_np = torch.abs(recon_complex).squeeze().cpu().numpy()

        if SAVE_RECON:
            recon_img = recon_np ** 2
            recon_img /= max(recon_img.max(), 1e-12)
            cv2.imwrite(
                os.path.join(OUT_DIR,
                             f"recon_{output_tag}_p{pitch_um:.2f}_{wl_nm}nm_{int(z * 1000)}mm.png"),
                np.uint8(recon_img * 255),
            )

        target_np = target_amp.squeeze().cpu().numpy()
        psnr_value = psnr(recon_np, target_np)
        ssim_value = compute_ssim(recon_np, target_np)
        psnr_values.append(psnr_value)
        ssim_values.append(ssim_value)

        print(f"pitch: {pitch_um:.2f}um, wavelength: {wl_nm}nm, z: {z * 1000:.1f}mm, "
              f"psnr: {psnr_value:.4f}, ssim: {ssim_value:.4f}, time: {poh_time_ms:.2f} ms")

        with open(psnr_filename, "a") as psnr_file:
            psnr_file.write(f"pitch={pitch_um:.2f}um, {wl_nm}nm, "
                            f"{z * 1000:.2f}mm: PSNR = {psnr_value:.4f} dB\n")
        with open(ssim_filename, "a") as ssim_file:
            ssim_file.write(f"pitch={pitch_um:.2f}um, {wl_nm}nm, "
                            f"{z * 1000:.2f}mm: SSIM = {ssim_value:.4f}\n")

if all_poh_times:
    total_mean = sum(all_poh_times) / len(all_poh_times)
    total_std = (sum((v - total_mean) ** 2 for v in all_poh_times) / len(all_poh_times)) ** 0.5
    cond_mean = sum(all_cond_times) / len(all_cond_times) if all_cond_times else 0.0
    with open(time_filename, "a") as time_file:
        time_file.write("-" * 60 + "\n")
        time_file.write("Scope: condition encoding + input assembly + network forward\n")
        time_file.write(f"Average total POH time: {total_mean:.2f} ms (std {total_std:.2f} ms)\n")
        time_file.write(f"Average condition-encoding part: {cond_mean:.2f} ms\n")
        time_file.write(f"Average network forward part: {total_mean - cond_mean:.2f} ms\n")
    print(f"\nAverage total POH time: {total_mean:.2f} ms "
          f"(condition encoding {cond_mean:.2f} ms, network {total_mean - cond_mean:.2f} ms)")

z_values = np.array(distance_values) * 1000
for name, values, ylabel in (("psnr", psnr_values, "PSNR (dB)"), ("ssim", ssim_values, "SSIM")):
    plt.figure(figsize=(10, 6))
    plt.plot(z_values, values, marker="o",
             label=f"{pitch_um:.2f} um, {wl_nm} nm")
    plt.title("CNH v3 (official Augmented HoloNet, two-net, upstream-style singlecond)")
    plt.xlabel("Distance (mm)")
    plt.ylabel(ylabel)
    if len(z_values) == 1:
        plt.xlim(z_values[0] - 5, z_values[0] + 5)
    if name == "psnr":
        plt.ylim(10, 30)
        plt.yticks(np.arange(0, 31, 5))
    else:
        plt.ylim(0, 1)
    plt.legend(loc="lower left", fontsize=17, markerscale=1.2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{name}_{output_tag}.png")
    plt.close()

print(f"结果已写入 {OUT_DIR}/")
