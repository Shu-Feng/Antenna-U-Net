"""Evaluate native Ryu on a natural image."""

import os

import cv2
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

import model as ryu_model
import tools
from ASM import ASM_Band_limit
from config import DATA_DIR, HERE, weights_path
from propagation import backend_description, propagate_reconstruct


# =====================================================================
# 配置
# =====================================================================

OUTPUT_TAG = "ryu"
OUT_DIR = HERE / "pic" / "eval"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 网络结构必须与训练时**完全一致**，否则 load_state_dict 报错
NET_KWARGS = dict(
    in_channels=1,
    nf0=8,
    num_down=4,
    max_channels=128,
    fuse_mode="sum",
)

# 评测用的重建传播算子：主表固定 "asm"（与 v11 等所有方法一致）
RECON_BACKEND = "asm"

# Use either the final weights or the training checkpoint.
USE_LATEST_CKPT = False
WEIGHTS_PATH = weights_path(USE_LATEST_CKPT)

# 扫描范围：训练区间 180-230 用实线，外推区间用虚线（150-179 / 231-260）
TRAIN_RANGE = (180, 230)
imgpath = os.path.expanduser(os.environ.get("RYU_IMG_PATH") or DATA_DIR / "0805.jpg")

WAVELENGTH = 532e-9
PITCH = 3.6e-6
IMAGE_CHANNEL = 1
# Keep the legacy evaluation loop to one fixed optical condition.
pitch_values = [PITCH]
wavelengths = [WAVELENGTH]
wavelength_to_channel = {532: IMAGE_CHANNEL}
colors = ["tab:blue"]

n, m = 2160, 3840
convert = False
distance_values = [value * 1e-3 for value in range(180, 231)]

PSNR_YLIM = (10, 30)
SSIM_YLIM = (0, 1)

WARMUP_ITERATIONS = 3

psnr_filename = os.path.join(OUT_DIR, f"psnr_values_{OUTPUT_TAG}.txt")
ssim_filename = os.path.join(OUT_DIR, f"ssim_values_{OUTPUT_TAG}.txt")
time_filename = os.path.join(OUT_DIR, f"time_values_{OUTPUT_TAG}.txt")
psnr_png = os.path.join(OUT_DIR, f"psnr_curve_{OUTPUT_TAG}.png")
ssim_png = os.path.join(OUT_DIR, f"ssim_curve_{OUTPUT_TAG}.png")


def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse < 1.0e-10:
        return 100
    return 20 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    return ssim(img1, img2, data_range=img1.max() - img1.min())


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
        return (output,
                start_event.elapsed_time(end_event),
                start_event.elapsed_time(mid_event))

    start = time.perf_counter()
    net_inputs = build_inputs()
    mid = time.perf_counter()
    output = run_network(*net_inputs)
    end = time.perf_counter()
    return output, (end - start) * 1000.0, (mid - start) * 1000.0


# =====================================================================
# 加载网络
# =====================================================================

net = ryu_model.RyuNet(**NET_KWARGS)

if not os.path.isfile(WEIGHTS_PATH):
    raise FileNotFoundError(
        f"找不到权重文件：{WEIGHTS_PATH}\n"
        + ("（USE_LATEST_CKPT=True 时要求训练至少跑完 1 个 epoch，"
           "断点才存在。）\n" if USE_LATEST_CKPT else "")
        + "Run train.py or set RYU_MODEL_PATH."
    )
if not os.path.isfile(imgpath):
    raise FileNotFoundError(f"Ryu image not found: {imgpath}. Set RYU_IMG_PATH.")
os.makedirs(OUT_DIR, exist_ok=True)

# 先看一眼是不是断点格式，是就顺便报一下训练到第几个 epoch
_meta = torch.load(WEIGHTS_PATH, map_location="cpu")
if isinstance(_meta, dict) and "model_state_dict" in _meta:
    _epoch_in_ckpt = _meta.get("epoch", None)
    if _epoch_in_ckpt is not None:
        print(f"从断点加载：已完成 epoch {int(_epoch_in_ckpt) + 1}")
del _meta

# 自动适配键名：旧权重（unfolded 键名）与新版（patched / nested 键名）都能直接吃，
# 无需手改。细节见 ryu_net.load_weights_auto。
ryu_model.load_weights_auto(net, WEIGHTS_PATH)
net.to(device)
net.eval()

print(f"权重来源: {WEIGHTS_PATH}")

print(net.describe())
print(f"评测重建传播: {backend_description(RECON_BACKEND)}")

TIME_FILE_HEADER = (
    "POH Generation Time (ms)\n"
    + "-" * 60 + "\n"
    + "Scope: condition encoding + input assembly + network forward\n"
    + "  v11 / CCNN : input assembly (analytic filter lives inside net.forward)\n"
    + "  CNH        : input assembly + pad + zone plate (point-source band-limited ASM)\n"
    + "  LPLN       : input assembly + learned initial phase\n"
    + "  ryu: input assembly (parameter embeddings live inside net.forward)\n"
    + "Excluded: image loading, file writing, ASM reconstruction, PSNR/SSIM; no caching.\n"
    + f"Warmup: first {WARMUP_ITERATIONS} forward passes discarded.\n"
    + "Each line = total time of one sample; summary at the end.\n"
    + "-" * 60 + "\n"
)

for path in (psnr_filename, ssim_filename):
    with open(path, "w") as file:
        file.write("")
with open(time_filename, "w") as file:
    file.write(TIME_FILE_HEADER)


# =====================================================================
# 预热
# =====================================================================

all_poh_times = []
all_cond_times = []

with torch.no_grad():
    warm_amp = torch.zeros((1, 1, n, m), dtype=torch.float32, device=device)
    for _ in range(WARMUP_ITERATIONS):
        timed_poh(
            lambda: (torch.complex(warm_amp, torch.zeros_like(warm_amp)),),
            lambda x: net(x, z=distance_values[0]),
        )
    if device.type == "cuda":
        torch.cuda.synchronize()


# =====================================================================
# Evaluate the fixed wavelength and pitch over the distance grid.
# =====================================================================

psnr_values = []
ssim_values = []
phase_dir = os.path.join(OUT_DIR, "phase_maps")
recon_dir = os.path.join(OUT_DIR, "recon_maps")
os.makedirs(phase_dir, exist_ok=True)
os.makedirs(recon_dir, exist_ok=True)

for pitch_value in pitch_values:
    for wavelength in wavelengths:
        wl_nm = int(round(wavelength * 1e9))
        channel = wavelength_to_channel[wl_nm]

        input_image = tools.Loadimage(
            path=imgpath, channel=channel, flip=0, m=m, n=n, convert=convert)
        target_image = tools.lin_to_srgb(input_image) if convert else input_image
        cv2.imwrite(os.path.join(OUT_DIR, f"target_ryu_{wl_nm}nm.png"),
                    np.uint8(target_image * 255))

        target_amp = torch.sqrt(
            torch.clamp(torch.from_numpy(input_image).to(device).float(), min=0.0)
        ).view(1, 1, n, m)

        psnr_values_wavelength = []
        ssim_values_wavelength = []

        for z in tqdm(distance_values,
                      desc=f"pitch={pitch_value * 1e6:.2f}um {wl_nm}nm"):
            with torch.no_grad():
                holo_phase, poh_time_ms, cond_time_ms = timed_poh(
                    lambda: (torch.complex(target_amp,
                                           torch.zeros_like(target_amp)),),
                    lambda x: net(x, z=z),
                )
            all_poh_times.append(poh_time_ms)
            all_cond_times.append(cond_time_ms)

            with open(time_filename, "a") as file:
                file.write(f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                           f"{z * 1000:.2f}mm: {poh_time_ms:.2f} ms\n")

            phase_norm = ((holo_phase.squeeze() + torch.pi) % (2.0 * torch.pi)) / (
                2.0 * torch.pi)
            cv2.imwrite(
                os.path.join(phase_dir,
                             f"phase_{OUTPUT_TAG}_p{pitch_value * 1e6:.2f}_"
                             f"{wl_nm}nm_{int(z * 1000)}mm.png"),
                np.uint8(phase_norm.cpu().numpy() * 255),
            )

            # 重建：评测固定用 ASM 带限（与其它方法统一口径）
            slm_complex = torch.complex(torch.cos(holo_phase),
                                        torch.sin(holo_phase))
            recon_complex = ASM_Band_limit(
                uin=slm_complex, z=-z, lamda=wavelength, pitch=pitch_value,
                bandlimit="limit", cut="cut",
            )
            recon_amp = torch.abs(recon_complex).squeeze().cpu().numpy()
            recon_intensity = recon_amp * recon_amp
            recon_image = recon_intensity / max(recon_intensity.max(), 1e-12)
            cv2.imwrite(
                os.path.join(recon_dir,
                             f"recon_{OUTPUT_TAG}_p{pitch_value * 1e6:.2f}_"
                             f"{wl_nm}nm_{int(z * 1000)}mm.png"),
                np.uint8(recon_image * 255),
            )

            target_amp_np = target_amp.cpu().numpy().squeeze()
            psnrr = psnr(recon_amp, target_amp_np)
            ssim_value = compute_ssim(recon_amp, target_amp_np)
            psnr_values_wavelength.append(psnrr)
            ssim_values_wavelength.append(ssim_value)

            in_train = TRAIN_RANGE[0] <= z * 1000 <= TRAIN_RANGE[1]
            print(f"wavelength: {wl_nm}nm, z: {z * 1000:.1f}mm "
                  f"[{'train' if in_train else 'EXTRAPOLATE'}], "
                  f"psnr: {psnrr:.4f}, ssim: {ssim_value:.4f}")

            with open(psnr_filename, "a") as file:
                file.write(f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                           f"{z * 1000:.2f}mm: PSNR = {psnrr:.4f} dB\n")
            with open(ssim_filename, "a") as file:
                file.write(f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                           f"{z * 1000:.2f}mm: SSIM = {ssim_value:.4f}\n")

        psnr_values.append(psnr_values_wavelength)
        ssim_values.append(ssim_values_wavelength)


# =====================================================================
# 计时汇总
# =====================================================================

if all_poh_times:
    total_mean = sum(all_poh_times) / len(all_poh_times)
    total_std = (sum((v - total_mean) ** 2 for v in all_poh_times)
                 / len(all_poh_times)) ** 0.5
    cond_mean = sum(all_cond_times) / len(all_cond_times) if all_cond_times else 0.0
    with open(time_filename, "a") as time_file:
        time_file.write("-" * 60 + "\n")
        time_file.write("Scope: condition encoding + input assembly + network forward\n")
        time_file.write(f"Average total POH time: {total_mean:.2f} ms "
                        f"(std {total_std:.2f} ms)\n")
        time_file.write(f"Average condition-encoding part: {cond_mean:.2f} ms\n")
        time_file.write(f"Average network forward part: "
                        f"{total_mean - cond_mean:.2f} ms\n")
    print(f"\nAverage total POH time: {total_mean:.2f} ms "
          f"(condition encoding {cond_mean:.2f} ms, "
          f"network {total_mean - cond_mean:.2f} ms)")


# =====================================================================
# 画图（训练区间实线 + 外推区间虚线）
# =====================================================================

z_values = np.array(distance_values) * 1000


def plot_curves(values, ylabel, title, ylim, out_path, ticks_step):
    plt.figure(figsize=(10, 6))
    for i, (pitch_value, wavelength) in enumerate(
            (pitch_value, wavelength)
            for pitch_value in pitch_values
            for wavelength in wavelengths):
        curve = np.array(values[i])
        color = colors[i % len(colors)]
        label = f"{pitch_value * 1e6:.2f} um, {int(round(wavelength * 1e9))} nm"
        train_mask = (z_values >= TRAIN_RANGE[0]) & (z_values <= TRAIN_RANGE[1])
        plt.plot(z_values[train_mask], curve[train_mask], marker="o",
                 color=color, label=label, linewidth=1.8)
        for mask in (z_values < TRAIN_RANGE[0], z_values > TRAIN_RANGE[1]):
            if mask.any():
                plt.plot(z_values[mask], curve[mask], marker="o",
                         color=color, linestyle="--", linewidth=1.4, alpha=0.75)
    plt.axvspan(TRAIN_RANGE[0], TRAIN_RANGE[1], color="gray", alpha=0.08)
    plt.title(title)
    plt.ylim(*ylim)
    plt.yticks(np.arange(0, ylim[1] + 1, ticks_step))
    plt.xlabel("Distance (mm)")
    plt.ylabel(ylabel)
    plt.legend(loc="lower left", fontsize=15, markerscale=1.2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"saved {out_path}")


plot_curves(
    psnr_values, "PSNR (dB)",
    "Ryu 2022 baseline\n"
    "solid = trained range 180-230 mm, dashed = extrapolation",
    PSNR_YLIM, psnr_png, 5)
plot_curves(
    ssim_values, "SSIM",
    "Ryu 2022 baseline\n"
    "solid = trained range 180-230 mm, dashed = extrapolation",
    SSIM_YLIM, ssim_png, 0.2)

print(f"\n所有结果已写入 {OUT_DIR}")
