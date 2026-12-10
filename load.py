import os

import cv2
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

import model as model
import tools
from ASM import ASM_Band_limit


USAF = False   # True: for USAF target, False: for other images

if USAF:
    import runpy

    runpy.run_path(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "load_usaf.py"),
        run_name="__main__",
    )
    raise SystemExit


imgpath = (
    r".\pic\0805.png"
)


# layout: pic/<image_name>/poh|recon|target
PIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pic")
image_name = os.path.splitext(os.path.basename(imgpath.rstrip("\\/")))[0]
if image_name.isdigit():
    image_name = str(int(image_name))  # 0805 -> 805
IMAGE_DIR = os.path.join(PIC_DIR, image_name)
POH_DIR = os.path.join(IMAGE_DIR, "poh")
RECON_DIR = os.path.join(IMAGE_DIR, "recon")
TARGET_DIR = os.path.join(IMAGE_DIR, "target")
for _d in (POH_DIR, RECON_DIR, TARGET_DIR):
    os.makedirs(_d, exist_ok=True)

psnr_values = []
ssim_values = []


def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse < 1.0e-10:
        return 100
    return 20 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    return ssim(img1, img2, data_range=img1.max() - img1.min())


def load_target_amplitude(path, channel, width, height, convert):
    input_image = tools.Loadimage(
        path=path,
        channel=channel,
        flip=0,
        m=width,
        n=height,
        convert=convert,
    )
    intensity = torch.from_numpy(input_image).cuda().float()
    return torch.sqrt(torch.clamp(intensity, min=0.0)).view(
        1,
        1,
        height,
        width,
    )


pitch_values = [3.6e-6, 3.74e-6]
n, m = 2160, 3840
wavelengths = [660e-9, 532e-9, 473e-9]
colors = ["r", "g", "b"]
convert = False
psnr_filename = "psnr_values.txt"
ssim_filename = "ssim_values.txt"
time_filename = "time_values.txt"

with open(psnr_filename, "w") as file:
    file.write("")
with open(ssim_filename, "w") as file:
    file.write("")

# timing scope: condition encoding + input assembly + network forward

# excluded: image I/O, writing, reconstruction, metrics
WARMUP_ITERATIONS = 3



def timed_poh(build_inputs, run_network):
    """Return (network output, total ms, condition-encoding ms).

    build_inputs() returns the network arguments and run_network(*args)
    returns the output. Both intervals are measured with CUDA events on
    the same stream; falls back to perf_counter without CUDA.
    """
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

open(time_filename, "w").close()

# extra scales, must match the training script
EXTRA_SCALES = (4, 2)

MODEL_PATH = "./model_pth_saved/p_antennanet.pth"

net = model.MainNet(
    in_channels=1,
    pitch=pitch_values[0],
    extra_scales=EXTRA_SCALES,
)
net.load_state_dict(
    torch.load(MODEL_PATH)
)
net.cuda()
net.eval()

wavelength_to_channel = {473: 0, 532: 1, 660: 2}

# evaluation range 180-230 mm, step 1 mm;
distance_values = [value * 1e-3 for value in range(150, 181)]
all_poh_times = []
all_cond_times = []

# warm-up, discard the first WARMUP_ITERATIONS runs
with torch.no_grad():
    _warm_amp = torch.zeros((1, 1, n, m), dtype=torch.float32, device="cuda")
    for _ in range(WARMUP_ITERATIONS):
        timed_poh(
            lambda: (torch.complex(_warm_amp, torch.zeros_like(_warm_amp)),),
            lambda x: net(
                x,
                wavelength=wavelengths[0],
                z=distance_values[0],
                pitch=pitch_values[0],
            ),
        )
    torch.cuda.synchronize()

for pitch_value in pitch_values:
  for wavelength in wavelengths:
    wl_nm = int(round(wavelength * 1e9))
    channel = wavelength_to_channel[wl_nm]

    input_image = tools.Loadimage(
        path=imgpath,
        channel=channel,
        flip=0,
        m=m,
        n=n,
        convert=convert,
    )
    target_image = tools.lin_to_srgb(input_image) if convert else input_image
    cv2.imwrite(
        os.path.join(TARGET_DIR, f"target_{wl_nm}nm.png"),
        np.uint8(target_image * 255),
    )

    target_amp = load_target_amplitude(
        path=imgpath,
        channel=channel,
        width=m,
        height=n,
        convert=convert,
    )
    psnr_values_wavelength = []
    ssim_values_wavelength = []

    for z in tqdm(distance_values):
        with torch.no_grad():
            def _build_inputs():
                return (
                    torch.complex(target_amp, torch.zeros_like(target_amp)),
                )

            holo_phase, poh_time_ms, cond_time_ms = timed_poh(
                _build_inputs,
                lambda x: net(x, wavelength, z, pitch=pitch_value),
            )
            all_poh_times.append(poh_time_ms)
            all_cond_times.append(cond_time_ms)

            with open(time_filename, "a") as file:
                file.write(
                    f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                    f"{z * 1000:.2f}mm: {poh_time_ms:.2f} ms\n"
                )

            phase_norm = (
                (holo_phase.squeeze() + torch.pi) % (2.0 * torch.pi)
            ) / (2.0 * torch.pi)
            cv2.imwrite(
                os.path.join(
                    POH_DIR,
                    f"phase_p{pitch_value * 1e6:.2f}_"
                    f"{wl_nm}nm_{int(z * 1000)}mm.png",
                ),
                np.uint8(phase_norm.cpu().numpy() * 255),
            )

            slm_complex = torch.complex(
                torch.cos(holo_phase),
                torch.sin(holo_phase),
            )
            recon_complex = ASM_Band_limit(
                uin=slm_complex,
                z=-z,
                lamda=wavelength,
                pitch=pitch_value,
                bandlimit="limit",
                cut="cut",
            )
            recon_amp = torch.abs(recon_complex).squeeze().cpu().numpy()
            recon_intensity = recon_amp * recon_amp
            recon_image = recon_intensity / max(
                recon_intensity.max(),
                1e-12,
            )
            cv2.imwrite(
                os.path.join(
                    RECON_DIR,
                    f"recon_p{pitch_value * 1e6:.2f}_"
                    f"{wl_nm}nm_{int(z * 1000)}mm.png",
                ),
                np.uint8(recon_image * 255),
            )

            target_amp_np = target_amp.cpu().numpy().squeeze()
            psnrr = psnr(recon_amp, target_amp_np)
            ssim_value = compute_ssim(recon_amp, target_amp_np)
            psnr_values_wavelength.append(psnrr)
            ssim_values_wavelength.append(ssim_value)

            print(
                f"wavelength: {wl_nm}nm, z: {z * 1000:.1f}mm, "
                f"psnr: {psnrr:.4f}, ssim: {ssim_value:.4f}"
            )
            with open(psnr_filename, "a") as file:
                file.write(
                    f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, {z * 1000:.2f}mm: "
                    f"PSNR = {psnrr:.4f} dB\n"
                )
            with open(ssim_filename, "a") as file:
                file.write(
                    f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, {z * 1000:.2f}mm: "
                    f"SSIM = {ssim_value:.4f}\n"
                )

    psnr_values.append(psnr_values_wavelength)
    ssim_values.append(ssim_values_wavelength)

if all_poh_times:
    total_mean = sum(all_poh_times) / len(all_poh_times)
    total_std = (
        sum((value - total_mean) ** 2 for value in all_poh_times)
        / len(all_poh_times)
    ) ** 0.5
    cond_mean = (
        sum(all_cond_times) / len(all_cond_times) if all_cond_times else 0.0
    )
    with open(time_filename, "a") as time_file:
        time_file.write("-" * 60 + "\n")
        time_file.write(
            "Scope: condition encoding + input assembly + network forward\n"
        )
        time_file.write(
            f"Average total POH time: {total_mean:.2f} ms "
            f"(std {total_std:.2f} ms)\n"
        )
        time_file.write(f"Average condition-encoding part: {cond_mean:.2f} ms\n")
        time_file.write(
            f"Average network forward part: {total_mean - cond_mean:.2f} ms\n"
        )
    print(
        f"\nAverage total POH time: {total_mean:.2f} ms "
        f"(condition encoding {cond_mean:.2f} ms, "
        f"network {total_mean - cond_mean:.2f} ms)"
    )


z_values = np.array(distance_values) * 1000
plt.figure(figsize=(10, 6))
for i, (pitch_value, wavelength) in enumerate(
    ( (pitch_value, wavelength)
      for pitch_value in pitch_values
      for wavelength in wavelengths )
):
    plt.plot(
        z_values,
        psnr_values[i],
        marker="o",
        color=colors[i % len(colors)],
        label=f"{pitch_value * 1e6:.2f} um, {int(round(wavelength * 1e9))} nm",
    )
plt.title("AntennaNet (no residual, no mask, multi-scale propagation)")
plt.ylim(10, 30)
plt.yticks(np.arange(0, 31, 5))
plt.xlabel("Distance (mm)")
plt.ylabel("PSNR (dB)")
plt.legend(loc="lower left", fontsize=17, markerscale=1.2)
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
for i, (pitch_value, wavelength) in enumerate(
    ( (pitch_value, wavelength)
      for pitch_value in pitch_values
      for wavelength in wavelengths )
):
    plt.plot(
        z_values,
        ssim_values[i],
        marker="o",
        color=colors[i % len(colors)],
        label=f"{pitch_value * 1e6:.2f} um, {int(round(wavelength * 1e9))} nm",
    )
plt.title("AntennaNet (no residual, no mask, multi-scale propagation)")
plt.xlabel("Distance (mm)")
plt.ylabel("SSIM")
plt.ylim(0, 1)
plt.legend(loc="lower left", fontsize=17, markerscale=1.2)
plt.grid(True)
plt.tight_layout()
plt.show()
