"""Optimize phase-only holograms with SGD and matrix angular-spectrum propagation."""

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy.io import savemat
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix

from loss import EPS_SINGLE, amplitude_mse, fit_intensity, smooth_amplitude
from propagation import (
    ASMMatrixPropagator,
    EPS_DOUBLE,
    Plane,
    centered_axis,
    choose_frequency_grid,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parents[1] / "data"
DEFAULT_IMAGE = DATA_DIR / "1.png"
CHANNELS = {
    "R": (0, 660, 4.186),
    "G": (1, 532, 3.374),
    "B": (2, 473, 3.0),
}
SUMMARY_FIELDS = (
    "image channel lambda_nm target_kind psnr_peaknorm_dB ssim_peaknorm "
    "psnr_lsfit_dB ssim_lsfit time_precompute_s time_optimization_s "
    "time_job_s num_iters phase_file"
).split()


def make_init_phase(kind, source, wavelength, z, quad_a, device):
    if kind == "zero":
        return torch.zeros(source.shape, device=device, dtype=torch.float32)
    if kind == "random":
        rng = np.random.RandomState(5489)
        samples = rng.random_sample(source.width * source.height).reshape(source.shape, order="F")
        data = (2 * math.pi * samples - math.pi).astype(np.float32)
        return torch.from_numpy(data).to(device)
    if abs(z) < 10 * np.spacing(wavelength) or quad_a == 0:
        raise ValueError("Quadratic initialization requires nonzero z and quad_a.")
    x = centered_axis(source.width, source.dx, device)
    y = centered_axis(source.height, source.dy, device)
    return (math.pi / (wavelength * z * quad_a) * (y[:, None].square() + x.square())).float()


def resize_bicubic(image, shape):
    """Half-pixel mapping, symmetric borders, and cubic antialiasing on shrink."""
    scales = [size / length for size, length in zip(shape, image.shape)]
    for axis in sorted(range(2), key=scales.__getitem__):
        scale = scales[axis]
        if scale == 1:
            continue
        length, size = image.shape[axis], shape[axis]
        stretch = min(1, scale)
        centers = (np.arange(size) + 0.5) / scale - 0.5
        left = np.floor(centers - 2 / stretch).astype(np.intp)
        idx = left[:, None] + np.arange(math.ceil(4 / stretch) + 2)
        dist = abs(centers[:, None] - idx) * stretch
        weights = np.select(
            [dist <= 1, dist <= 2],
            [(1.5 * dist - 2.5) * dist**2 + 1, ((-0.5 * dist + 2.5) * dist - 4) * dist + 2],
        )
        weights /= weights.sum(axis=1, keepdims=True)
        idx %= 2 * length
        idx = np.minimum(idx, 2 * length - 1 - idx)
        interp = csr_matrix(
            (weights.ravel(), (np.repeat(np.arange(size), idx.shape[1]), idx.ravel())),
            shape=(size, length),
        )
        interp.eliminate_zeros()
        result = interp @ (image if axis == 0 else image.T)
        image = np.ascontiguousarray(result if axis == 0 else result.T, dtype=np.float32)
    return image


def read_target(path, channel, index, shape):
    with Image.open(path) as img:
        if img.mode in {"1", "L", "I", "F", "LA"} or img.mode.startswith("I;16"):
            data = np.asarray(img.getchannel("L") if img.mode == "LA" else img)
            kind = "gray-fallback"
        else:
            data = np.asarray(img.convert("RGB"))[..., index]
            kind = f"orig-{channel}"
    if data.dtype.kind == "u":
        divisor = np.iinfo(data.dtype).max
    elif data.dtype.kind == "i" and path.suffix.lower() == ".png":
        divisor = 65535  # Some Pillow versions decode 16-bit gray PNG in mode I.
    else:
        divisor = 1
    data = data.astype(np.float32) / divisor
    return np.clip(resize_bicubic(data, shape), 0, 1), kind


def uint8_image(data):
    return np.clip(np.floor(data.astype(np.float64) + 0.5), 0, 255).astype(np.uint8)


def blaze_phase(phase_u8, t_row, t_col):
    height, width = phase_u8.shape
    x = np.floor(255 * np.mod(np.arange(width) / t_row, 1)) if t_row else 0
    y = np.floor(255 * np.mod(np.arange(height)[:, None] / t_col, 1)) if t_col else 0
    holo = np.exp(1j * (2 * math.pi * (phase_u8.astype(np.float64) / 255) - math.pi))
    holo *= np.exp(2j * math.pi * (x / 255))
    holo *= np.exp(2j * math.pi * (y / 255))
    return uint8_image((np.angle(holo) + math.pi) / (2 * math.pi) * 255)


def psnr(mse):
    return -10 * math.log10(mse) if mse > 0 else math.inf


def ssim(recon, target):
    def smooth(image):
        return gaussian_filter(image, sigma=1.5, truncate=5 / 1.5, mode="nearest")

    mu_r, mu_t = smooth(recon), smooth(target)
    mu_rt = mu_r * mu_t
    mu_r, mu_t = mu_r**2, mu_t**2
    var_r = np.maximum(smooth(recon**2) - mu_r, 0)
    var_t = np.maximum(smooth(target**2) - mu_t, 0)
    covariance = smooth(recon * target) - mu_rt
    return float(np.mean(
        ((2 * mu_rt + 0.01**2) * (2 * covariance + 0.03**2))
        / ((mu_r + mu_t + 0.01**2) * (var_r + var_t + 0.03**2))
    ))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def optimize_phase(initial_phase, target, propagate, args):
    phase = initial_phase.requires_grad_()
    target_dl = torch.from_numpy(target).to(phase.device)
    target_amplitude = smooth_amplitude(target_dl)
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam([phase], lr=args.learning_rate, eps=1e-8)
    else:
        optimizer = torch.optim.SGD([phase], lr=args.learning_rate, momentum=args.momentum)
    loss_history = np.empty(args.num_iters, dtype=np.float32)
    psnr_history = np.empty_like(loss_history)
    ssim_history = np.full(args.num_iters, np.nan)
    grad_rms_history = np.empty_like(loss_history)
    target_ref = target.astype(np.float64)
    synchronize(phase.device)
    started = perf_counter()
    for i in range(args.num_iters):
        optimizer.zero_grad(set_to_none=True)
        recon_raw = propagate(phase)
        loss = amplitude_mse(recon_raw, target_amplitude)
        # Keep monitoring PSNR/SSIM in the same intensity domain as the baseline.
        with torch.no_grad():
            recon = fit_intensity(recon_raw, target_dl)
            intensity_mse = (recon - target_dl).square().mean()
        loss.backward()
        grad_rms = (phase.grad.square().mean() + 1e-6).sqrt()
        optimizer.step()
        loss_history[i], grad_rms_history[i], monitor_mse = torch.stack(
            (loss.detach(), grad_rms, intensity_mse.detach())
        ).cpu().numpy()
        psnr_history[i] = psnr(max(float(monitor_mse), EPS_SINGLE))
        if (i + 1) % args.display_every == 0 or i + 1 == args.num_iters:
            ssim_history[i] = ssim(recon.detach().cpu().numpy().astype(np.float64), target_ref)
            print(f"Iter {i + 1}/{args.num_iters} | loss={loss_history[i]:.6f} | "
                  f"PSNR={psnr_history[i]:.3f} dB | SSIM={ssim_history[i]:.4f}")
        del recon_raw, recon, loss, intensity_mse
    synchronize(phase.device)
    return phase.detach(), {
        "loss_history": loss_history,
        "psnr_history": psnr_history,
        "ssim_history": ssim_history,
        "grad_rms_history": grad_rms_history,
    }, perf_counter() - started


@torch.no_grad()
def evaluate_phase(phase, target, propagate):
    wrapped = torch.atan2(phase.sin(), phase.cos()).cpu().numpy()
    phase_u8 = uint8_image((wrapped + math.pi) / (2 * math.pi) * 255)
    saved_phase = (phase_u8.astype(np.float64) / 255 * (2 * math.pi) - math.pi).astype(np.float32)
    raw = propagate(torch.from_numpy(saved_phase).to(phase.device)).cpu().numpy()
    peak = raw.max()
    peaknorm = raw / peak if peak > 0 else raw
    ref = target.astype(np.float64)
    raw = raw.astype(np.float64)
    raw_flat, ref_flat = raw.ravel(), ref.ravel()
    scale = np.dot(raw_flat, ref_flat) / (np.dot(raw_flat, raw_flat) + EPS_DOUBLE)
    fitted = scale * raw
    fitted_mse = float(np.mean((fitted - ref)**2))
    metrics = {
        "psnr_peaknorm": psnr(float(np.mean((peaknorm - ref)**2))),
        "ssim_peaknorm": ssim(peaknorm.astype(np.float64), ref),
        "psnr_lsfit": psnr(fitted_mse),
        "ssim_lsfit": ssim(fitted, ref),
        "psnr_final": psnr(max(fitted_mse, EPS_DOUBLE)),
    }
    metrics["ssim_final"] = metrics["ssim_lsfit"]
    return phase_u8, peaknorm, metrics


def save_overview(path, target, recon, metrics, histories, metadata, destination, shift):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    left = (shift[0] - (destination.width / 2 + 0.5) * destination.dx) * 1e3
    top = (shift[1] - (destination.height / 2 + 0.5) * destination.dy) * 1e3
    extent = (
        left, left + destination.width * destination.dx * 1e3,
        top + destination.height * destination.dy * 1e3, top,
    )
    axes[0, 0].imshow(target, cmap="gray", extent=extent)
    axes[0, 0].set_title(f"Target {metadata['img_tag']} {metadata['target_kind']}")
    axes[0, 1].imshow(recon, cmap="gray", extent=extent)
    axes[0, 1].set_title(f"{metadata['channel']} {metadata['lambda'] * 1e9:.0f}nm  "
                         f"PSNR {metrics['psnr_peaknorm']:.2f} dB, SSIM {metrics['ssim_peaknorm']:.4f}")
    for ax in axes[0]:
        ax.set(xlabel="x (mm)", ylabel="y (mm)")
    iters = np.arange(1, metadata["num_iters"] + 1)
    axes[1, 0].plot(iters, histories["loss_history"], linewidth=1.5)
    axes[1, 0].set(xlabel="Iteration", ylabel="MSE",
                   title=f"Amplitude MSE (opt {metadata['time_optimization']:.1f} s)")
    axes[1, 1].plot(iters, histories["psnr_history"], linewidth=1.5)
    ssim_values = histories["ssim_history"]
    valid = np.isfinite(ssim_values)
    ax_ssim = axes[1, 1].twinx()
    ax_ssim.plot(iters[valid], ssim_values[valid], "-o", color="tab:orange", markersize=4)
    ax_ssim.set_ylabel("SSIM")
    axes[1, 1].set(xlabel="Iteration", ylabel="PSNR (dB)",
                   title=f"PSNR / SSIM (last SSIM={ssim_values[-1]:.4f})")
    for ax in axes[1]:
        ax.grid(True)
    fig.savefig(path)


def save_metrics(metrics_dir, metadata, metrics, histories, phase_path, summary_csv):
    tag = f"{metadata['channel']}_{metadata['lambda'] * 1e9:.0f}_{metadata['img_tag']}"
    base = metrics_dir / f"metrics_{tag}"
    pre = metadata["time_precompute"]
    opt = metadata["time_optimization"]
    job = metadata["time_job"]
    row = [
        metadata["img_tag"], metadata["channel"], round(metadata["lambda"] * 1e9),
        metadata["target_kind"], f"{metrics['psnr_peaknorm']:.4f}", f"{metrics['ssim_peaknorm']:.6f}",
        f"{metrics['psnr_lsfit']:.4f}", f"{metrics['ssim_lsfit']:.6f}",
        f"{pre:.2f}", f"{opt:.2f}", f"{job:.2f}", metadata["num_iters"], str(phase_path),
    ]
    txt_fields = [
        ("image", row[0]), ("target_path", metadata["target_path"]), ("target_kind", row[3]),
        ("channel", row[1]), ("lambda_nm", row[2]), ("num_iters", row[11]),
        *zip(SUMMARY_FIELDS[4:10], row[4:10]),
        ("time_s_per_iter", f"{opt / metadata['num_iters']:.4f}"), ("time_job_s", row[10]),
        ("objective", metadata["objective"]),
    ]
    # Append extensions rather than replacing a suffix in the user's image tag.
    Path(f"{base}.txt").write_text(
        "".join(f"{name:<23}{value}\n" for name, value in txt_fields), encoding="utf-8",
    )
    savemat(f"{base}.mat", {**metadata, **metrics, **histories}, oned_as="column")
    with summary_csv.open("a", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(row)


def run_image(args, device, target_image):
    run_start = perf_counter()
    path = Path(target_image).expanduser().resolve()
    tag = path.stem
    if not path.is_file():
        raise FileNotFoundError(f"Target image not found: {path}. Use --image PATH.")

    source = Plane(args.width, args.height, args.dx0, args.dy0)
    destination = Plane(args.out_width or args.width, args.out_height or args.height, args.dx2, args.dy2)
    shift = (args.shift_x * destination.width * destination.dx,
             args.shift_y * destination.height * destination.dy)
    root = args.output_dir.resolve() / "holograms_rgb_ch_amplitude_mse"
    blazed = args.output_dir.resolve() / "holograms_rgb_ch_amplitude_mse_blazed"
    metrics_dir = root / "metrics"
    summary_csv = root / "metrics_summary.csv"
    n_jobs = len(args.channels)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    for channel in args.channels:
        (root / channel).mkdir(exist_ok=True)
        (blazed / channel).mkdir(parents=True, exist_ok=True)
    if not summary_csv.exists():
        with summary_csv.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(SUMMARY_FIELDS)

    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Using {name}")
    print(f"Target image: {path}")
    print(f"RGB-CH single image: {n_jobs} holograms, num_iters={args.num_iters}, collect={root}")
    print("Optimization objective: amplitude_mse (PSNR/SSIM measured in intensity)")
    generated = 0
    for job_id, channel in enumerate(args.channels, start=1):
        index, nm, t_col = CHANNELS[channel]
        wavelength = nm * 1e-9
        prefix = f"sgd_{nm}_{tag}.png"
        phase_path = root / channel / f"phase_{prefix}"
        print(f"\n----- channel {job_id}/{n_jobs}: {channel}  lambda={nm} nm -----")
        if phase_path.is_file():
            print(f"Skip existing hologram: {phase_path}")
            continue

        grid = choose_frequency_grid(
            source, destination, wavelength, args.z, shift, device,
            args.freq_quality, args.s1_max, (args.s1x_manual, args.s1y_manual),
        )
        print(f"  frequency grid: {grid.width}x{grid.height} "
              f"(s1x={grid.width / source.width:.3g}, s1y={grid.height / source.height:.3g}, "
              f"quality={grid.quality}{', memory capped' if grid.capped else ''})")
        started = perf_counter()
        propagate = ASMMatrixPropagator(
            source, destination, grid, wavelength, args.z, shift, device, args.physical_scale,
        )
        synchronize(device)
        time_precompute = perf_counter() - started
        print(f"Kernel precompute ({channel}): {time_precompute:.2f} s")

        job_start = perf_counter()
        target, kind = read_target(path, channel, index, destination.shape)
        print(f"  target_kind={kind} size={target.shape[0]}x{target.shape[1]} "
              f"min={target.min():.4f} max={target.max():.4f}")
        initial = make_init_phase(args.init_phase, source, wavelength, args.z, args.quad_a, device)
        phase, histories, time_optimization = optimize_phase(initial, target, propagate, args)
        phase_u8, recon, metrics = evaluate_phase(phase, target, propagate)
        del phase, initial, propagate
        time_job = perf_counter() - job_start
        print(f"Optimization: {time_optimization:.2f} s "
              f"({time_optimization / args.num_iters:.3f} s/iter)")
        for label, key in (("peak-norm", "peaknorm"), ("LS-fit", "lsfit")):
            print(f"  PSNR ({label}): {metrics[f'psnr_{key}']:.4f} dB")
            print(f"  SSIM ({label}): {metrics[f'ssim_{key}']:.4f}")
        print(f"  time job: {time_job:.2f} s")

        Image.fromarray(uint8_image(255 * target)).save(root / channel / f"target_{prefix}")
        Image.fromarray(uint8_image(255 * recon)).save(root / channel / f"recon_{prefix}")
        Image.fromarray(blaze_phase(phase_u8, 0, t_col)).save(blazed / channel / phase_path.name)
        metadata = {
            "num_iters": args.num_iters, "lambda": wavelength, "z": args.z, "channel": channel,
            "img_tag": tag, "target_path": str(path), "target_kind": kind,
            "init_phase_type": args.init_phase, "quad_a": args.quad_a,
            "time_precompute": time_precompute, "time_optimization": time_optimization,
            "time_job": time_job, "objective": "amplitude_mse",
        }
        if not args.no_overview:
            overview = metrics_dir / f"overview_{channel}_{nm}_{tag}.png"
            save_overview(overview, target, recon, metrics, histories, metadata, destination, shift)
        save_metrics(metrics_dir, metadata, metrics, histories, phase_path, summary_csv)
        # An existing phase PNG marks a completed job on subsequent runs.
        Image.fromarray(phase_u8).save(phase_path)
        generated += 1
        print(f"Saved hologram: {phase_path}")

    elapsed = perf_counter() - run_start
    (root / "DONE.txt").write_text(
        f"RGB-CH single image finished\ntarget_path    {path}\n"
        f"num_holograms  {n_jobs}\nnum_iters      {args.num_iters}\n"
        f"time_batch_s   {elapsed:.2f}\nsummary_csv    {summary_csv}\n"
        "target_mode    original R/G/B channels (not rgb2gray)\n", encoding="utf-8",
    )
    print(f"\nRGB-CH single image done in {elapsed:.1f} s "
          f"(generated: {generated}, skipped: {n_jobs - generated}). Holograms: {root}")
    if generated == 0:
        print("No optimization ran: all selected channels already have phase files. "
              "Use a new --output-dir to recompute without overwriting them.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE,
                        help=f"Target image (default: {DEFAULT_IMAGE}).")
    parser.add_argument("--channels", nargs="+", choices=CHANNELS, default=list(CHANNELS))
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "pic")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-iters", type=int, default=150)
    parser.add_argument("--display-every", type=int, default=50)
    parser.add_argument("--width", type=int, default=3840, help="Input plane width.")
    parser.add_argument("--height", type=int, default=2160, help="Input plane height.")
    parser.add_argument("--out-width", type=int, help="Output width; defaults to input width.")
    parser.add_argument("--out-height", type=int, help="Output height; defaults to input height.")
    for name in ("dx0", "dy0", "dx2", "dy2"):
        parser.add_argument(f"--{name}", type=float, default=3.6e-6, help="Pixel pitch in meters.")
    parser.add_argument("--z", type=float, default=-0.20, help="Propagation distance in meters.")
    parser.add_argument("--shift-x", type=float, default=0.0, help="Shift in units of output width.")
    parser.add_argument("--shift-y", type=float, default=0.0, help="Shift in units of output height.")
    parser.add_argument("--freq-quality", choices=("auto", "economy", "accurate", "bandlimited", "manual"),
                        default="auto")
    parser.add_argument("--s1-max", type=float, default=3)
    parser.add_argument("--s1x-manual", type=float, default=1)
    parser.add_argument("--s1y-manual", type=float, default=1)
    parser.add_argument("--physical-scale", action="store_true")
    parser.add_argument("--init-phase", choices=("quadratic", "zero", "random"), default="quadratic")
    parser.add_argument("--quad-a", type=float, default=1)
    parser.add_argument("--optimizer", choices=("adam", "sgdm"), default="adam")
    parser.add_argument("--learning-rate", type=float, default=0.15)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--no-overview", action="store_true", help="Skip overview PNG plots.")
    args = parser.parse_args(argv)
    args.channels = list(dict.fromkeys(args.channels))

    positive = (args.dx0, args.dy0, args.dx2, args.dy2, args.learning_rate,
                args.s1_max, args.s1x_manual, args.s1y_manual)
    sizes = (args.width, args.height, args.out_width, args.out_height, args.num_iters, args.display_every)
    if any(value is not None and value < 1 for value in sizes):
        parser.error("Image dimensions, num-iters and display-every must be positive.")
    if any(not math.isfinite(value) or value <= 0 for value in positive):
        parser.error("Pixel pitches, learning rate, and oversampling factors must be finite and positive.")
    if not all(map(math.isfinite, (args.z, args.shift_x, args.shift_y, args.quad_a, args.momentum))):
        parser.error("Distance, shifts, quad-a and momentum must be finite.")
    if args.init_phase == "quadratic" and (abs(args.z) < 10 * np.spacing(660e-9) or args.quad_a == 0):
        parser.error("Quadratic initialization requires nonzero z and quad-a.")
    if not 0 <= args.momentum < 1:
        parser.error("momentum must be in [0, 1).")
    cuda_available = args.device != "cpu" and torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        parser.error("CUDA requested, but this PyTorch installation cannot access CUDA.")
    # Older CUDA memory APIs reject torch.device("cuda") without an index.
    device = torch.device("cuda", torch.cuda.current_device()) if cuda_available else torch.device("cpu")
    try:
        run_image(args, device, args.image)
    except FileNotFoundError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
