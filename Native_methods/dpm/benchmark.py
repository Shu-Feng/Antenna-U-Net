"""Measure cold and cached DPM phase generation with CUDA events.

Cold measurements include building the transfer function. Neither mode
includes reconstruction, metric evaluation, or file I/O.
"""

import numpy as np
import torch

from dpm import encode_double_phase, make_target_field
from eval import BANDLIMIT, CONVERT, DATA_DIR, HERE, WAVELENGTH_TO_CHANNEL
from propagation import ASMPropagator
from tools import load_target_amplitude

# Benchmark setup
OUTPUT_DIR = HERE / "pic" / "benchmark"
IMAGE_PATH = DATA_DIR / "0805.jpg"
N, M = 2160, 3840
PITCH_VALUES = [3.60e-6]
DISTANCES_MM = [205.0]
WARMUP_ITERATIONS = 3
REPEAT_ITERATIONS = 20


def _stats(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _fmt(name, st):
    return (f"{name}: mean={st['mean']:.2f} ms  median={st['median']:.2f} ms  "
            f"std={st['std']:.2f}  min={st['min']:.2f}  max={st['max']:.2f}")


def measure_cell(target_amp, target_phase, pitch, wavelength, z, cold):
    """Time one (pitch, wavelength, z) cell; returns per-segment sample lists."""
    kwargs = dict(z=z, wavelength=wavelength, pitch=pitch, height=N, width=M,
                  device="cuda", bandlimit=BANDLIMIT)

    def one_frame(prop):
        field = make_target_field(target_amp, target_phase)
        return encode_double_phase(prop(field))

    # Warmup: same shape and same operator, outside every measured window.
    warm_prop = ASMPropagator(**kwargs)
    for _ in range(WARMUP_ITERATIONS):
        one_frame(warm_prop)
    torch.cuda.synchronize()
    del warm_prop

    # In the cached convention H is built once, outside the window.
    cached_prop = None if cold else ASMPropagator(**kwargs)
    torch.cuda.synchronize()

    # start | after H | after field assembly | after propagation | after encode
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    rec = {"total": [], "h_build": [], "cond": [], "prop": [], "encode": []}

    for _ in range(REPEAT_ITERATIONS):
        ev[0].record()
        prop = ASMPropagator(**kwargs) if cold else cached_prop
        ev[1].record()

        field = make_target_field(target_amp, target_phase)
        ev[2].record()

        slm_field = prop(field)
        ev[3].record()

        encode_double_phase(slm_field)
        ev[4].record()
        torch.cuda.synchronize()

        rec["h_build"].append(ev[0].elapsed_time(ev[1]))
        rec["cond"].append(ev[1].elapsed_time(ev[2]))
        rec["prop"].append(ev[2].elapsed_time(ev[3]))
        rec["encode"].append(ev[3].elapsed_time(ev[4]))
        rec["total"].append(ev[0].elapsed_time(ev[4]))
        del prop

    return {k: _stats(v) for k, v in rec.items()}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    time_filename = OUTPUT_DIR / "time_values_dpm_cuda_event.txt"
    torch.cuda.init()
    device_name = torch.cuda.get_device_name(0)
    total_mib = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2

    header = [
        "DPM (double-phase amplitude coding / DPAC) POH generation time",
        "=" * 72,
        f"GPU            : {device_name} ({total_mib:.0f} MiB)",
        f"torch          : {torch.__version__}   CUDA {torch.version.cuda}",
        f"geometry       : N={N}, M={M}, bandlimit={BANDLIMIT}",
        f"primitive      : torch.cuda.Event, per-sample synchronize()",
        f"samples        : warmup={WARMUP_ITERATIONS}, measured={REPEAT_ITERATIONS} "
        f"(all samples averaged)",
        "window         : [field assembly + (cold: H build)] -> "
        "[ASM propagation -> double-phase encode]",
        "excluded       : image loading, reconstruction ASM, PSNR/SSIM, file I/O",
        "NOTE           : absolute ms are GPU specific; compare ratios, not ms.",
        "=" * 72,
        "",
    ]
    for line in header:
        print(line)

    rows = []
    for pitch in PITCH_VALUES:
        for wavelength_nm in sorted(WAVELENGTH_TO_CHANNEL):
            wavelength = wavelength_nm * 1e-9
            channel = WAVELENGTH_TO_CHANNEL[wavelength_nm]
            target_amp = load_target_amplitude(
                path=IMAGE_PATH, channel=channel, width=M, height=N,
                convert=CONVERT, device="cuda",
            )
            target_phase = torch.zeros_like(target_amp)

            for z_mm in DISTANCES_MM:
                z = z_mm * 1e-3
                for cold in (True, False):
                    st = measure_cell(target_amp, target_phase, pitch,
                                      wavelength, z, cold=cold)
                    rows.append({
                        "pitch": pitch, "wavelength_nm": wavelength_nm,
                        "z_mm": z_mm, "mode": "cold" if cold else "cached",
                        "st": st,
                    })
                    print(f"\n[pitch={pitch * 1e6:.2f} um, {wavelength_nm} nm, "
                          f"z={z_mm:.1f} mm, {'cold' if cold else 'cached'}]")
                    print("  " + _fmt("total     ", st["total"]))
                    print("  " + _fmt("H build   ", st["h_build"]))
                    print("  " + _fmt("field asm ", st["cond"]))
                    print("  " + _fmt("propagation", st["prop"]))
                    print("  " + _fmt("encode    ", st["encode"]))

    # ---- canonical three-line summary -------------------------------------
    cached = [r["st"] for r in rows if r["mode"] == "cached"]
    cold = [r["st"] for r in rows if r["mode"] == "cold"]

    avg_total_cached = float(np.mean([s["total"]["mean"] for s in cached]))
    avg_total_cold = float(np.mean([s["total"]["mean"] for s in cold]))
    avg_cond_cached = float(np.mean([s["cond"]["mean"] for s in cached]))
    avg_cond_cold = float(np.mean([s["h_build"]["mean"] + s["cond"]["mean"]
                                   for s in cold]))
    avg_fwd_cached = float(np.mean([s["prop"]["mean"] + s["encode"]["mean"]
                                    for s in cached]))
    avg_prop = float(np.mean([s["prop"]["mean"] for s in cached]))
    avg_encode = float(np.mean([s["encode"]["mean"] for s in cached]))

    summary = [
        "",
        "=" * 72,
        "SUMMARY (mean over all cells and all measured samples)",
        "=" * 72,
        f"Average total POH time (cached H)      : {avg_total_cached:.2f} ms",
        f"Average total POH time (cold H rebuild): {avg_total_cold:.2f} ms",
        f"Average condition-encoding part (cached): {avg_cond_cached:.2f} ms",
        f"Average condition-encoding part (cold)  : {avg_cond_cold:.2f} ms "
        f"(H build {float(np.mean([s['h_build']['mean'] for s in cold])):.2f} + "
        f"field asm {float(np.mean([s['cond']['mean'] for s in cold])):.2f})",
        f"Average network forward part (cached)  : {avg_fwd_cached:.2f} ms "
        f"(propagation {avg_prop:.2f} + encode {avg_encode:.2f})",
        f"Ratio total(cached) / propagation      : "
        f"{avg_total_cached / avg_prop:.2f}x",
    ]
    for line in summary:
        print(line)

    with time_filename.open("w", encoding="utf-8") as f:
        f.write("\n".join(header) + "\n")
        for r in rows:
            st = r["st"]
            f.write(
                f"pitch={r['pitch'] * 1e6:.2f}um, {r['wavelength_nm']}nm, "
                f"{r['z_mm']:.2f}mm, {r['mode']}: "
                f"total={st['total']['mean']:.2f} ms "
                f"(median {st['total']['median']:.2f}, std {st['total']['std']:.2f}), "
                f"H={st['h_build']['mean']:.2f}, cond={st['cond']['mean']:.2f}, "
                f"prop={st['prop']['mean']:.2f}, encode={st['encode']['mean']:.2f}\n"
            )
        f.write("\n".join(summary) + "\n")
    print(f"\nWritten to: {time_filename}")


if __name__ == "__main__":
    main()
