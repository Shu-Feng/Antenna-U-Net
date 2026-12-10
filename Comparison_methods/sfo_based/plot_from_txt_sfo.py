"""

"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

psnr_filename = os.path.join(SCRIPT_DIR, "psnr_values_sfo_based.txt")
ssim_filename = os.path.join(SCRIPT_DIR, "ssim_values_sfo_based.txt")

MODEL_NAME = "SFO"  # SSIM
SHOW_FIGS = True
SAVE_FIGS = True
SAVE_DPI = 100

MATCH_COMPARISON_FIG = True

FONT_SIZE = 30                 # plot_total.py: plt.rcParams.update({'font.size': 30})
MARKER_SIZE = 8
LINE_WIDTH = 2
LEGEND_FONTSIZE = 18
LEGEND_NCOL = 2
LEGEND_LOC = "upper right"  # 0.09~0.56，
# 0.6~1.0 blank area for the legend

Z_RANGE = (None, None)
PITCH_SELECT = None
WAVELENGTH_SELECT = None
OUT_SUFFIX = ""
X_TICK_STEP = 20
X_MAX_TICKS = 8

PITCH_ORDER = ["3.60", "3.74", "4.50"]

PITCH_MARKER = {
    "3.60": ("o", True),
    "3.74": ("^", False),
    "4.50": ("s", False),
}
HOLLOW_SIZE_BONUS = 1.0
MARKER_EDGE_WIDTH = 1.8
HOLLOW_FACE_COLOR = "white"

SHOW_AVERAGE_LINE = True
AVERAGE_RGB = (218, 165, 32)
AVERAGE_LINE_WIDTH = 3.0
AVERAGE_LINE_STYLE = "-"  # ':' dotted line
AVERAGE_LABEL = "SFO Average"
# variance text ----
SHOW_AVERAGE_TEXT = False  # show Variance text; keep False for line only
AVERAGE_TEXT_MODE = "auto"
AVERAGE_TEXT_XY = (0.5, 0.35)
AVERAGE_TEXT_X = 0.5
AVERAGE_TEXT_OFFSET = 0.13
AVERAGE_TEXT_HA = "center"  # 'right'
AVERAGE_TEXT_FONTSIZE = 26
AVERAGE_TEXT_COLOR = "black"
AVERAGE_TEXT_BBOX = False
# unit suffix
AVERAGE_DECIMALS = {"PSNR": 2, "SSIM": 4}
AVERAGE_VAR_DECIMALS = {"PSNR": 2, "SSIM": 4}
AVERAGE_UNIT = {"PSNR": " dB", "SSIM": ""}
# ======================================================================

WAVELENGTH_ORDER = [660, 532, 473]
WAVELENGTH_RGB = {
    660: (215, 16, 21),
    532: (63, 155, 61),
    473: (44, 163, 200),
}

METRICS = [
    dict(
        name="PSNR",
        filename=psnr_filename,
        title="PSNR",
        out="psnr_curve_sfo_based.png",
        ylim=(0, 30),
        yticks=[0, 5, 10, 15, 20, 25, 30],
        yticklabels=["0", "5", "10", "15", "20", "25", "30"],
        break_center=None,
        break_h=None,
        tick_step=1.0,
        tick_decimals=0,
    ),
    dict(
        name="SSIM",
        filename=ssim_filename,
        title="SSIM",
        out="ssim_curve_sfo_based.png",
        ylim=(0, 1.0),
        yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        yticklabels=["0", "0.2", "0.4", "0.6", "0.8", "1.0"],
        break_center=None,
        break_h=None,
        tick_step=0.05,
        tick_decimals=2,
    ),
]

BREAK_W = 0.015

LINE_RE = re.compile(
    r"pitch\s*=\s*(?P<pitch>[\d.]+)\s*um\s*,\s*"
    r"(?P<wl>\d+)\s*nm\s*,\s*"
    r"(?P<z>[\d.]+)\s*mm\s*:\s*"
    r"(?P<name>[A-Za-z]+)\s*=\s*(?P<val>[\d.]+)"
)
# ================================================================


def parse_data_file(filename, value_type):
    data = {}
    if not os.path.isfile(filename):
        print(f"Warning: File {filename} not found. Skipping...")
        return data

    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = LINE_RE.search(line)
            if not m or m.group("name").upper() != value_type.upper():
                continue

            key = (f"{float(m.group('pitch')):.2f}", int(m.group("wl")))
            slot = data.setdefault(key, {"z": [], "val": []})
            slot["z"].append(float(m.group("z")))
            slot["val"].append(float(m.group("val")))

    return data


def selected_pitches():
    if PITCH_SELECT is None:
        return list(PITCH_ORDER)

    want = {f"{float(p):.2f}" for p in PITCH_SELECT}
    picked = [p for p in PITCH_ORDER if p in want]
    missing = want - set(picked)
    if missing:
        print(f"Warning: {sorted(missing)} in PITCH_SELECT not in PITCH_ORDER, ignored")
    return picked


def selected_wavelengths():
    if WAVELENGTH_SELECT is None:
        return list(WAVELENGTH_ORDER)

    want = {int(w) for w in WAVELENGTH_SELECT}
    picked = [w for w in WAVELENGTH_ORDER if w in want]
    missing = want - set(picked)
    if missing:
        print(f"Warning: {sorted(missing)} in WAVELENGTH_SELECT not in WAVELENGTH_ORDER, ignored")
    return picked


def z_mask(z_vals, z_range):
    lo, hi = z_range
    mask = np.ones(z_vals.shape, dtype=bool)
    if lo is not None:
        mask &= z_vals >= float(lo)
    if hi is not None:
        mask &= z_vals <= float(hi)
    return mask


def draw_axis_break(ax, y_center, h, w=BREAK_W):
    trans = ax.get_yaxis_transform()
    yy = np.linspace(y_center - h / 2, y_center + h / 2, 7)
    xx = [0, -w, w, -w, w, -w, 0]

    ax.plot([0, 0], [y_center - h / 2, y_center + h / 2],
            color="white", linewidth=4, transform=trans, clip_on=False, zorder=10)
    ax.plot(xx, yy,
            color="black", linewidth=1.5, transform=trans, clip_on=False, zorder=11)


def apply_yaxis(ax, all_vals, metric):
    if MATCH_COMPARISON_FIG:
        ax.set_ylim(*metric["ylim"])
        ax.set_yticks(metric["yticks"])
        if metric.get("yticklabels"):
            ax.set_yticklabels(metric["yticklabels"])
        if metric.get("break_center") is not None:
            draw_axis_break(ax, metric["break_center"], metric["break_h"])
        return

    step = metric["tick_step"]
    lo = np.floor(min(all_vals) / step) * step
    hi = np.ceil(max(all_vals) / step) * step
    if hi - lo < step * 2:
        lo -= step
        hi += step
    ax.set_ylim(lo, hi)

    nd = metric["tick_decimals"]
    ticks = np.arange(lo, hi + step * 0.5, step)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:.{nd}f}" if nd else f"{t:.0f}" for t in ticks])


def draw_average_line(ax, vals, metric):
    if not SHOW_AVERAGE_LINE or not vals:
        return None

    arr = np.asarray(vals, dtype=float)
    avg = float(arr.mean())
    var = float(arr.var())

    name = metric["name"].upper()
    nd = AVERAGE_DECIMALS.get(name, 4)
    vnd = AVERAGE_VAR_DECIMALS.get(name, 4)
    unit = AVERAGE_UNIT.get(name, "")

    rgb = AVERAGE_RGB
    color = tuple(v / 255.0 for v in rgb)
    line_kw = dict(
        color=color,
        linewidth=AVERAGE_LINE_WIDTH,
        linestyle=AVERAGE_LINE_STYLE,
        zorder=3,
    )
    if AVERAGE_LABEL:  # "" -> not in legend
        line_kw["label"] = AVERAGE_LABEL
    ax.axhline(avg, **line_kw)

    if SHOW_AVERAGE_TEXT:
        if AVERAGE_TEXT_MODE == "fixed" and AVERAGE_TEXT_XY is not None:
            tx, ty, va = AVERAGE_TEXT_XY[0], AVERAGE_TEXT_XY[1], "center"
        else:
            y0, y1 = ax.get_ylim()
            frac = 0.5 if y1 == y0 else (avg - y0) / (y1 - y0)
            if frac >= 0.5:
                tx, ty, va = AVERAGE_TEXT_X, frac - AVERAGE_TEXT_OFFSET, "top"
            else:
                tx, ty, va = AVERAGE_TEXT_X, frac + AVERAGE_TEXT_OFFSET, "bottom"
            ty = min(max(ty, 0.03), 0.97)

        kw = {"zorder": 9, "color": AVERAGE_TEXT_COLOR}
        if AVERAGE_TEXT_FONTSIZE:
            kw["fontsize"] = AVERAGE_TEXT_FONTSIZE
        if AVERAGE_TEXT_BBOX:
            kw["bbox"] = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=4)

        ax.text(
            tx, ty,
            f"Average: {avg:.{nd}f}{unit}\nVariance: {var:.{vnd}f}",
            transform=ax.transAxes,
            ha=AVERAGE_TEXT_HA, va=va,
            **kw,
        )

    print(f"[average] {metric['name']}: average = {avg:.{nd}f}{unit}, "
          f"variance = {var:.{vnd}f}, n = {arr.size}")
    return avg, var


def plot_metric(metric):
    data = parse_data_file(metric["filename"], metric["name"])
    if not data:
        print(f"[skip] no {metric['name']} data in {metric['filename']}")
        return None

    plt.rcParams.update({"font.size": FONT_SIZE})

# distance range
    pitches = selected_pitches()
    wavelengths = selected_wavelengths()
    if not pitches or not wavelengths:
        print("[skip] PITCH_SELECT / WAVELENGTH_SELECT filtered out all curves")
        return None

    fig, ax = plt.subplots(figsize=(12, 8))
    all_vals = []
    all_z = []

    for pk in pitches:
        for wl in wavelengths:
            slot = data.get((pk, wl))
            if not slot or not slot["z"]:
                continue

            z_vals = np.array(slot["z"])
            vals = np.array(slot["val"])
            order = np.argsort(z_vals)
            z_vals, vals = z_vals[order], vals[order]

            keep = z_mask(z_vals, Z_RANGE)
            if not keep.any():
                continue
            z_vals, vals = z_vals[keep], vals[keep]
            all_vals.extend(vals.tolist())
            all_z.extend(z_vals.tolist())

            rgb = WAVELENGTH_RGB.get(wl, (0, 0, 0))
            color = tuple(v / 255.0 for v in rgb)   # 0-255 -> 0.0-1.0

            marker, filled = PITCH_MARKER.get(pk, ("o", True))
            markersize = MARKER_SIZE + (0.0 if filled else HOLLOW_SIZE_BONUS)

            ax.plot(
                z_vals,
                vals,
                marker=marker,
                color=color,
                markersize=markersize,
                linewidth=LINE_WIDTH,
                markerfacecolor=color if filled else HOLLOW_FACE_COLOR,
                markeredgecolor=color,
                markeredgewidth=1.0 if filled else MARKER_EDGE_WIDTH,
                label=f"{float(pk):.2f} \u03bcm - {wl} nm",
            )

    if not all_vals:
        print("[skip] no data points under current filters; check Z_RANGE / PITCH_SELECT / WAVELENGTH_SELECT")
        plt.close(fig)
        return None

    ax.set_title(metric["title"])
    ax.set_xlabel("Distance (mm)")

    if X_TICK_STEP:
        xstep = float(X_TICK_STEP)
        span = max(all_z) - min(all_z)
        n_tick = int(span / xstep) + 1
        if n_tick > X_MAX_TICKS:
            xstep *= int(np.ceil(n_tick / X_MAX_TICKS))
        xlo = np.floor(min(all_z) / xstep) * xstep
        xhi = np.ceil(max(all_z) / xstep) * xstep
        xticks = np.arange(xlo, xhi + xstep * 0.5, xstep)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:.0f}" if float(xstep).is_integer() else f"{t:g}" for t in xticks])

    apply_yaxis(ax, all_vals, metric)

# variance annotation ----
    draw_average_line(ax, all_vals, metric)

    ax.legend(loc=LEGEND_LOC, fontsize=LEGEND_FONTSIZE, ncol=LEGEND_NCOL)
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    path = None
    if SAVE_FIGS:
        base, ext = os.path.splitext(metric["out"])
        path = os.path.join(SCRIPT_DIR, f"{base}{OUT_SUFFIX}{ext}")
        fig.savefig(path, dpi=SAVE_DPI)
        print(f"[save] {path}")

    if SHOW_FIGS:
        plt.show()
    else:
        plt.close(fig)

    return path


if __name__ == "__main__":
    for metric in METRICS:
        plot_metric(metric)
