
import os
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import io
from tqdm import trange

from holonet import HoloZonePlateNet, InitialDoubleUnet, FinalPhaseOnlyUnet
from loss import build_loss, HologramLoss
from utils.pytorch_prototyping.pytorch_prototyping import (
    CHECKPOINT_DEPTHS,
    UNET_BACKEND,
    UNET_FORWARD,
    USE_CHECKPOINTING,
    _checkpoint_active,
    setup_checkpoint_bn_compensation,
)
from propagation_ASM import (
    PROP_BACKEND,
    SIGN_CONVENTION,
    describe_propagation,
    make_zone_plate,
)

HERE = os.path.dirname(os.path.abspath(__file__))

torch.manual_seed(12)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(12)

# setup
num = 40           # epoch
trainnum = 700
validnum = 100
pitch_values = [3.6e-6, 3.74e-6]
wavelength_values = [473e-9, 532e-9, 660e-9]
wavelength_to_channel = {473: 0, 532: 1, 660: 2}
n, m = 2160, 3840
pad_n = 2304
pad_top = (pad_n - n) // 2
pad_bottom = pad_n - n - pad_top
distance_values = [value * 1e-3 for value in range(180, 231)]
convert = False



# loss choice: aligned = same as ours; official = original MS-SSIM + MSE
LOSS_MODE = "aligned"
OPTIMIZER_MODE = "aligned"   # "aligned"(lr=1e-3) | "official"(lr=8e-5)

LR_ALIGNED = 1e-3
LR_OFFICIAL = 8e-5
lr = LR_ALIGNED if OPTIMIZER_MODE == "aligned" else LR_OFFICIAL

# plate normalization
PLATE_NORM = "minmax"

    # auto-search the DIV2K root; list attempted paths on failure
TRAIN_INDEX_BASE = 100  # training indices start at 0100
VALID_INDEX_BASE = 801

def _div2k_ancestor_roots(max_levels=4):
    out = []
    cur = HERE
    for _ in range(max_levels):
        parent = os.path.dirname(cur)
        if not parent or parent == cur:
            break
        out += [
            os.path.join(parent, "DIV2K"),
            os.path.join(parent, "datasets"),
            parent,
        ]
        cur = parent
    return out


def div2k_candidate_roots():

    return (
# env var
        [os.environ.get("CNH_DATA_ROOT")]
# walk up from the script dir
        + _div2k_ancestor_roots()
# known absolute paths
        + [
            r"D:\XXX\py\DIV2K",
            r"D:\XXX\pycharm\DIV2K",
        ]
    )


def _div2k_split_dir(root, hr_name, sub_name):
    cands = []
    if os.path.basename(os.path.normpath(root)).lower() == hr_name.lower():
        cands.append(root)
    cands += [os.path.join(root, hr_name, sub_name), os.path.join(root, hr_name)]
    for cand in cands:
        if os.path.isdir(cand):
            return cand
    return None


def _list_pngs(directory):
    if not directory or not os.path.isdir(directory):
        return []
    return [f for f in os.listdir(directory) if f.lower().endswith(".png")]


def _index_to_name(index):
    return "\\" + f"{index:04d}" + ".png"


def _image_path(directory, index):
    return directory + _index_to_name(index)


def resolve_div2k_root():
    tried = []
    for raw in div2k_candidate_roots():
        if not raw:
            continue
        root = os.path.abspath(raw)
        train_dir = _div2k_split_dir(root, "DIV2K_train_HR", "d1")
        valid_dir = _div2k_split_dir(root, "DIV2K_valid_HR", "d2")
        n_train = len(_list_pngs(train_dir))
        n_valid = len(_list_pngs(valid_dir))
        tried.append((root, train_dir, n_train, valid_dir, n_valid))
        if n_train and n_valid:
            return root, train_dir, valid_dir, tried

    lines = ["Cannot find a DIV2K root containing both DIV2K_train_HR and DIV2K_valid_HR."
             "Tried roots and results:"]
    for root, train_dir, n_train, valid_dir, n_valid in tried:
        lines.append(f"  - {root}")
        lines.append(f"        DIV2K_train_HR -> {train_dir or 'missing'}"
                     f"{f' ({n_train} png)' if train_dir else ''}")
        lines.append(f"        DIV2K_valid_HR -> {valid_dir or 'missing'}"
                     f"{f' ({n_valid} png)' if valid_dir else ''}")
    lines += [
        "",
        "Set CNH_DATA_ROOT to a folder containing DIV2K_train_HR / DIV2K_valid_HR, e.g.:",
        r'    PowerShell:  $env:CNH_DATA_ROOT = "D:\EXPERIMENTS\Li-XZ\DIV2K"',
        r"    or edit the third absolute-path group in div2k_candidate_roots().",
        "",
        f"train indices {TRAIN_INDEX_BASE} .. {TRAIN_INDEX_BASE + trainnum - 1}"
        f" (files {TRAIN_INDEX_BASE:04d}.png .. "
        f"{TRAIN_INDEX_BASE + trainnum - 1:04d}.png under DIV2K_train_HR),",
        f"valid indices {VALID_INDEX_BASE} .. {VALID_INDEX_BASE + validnum - 1}"
        f" (files {VALID_INDEX_BASE:04d}.png .. "
        f"{VALID_INDEX_BASE + validnum - 1:04d}.png under DIV2K_valid_HR).",
    ]
    raise FileNotFoundError("\n".join(lines))


data_root, trainpath, validpath, _candidates_tried = resolve_div2k_root()

# check every needed image exists
_missing = []
for _base, _count, _dir, _split in (
    (TRAIN_INDEX_BASE, trainnum, trainpath, "train"),
    (VALID_INDEX_BASE, validnum, validpath, "valid"),
):
    if not _dir:
        _missing.append(f"{_split}: dir missing")
        continue
    for _idx in (_base, _base + _count - 1):
        if not os.path.exists(_image_path(_dir, _idx)):
            _missing.append(f"{_split}: missing {_image_path(_dir, _idx)}")
if _missing:
    raise FileNotFoundError(
        "Dataset indices do not match trainnum/validnum (4-digit names, e.g. 0001.png / 0801.png):\n  "
        + "\n  ".join(_missing)
        + f"\n  train dir: {trainpath}\n  valid dir: {validpath}"
    )

print("=" * 62)
print("dataset")
print(f"  root        : {data_root}")
print(f"  train（{trainnum}）: {trainpath}")
print(f"  valid（{validnum}）: {validpath}")
print("=" * 62)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = HoloZonePlateNet(
    wavelength=wavelength_values[0],
    feature_size=pitch_values[0],
    initial_phase=InitialDoubleUnet(6, 16),
    final_phase_only=FinalPhaseOnlyUnet(8, 32, num_in=2),
    distace_box=[distance_values[0]],
    target_shape=[1, 1, pad_n, m],
).to(device)

bn_compensated = setup_checkpoint_bn_compensation(net)

total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
n_init = sum(p.numel() for p in net.initial_phase.parameters())
n_final = sum(p.numel() for p in net.final_phase_only.parameters())
print("=" * 62)
print("CNH - paper setting")
print(f"  trainable params          : {total_params:,}")
print(f"  InitialDoubleUnet(6, 16)  : {n_init:,}  (official calc_param.py)")
print(f"  FinalPhaseOnlyUnet(8,32,2): {n_final:,}")
print(f"  UNET_BACKEND              : {UNET_BACKEND}")
print(f"  UNET_FORWARD              : {UNET_FORWARD}")
print(f"  CHECKPOINT_DEPTHS         : {CHECKPOINT_DEPTHS}")
print(f"  SIGN_CONVENTION           : {SIGN_CONVENTION}")
print(f"  PROP_BACKEND              : {PROP_BACKEND}")
print(f"  LOSS_MODE                 : {LOSS_MODE}")
print(f"  OPTIMIZER_MODE            : {OPTIMIZER_MODE} (lr={lr})")
print("=" * 62)
describe_propagation()

if not _checkpoint_active():
    print("!! WARNING: block checkpointing NOT active -> 4K training will likely OOM!")
    print(f"   current UNET_FORWARD={UNET_FORWARD!r}, UNET_BACKEND={UNET_BACKEND}, "
          f"USE_CHECKPOINTING={USE_CHECKPOINTING}")
    print("   requires UNET_FORWARD='checkpointed', UNET_BACKEND='official', "
          "USE_CHECKPOINTING=True")
else:
    print(f"  checkpointing active (CHECKPOINT_DEPTHS={CHECKPOINT_DEPTHS}), "
          f"BatchNorm compensated {bn_compensated}")

if CHECKPOINT_DEPTHS == "shallow":
    print("  !! CHECKPOINT_DEPTHS='shallow' uses more memory (+20%), not a fix for OOM.")

print("=" * 62)

# condition injection
def apply_condition(network, z_value, wavelength, pitch_value):
    network.wavelength = wavelength
    network.feature_size = [pitch_value, pitch_value]
    network.distance_box = [z_value]
    network.linear_conv = True


# loss and optimizer
criterion = HologramLoss(
    build_loss(LOSS_MODE),
    official=(LOSS_MODE == "official"),
).to(device)

optimizer = torch.optim.Adam(net.parameters(), lr=lr)

# resume
checkpoint_enabled = True
resume_from_checkpoint = False
checkpoint_dir = os.path.join(HERE, "checkpoints", "cnh_based")
resume_checkpoint_path = os.path.join(checkpoint_dir, "latest.pth")
    # outputs use the _upstream_style suffix; keep p_cnh_v3_official.pth
final_model_path = os.path.join(
    HERE, "model_pth_saved", "p_cnh_based.pth")
loss_mat_path = os.path.join(HERE, "avglos_cnh_based.mat")
loss_curve_path = os.path.join(
    HERE, "loss_curve_cnh_based.png")

start_epoch = 0
loss_list, valid_loss_list = [], []

if checkpoint_enabled:
    os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(os.path.join(HERE, "model_pth_saved"), exist_ok=True)


def _to_float_list(value):
    values = np.asarray(value).squeeze()
    if values.ndim == 0:
        return [float(values)]
    return values.astype(float).tolist()


def load_loss_history():
    if not os.path.exists(loss_mat_path):
        return loss_list, valid_loss_list
    history = io.loadmat(loss_mat_path)
    return (
        _to_float_list(history.get("avgloss", loss_list)),
        _to_float_list(history.get("validloss", valid_loss_list)),
    )


def save_loss_curve():
    if not loss_list and not valid_loss_list:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    if loss_list:
        ax.plot(range(1, len(loss_list) + 1), loss_list,
                label="Train Loss", linewidth=1.8)
    if valid_loss_list:
        ax.plot(range(1, len(valid_loss_list) + 1), valid_loss_list,
                label="Validation Loss", linewidth=1.8)
    ax.set(xlabel="Epoch", ylabel="Loss",
           title="CNH v3 (official Augmented HoloNet, upstream-style) Loss Curve")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(loss_curve_path, dpi=200)
    plt.close(fig)


def load_resume_state():
    if os.path.exists(final_model_path):
        final_state = torch.load(final_model_path, map_location=device, weights_only=False)
        if isinstance(final_state, dict) and "model_state_dict" in final_state:
            net.load_state_dict(final_state["model_state_dict"])
            if "optimizer_state_dict" in final_state:
                optimizer.load_state_dict(final_state["optimizer_state_dict"])
            loaded_loss_list = final_state.get("loss_list", loss_list)
            loaded_valid_loss_list = final_state.get("valid_loss_list", valid_loss_list)
            loaded_start_epoch = int(final_state.get("epoch", -1)) + 1
        else:
            net.load_state_dict(final_state)
            loaded_loss_list, loaded_valid_loss_list = load_loss_history()
            loaded_start_epoch = min(len(loaded_loss_list), len(loaded_valid_loss_list))
        print(f"[resume] loaded weights from {final_model_path}, start epoch {loaded_start_epoch}")
        return loaded_loss_list, loaded_valid_loss_list, loaded_start_epoch

    if os.path.exists(resume_checkpoint_path):
        checkpoint = torch.load(resume_checkpoint_path, map_location=device, weights_only=False)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        loaded_loss_list = checkpoint.get("loss_list", loss_list)
        loaded_valid_loss_list = checkpoint.get("valid_loss_list", valid_loss_list)
        loaded_start_epoch = int(checkpoint.get("epoch", -1)) + 1
        print(f"[resume] loaded checkpoint from {resume_checkpoint_path}, start epoch {loaded_start_epoch}")
        return loaded_loss_list, loaded_valid_loss_list, loaded_start_epoch

    print(f"[resume] no loadable weights ({final_model_path} and {resume_checkpoint_path} "
          f"missing); training from scratch")
    return loss_list, valid_loss_list, start_epoch


if resume_from_checkpoint:
    loss_list, valid_loss_list, start_epoch = load_resume_state()
    save_loss_curve()
    if start_epoch >= num:
        print(f"[resume] start epoch {start_epoch} >= num({num}); no steps left")


def loadimage(path, image_index, channel=2, flip=0, m=3840, n=2160, convert=False):
    b = "\\" + f"{image_index:04d}"
    imgpath = path + b + '.png'
    img = cv2.imread(imgpath)
    if img is None:
# clear error on read failure
        raise FileNotFoundError(
            f"cv2.imread failed: {imgpath}\n"
            f"  dir exists? {os.path.isdir(path)}\n"
            f"  (4-digit names, e.g. 0001.png / 0801.png; "
            f"also check non-ASCII/spaces in the path and the drive)"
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
    gray = torch.from_numpy(gray)
    gray = gray.to(device)

    if convert is True:
        gray = srgb_to_lin(gray)

    gray = torch.sqrt(gray)
    gray = gray.view(1, 1, n, m)
    gray = gray.float()
    return gray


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
        im_out = np.where(image <= thresh, image / 12.92, ((image + 0.055) / 1.055) ** (12 / 5))
    return im_out


def sample_input(path, image_index, wavelength, z_value, pitch_value, flip):
    channel = wavelength_to_channel[int(round(wavelength * 1e9))]
    target_amp = loadimage(
        path=path, image_index=image_index, channel=channel,
        flip=flip, m=m, n=n, convert=convert,
    )
    input_amp = F.pad(target_amp, (0, 0, pad_top, pad_bottom), mode="constant", value=0)
    plate = make_zone_plate(z_value, wavelength, pitch_value, pad_n, m)
    if PLATE_NORM == "minmax":
        plate = (plate - plate.min()) / (plate.max() - plate.min() + 1e-8)
    else:
        plate = ((plate + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
    return target_amp, input_amp, plate


def forward_holo(network, input_amp, plate, z_value, wavelength, pitch_value):
    apply_condition(network, z_value, wavelength, pitch_value)
    return network(input_amp, plate, 0, None)


for epoch in trange(start_epoch, num):
    net.train()
    train_loss_sum = 0.0
    epoch_conditions = [
        (wavelength, pitch_value)
        for wavelength in wavelength_values
        for pitch_value in pitch_values
    ]
    epoch_conditions *= trainnum // len(epoch_conditions)
    epoch_conditions += epoch_conditions[: trainnum % len(epoch_conditions)]
    random.shuffle(epoch_conditions)

    for i, (wavelength, pitch_value) in enumerate(epoch_conditions):
        optimizer.zero_grad()
        z_current = random.choice(distance_values)
        target_amp, input_amp, plate = sample_input(
            trainpath, TRAIN_INDEX_BASE + i, wavelength, z_current, pitch_value, np.random.randint(0, 100)
        )
        holo_phase_pad = forward_holo(net, input_amp, plate, z_current, wavelength, pitch_value)
        holo_phase = holo_phase_pad[:, :, pad_top:pad_n - pad_bottom, :]
        loss, _ = criterion(holo_phase, target_amp, wavelength, z_current, pitch_value)
        loss.backward()
        optimizer.step()
        train_loss_sum += loss.item()

    train_loss = train_loss_sum / trainnum
    loss_list.append(train_loss)
    print(f"Epoch {epoch + 1}/{num} - Train Loss: {train_loss:.6f}")

    net.eval()
    valid_loss_sum = 0.0
    with torch.no_grad():
        for i in range(validnum):
            wavelength = random.choice(wavelength_values)
            pitch_value = random.choice(pitch_values)
            z_valid = random.choice(distance_values)
            target_amp, input_amp, plate = sample_input(
                validpath, 801 + i, wavelength, z_valid, pitch_value, np.random.randint(0, 100)
            )
            holo_phase_pad = forward_holo(net, input_amp, plate, z_valid, wavelength, pitch_value)
            holo_phase = holo_phase_pad[:, :, pad_top:pad_n - pad_bottom, :]
# keep reconstruction for preview
            loss, recon_amp_valid = criterion(
                holo_phase, target_amp, wavelength, z_valid, pitch_value)
            valid_loss_sum += loss.item()

    valid_loss = valid_loss_sum / validnum
    valid_loss_list.append(valid_loss)
    print(f"Epoch {epoch + 1}/{num} - Valid Loss: {valid_loss:.6f}")

    if epoch % 10 == 0:
        preview_dir = os.path.join(HERE, "h")
        os.makedirs(preview_dir, exist_ok=True)
        phase_norm = ((holo_phase.squeeze() + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
        cv2.imwrite(os.path.join(preview_dir, f"phase_cnh_v3_{epoch}.png"),
                    np.uint8(phase_norm.cpu().numpy() * 255))
        cv2.imwrite(os.path.join(preview_dir, f"zoneplate_cnh_v3_{epoch}.png"),
                    np.uint8(plate.squeeze().cpu().numpy() * 255))
# preview reconstruction
        recon_valid = recon_amp_valid.squeeze().cpu().numpy()
        recon_valid = recon_valid * recon_valid
        recon_valid = recon_valid / max(float(recon_valid.max()), 1.0e-12)
        cv2.imwrite(os.path.join(preview_dir, f"recon_cnh_v3_{epoch}.png"),
                    np.uint8(np.clip(recon_valid, 0.0, 1.0) * 255))

    io.savemat(loss_mat_path, {
        "avgloss": np.array(loss_list),
        "validloss": np.array(valid_loss_list),
    })
    save_loss_curve()

    if checkpoint_enabled:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss_list": loss_list,
                "valid_loss_list": valid_loss_list,
                "sign_convention": SIGN_CONVENTION,
                "loss_mode": LOSS_MODE,
                "plate_norm": PLATE_NORM,
                "unet_forward": UNET_FORWARD,
            },
            resume_checkpoint_path,
        )

torch.save(net.state_dict(), final_model_path)
print(f"final weights saved to {final_model_path}")
save_loss_curve()
print(f"loss history saved to {loss_mat_path}")
print(f"loss curve saved to {loss_curve_path}")
