"""Train native CNH with a fixed wavelength and pixel pitch."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # anaconda MKL(libiomp5md) 与 pip 包自带 libomp 双运行时冲突，必须在 import torch/cv2/numpy/matplotlib 之前设置
import random


import cv2
import matplotlib
matplotlib.use("Agg")          # 无显示环境也要能存 png
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import io
from tqdm import trange

from config import CHECKPOINT_PATH, HERE, MODEL_PATH, training_paths
from holonet import HoloZonePlateNet, InitialDoubleUnet, FinalPhaseOnlyUnet
from loss import HologramLoss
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

torch.manual_seed(12)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(12)

# Training setup
num = 40
trainnum = 700
validnum = 100

# OpenCV channel order: B, G, R.
CHANNEL = 0
CHANNEL_TO_WAVELENGTH = {0: 473e-9, 1: 532e-9, 2: 660e-9}
wavelength = CHANNEL_TO_WAVELENGTH[CHANNEL]

pitch = 3.6e-6

n, m = 2160, 3840
pad_n = 2304              # 2160 不能被 2^8 整除，pad 到 9×256
pad_top = (pad_n - n) // 2
pad_bottom = pad_n - n - pad_top

# CNH distance grid: 180-230 mm plus the half-wavelength offset.
START_DIS = 0.18
ALPHA = 0.5
END_DIS = 0.05 / wavelength   # 跨度恰为 50 mm；官方默认 200000
NUM_SPLIT = 100
distance_start = START_DIS + ALPHA * wavelength
distance_end = distance_start + END_DIS * wavelength
distance_values = [
    distance_start + (distance_end - distance_start) * i / NUM_SPLIT
    for i in range(NUM_SPLIT + 1)
]
convert = False

# The upstream sampler excludes the final grid point; "full" includes it.
DISTANCE_INDEX_MODE = "official"
_DISTANCE_RANGE = (len(distance_values) - 1 if DISTANCE_INDEX_MODE == "official"
                   else len(distance_values))


def sample_distance_index():
    """按 DISTANCE_INDEX_MODE 采一个 distance_values 的下标。"""
    return random.randrange(_DISTANCE_RANGE)

# Loss and optimizer modes
LOSS_MODE = "aligned"        # "aligned"(主表) | "official"(复现/附录)
OPTIMIZER_MODE = "aligned"   # "aligned"(lr=1e-3) | "official"(lr=8e-5)

LR_ALIGNED = 1e-3
LR_OFFICIAL = 8e-5
lr = LR_ALIGNED if OPTIMIZER_MODE == "aligned" else LR_OFFICIAL

# 波带片归一化：官方用 min-max
PLATE_NORM = "minmax"

# Dataset setup
TRAIN_INDEX_BASE = 100
VALID_INDEX_BASE = 801
trainpath, validpath = training_paths()


def _image_path(directory, index):
    return os.path.join(directory, f"{index:04d}.png")


# Check the endpoints of each split before training.
_missing = []
for _base, _count, _dir, _split in (
    (TRAIN_INDEX_BASE, trainnum, trainpath, "train"),
    (VALID_INDEX_BASE, validnum, validpath, "valid"),
):
    if not _dir:
        _missing.append(f"{_split}: 目录不存在")
        continue
    for _idx in (_base, _base + _count - 1):
        if not os.path.exists(_image_path(_dir, _idx)):
            _missing.append(f"{_split}: 缺 {_image_path(_dir, _idx)}")
if _missing:
    raise FileNotFoundError(
        "数据集索引与 trainnum/validnum 对不上（4 位零填充命名法，即 0100.png / 0801.png）：\n  "
        + "\n  ".join(_missing)
        + f"\n  训练集目录：{trainpath}\n  验证集目录：{validpath}"
        + "\nSet CNH_DATA_ROOT or CNH_TRAIN_DIR / CNH_VALID_DIR."
    )

print("=" * 62)
print("数据集")
print(f"  train（{trainnum}）: {trainpath}")
print(f"  valid（{validnum}）: {validpath}")
print("=" * 62)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Network assembly
net = HoloZonePlateNet(
    wavelength=wavelength,               # 单条件：λ 固化在实例上（官方原样）
    feature_size=pitch,
    initial_phase=InitialDoubleUnet(6, 16),
    final_phase_only=FinalPhaseOnlyUnet(8, 32, num_in=2),
    distace_box=[distance_values[0]],    # 官方原拼写 distace_box；逐样本改写
    target_shape=[1, 1, pad_n, m],
).to(device)

bn_compensated = setup_checkpoint_bn_compensation(net)

total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
n_init = sum(p.numel() for p in net.initial_phase.parameters())
n_final = sum(p.numel() for p in net.final_phase_only.parameters())
print("=" * 62)
print("CNH v3 (官方 Augmented HoloNet, 两网络) —— 论文采用的 G")
print(f"  总可训练参数量            : {total_params:,}")
print(f"  InitialDoubleUnet(6, 16)  : {n_init:,}  (官方 calc_param.py 口径)")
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
    print("!! 【警告】逐块梯度检查点【未生效】 → 4K 训练几乎必然 OOM！")
    print(f"   当前 UNET_FORWARD={UNET_FORWARD!r}, UNET_BACKEND={UNET_BACKEND}, "
          f"USE_CHECKPOINTING={USE_CHECKPOINTING}")
    print("   生效条件：UNET_FORWARD='checkpointed' 且 UNET_BACKEND='official' "
          "且 USE_CHECKPOINTING=True")
else:
    print(f"  ✓ 逐块梯度检查点已生效（CHECKPOINT_DEPTHS={CHECKPOINT_DEPTHS}），"
          f"BatchNorm 已补偿 {bn_compensated} 个")

if CHECKPOINT_DEPTHS == "shallow":
    print("  !! CHECKPOINT_DEPTHS='shallow' 实测【更费显存】（+20%），不会解决 OOM。")
if PROP_BACKEND == "official":
    print("!! PROP_BACKEND='official'：这套配置用于【复现官方数字】，")
    print("   其 PSNR 与 v11/LPLN/CCNN 主表不是同一把尺子，不可并列。")
print("=" * 62)

# Condition injection
def apply_condition(network, z_value, wavelength, pitch_value):
    """把"当前这一个条件"写进实例上固化的属性，然后 forward 用 ikk=0 索引。

    官方把 λ / pitch / distance_box 固化在实例上，是为了一次训练只覆盖
    "一个波长 + 一个 pitch + 一组距离桶"。本版就是单条件：λ / pitch 已在
    构造时固化，这里只逐样本改写 distance_box（保留官方写法的调用形式）。
    """
    network.wavelength = wavelength
    network.feature_size = [pitch_value, pitch_value]
    network.distance_box = [z_value]
    network.linear_conv = True


# Loss and optimizer
reconstruct_loss = HologramLoss(LOSS_MODE).to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=lr)

# Training outputs and resume state
checkpoint_enabled = True
resume_from_checkpoint = False
checkpoint_dir = CHECKPOINT_PATH.parent
resume_checkpoint_path = CHECKPOINT_PATH
final_model_path = MODEL_PATH
loss_mat_path = HERE / "loss_curves" / "loss_cnh.mat"
loss_curve_path = HERE / "loss_curves" / "loss_cnh.png"

start_epoch = 0
loss_list, valid_loss_list = [], []

if checkpoint_enabled:
    os.makedirs(checkpoint_dir, exist_ok=True)
final_model_path.parent.mkdir(parents=True, exist_ok=True)
loss_mat_path.parent.mkdir(parents=True, exist_ok=True)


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
    """重画 loss 曲线 png（本工程对比实验的统一画法）。

    与本工程其它对比脚本一致：figsize=(8,5)、linewidth=1.8、
    网格虚线 alpha=0.4、dpi=200、图例 Train Loss / Validation Loss。
    **每轮覆盖写一次**（不是只在训练结束写），这样中途崩掉仍有可用曲线。
    """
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
           title="CNH v3 (official Augmented HoloNet, upstream-style singlecond) Loss Curve")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(loss_curve_path, dpi=200)
    plt.close(fig)


def load_resume_state():
    """① final_model_path 优先；② checkpoints/.../latest.pth 兜底。"""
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
        print(f"[resume] 已从 {final_model_path} 加载权重，起始 epoch {loaded_start_epoch}")
        return loaded_loss_list, loaded_valid_loss_list, loaded_start_epoch

    if os.path.exists(resume_checkpoint_path):
        checkpoint = torch.load(resume_checkpoint_path, map_location=device, weights_only=False)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        loaded_loss_list = checkpoint.get("loss_list", loss_list)
        loaded_valid_loss_list = checkpoint.get("valid_loss_list", valid_loss_list)
        loaded_start_epoch = int(checkpoint.get("epoch", -1)) + 1
        print(f"[resume] 已从 {resume_checkpoint_path} 加载完整断点，起始 epoch {loaded_start_epoch}")
        return loaded_loss_list, loaded_valid_loss_list, loaded_start_epoch

    print(f"[resume] 未找到可加载的权重（{final_model_path} 与 {resume_checkpoint_path} "
          f"都不存在），从头训练")
    return loss_list, valid_loss_list, start_epoch


if resume_from_checkpoint:
    loss_list, valid_loss_list, start_epoch = load_resume_state()
    save_loss_curve()          # 续训时先把已有曲线重画一次
    if start_epoch >= num:
        print(f"[resume] 起始 epoch {start_epoch} 已 >= num({num})，本次不会再有训练步")


# Image preprocessing
def loadimage(path, image_index, channel=2, flip=0, m=3840, n=2160, convert=False):
    """DIV2K loader，与官方 tools.loadimage 逐行一致（命名法改为 4 位零填充）。"""
    b = "\\" + f"{image_index:04d}"
    imgpath = path + b + '.png'
    img = cv2.imread(imgpath)
    if img is None:
        raise FileNotFoundError(
            f"cv2.imread 读不到：{imgpath}\n"
            f"  目录存在？ {os.path.isdir(path)}\n"
            f"  （官方命名法 4 位零填充版，即 0100.png / 0801.png；"
            f"路径是否含中文/空格、盘符是否可用也一并确认一下）"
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
    channel = CHANNEL                     # 单条件：通道由 CHANNEL 常量决定（0/1/2 = B/G/R）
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
    """[原版写法] 条件写进实例属性 → forward(target, trush, ikk, preHb)，ikk 恒为 0。"""
    apply_condition(network, z_value, wavelength, pitch_value)
    return network(input_amp, plate, 0, None)


for epoch in trange(start_epoch, num):
    net.train()
    train_loss_sum = 0.0

    for i in range(trainnum):
        optimizer.zero_grad()
        z_current = distance_values[sample_distance_index()]
        target_amp, input_amp, plate = sample_input(
            trainpath, TRAIN_INDEX_BASE + i, wavelength, z_current, pitch, np.random.randint(0, 100)
        )
        holo_phase_pad = forward_holo(net, input_amp, plate, z_current, wavelength, pitch)
        holo_phase = holo_phase_pad[:, :, pad_top:pad_n - pad_bottom, :]
        loss, _ = reconstruct_loss(holo_phase, target_amp, wavelength, z_current, pitch)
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
            z_valid = distance_values[sample_distance_index()]
            target_amp, input_amp, plate = sample_input(
                validpath, 801 + i, wavelength, z_valid, pitch, np.random.randint(0, 100)
            )
            holo_phase_pad = forward_holo(net, input_amp, plate, z_valid, wavelength, pitch)
            holo_phase = holo_phase_pad[:, :, pad_top:pad_n - pad_bottom, :]
            # Keep the reconstructed amplitude for the preview.
            loss, recon_amp_valid = reconstruct_loss(
                holo_phase, target_amp, wavelength, z_valid, pitch)
            valid_loss_sum += loss.item()

    valid_loss = valid_loss_sum / validnum
    valid_loss_list.append(valid_loss)
    print(f"Epoch {epoch + 1}/{num} - Valid Loss: {valid_loss:.6f}")

    if epoch % 10 == 0:
        preview_dir = os.path.join(HERE, "pic", "preview")
        os.makedirs(preview_dir, exist_ok=True)
        phase_norm = ((holo_phase.squeeze() + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
        cv2.imwrite(os.path.join(preview_dir, f"phase_cnh_{epoch}.png"),
                    np.uint8(phase_norm.cpu().numpy() * 255))
        cv2.imwrite(os.path.join(preview_dir, f"zoneplate_cnh_{epoch}.png"),
                    np.uint8(plate.squeeze().cpu().numpy() * 255))
        # 重建图：取最后一个验证样本的重建振幅，按强度归一化后存成 png
        recon_valid = recon_amp_valid.squeeze().cpu().numpy()
        recon_valid = recon_valid * recon_valid
        recon_valid = recon_valid / max(float(recon_valid.max()), 1.0e-12)
        cv2.imwrite(os.path.join(preview_dir, f"recon_cnh_{epoch}.png"),
                    np.uint8(np.clip(recon_valid, 0.0, 1.0) * 255))

    io.savemat(loss_mat_path, {
        "avgloss": np.array(loss_list),
        "validloss": np.array(valid_loss_list),
    })
    save_loss_curve()          # 每轮都重画，中途崩掉也有曲线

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
print(f"最终权重已写入 {final_model_path}")
save_loss_curve()
print(f"损失记录已写入 {loss_mat_path}")
print(f"损失曲线已写入 {loss_curve_path}")
