import os
import random

import cv2
import numpy as np
import torch
from scipy import io
from tqdm import trange

import model as model
import tools
from loss import HologramLoss
from training_plots import save_loss_curve


# fixed random seeds
torch.cuda.manual_seed(12)
torch.manual_seed(12)
torch.cuda.manual_seed_all(12)

num = 40  # epochs
trainnum = 700
train_start_index = 100
validnum = 100
pitch_values = [3.6e-6, 3.74e-6]
wavelength_values = [473e-9, 532e-9, 660e-9]
wavelength_to_channel = {473: 0, 532: 1, 660: 2}
n = 2160
m = 3840
z0 = 180e-3
interval = 1e-3
distance_values = [value * 1e-3 for value in range(180, 231)]
convert = False

loss_list = []
valid_loss_list = []

lr = 0.001


# extra scales: 4 -> 1/4, 2 -> 1/2; () disables them

# analytic only, no trainable parameters
EXTRA_SCALES = (4, 2)

net = model.MainNet(
    in_channels=1,
    pitch=pitch_values[0],
    extra_scales=EXTRA_SCALES,
).cuda()

# parameter count
total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f"==========================================")
print(f"Cascaded CNH Net trainable parameters: {total_params:,}")
print(f"Multi-scale propagation: {EXTRA_SCALES} (new trainable parameters: 0)")
print(f"==========================================")

criterion = HologramLoss().cuda()
optimizer = torch.optim.Adam(net.parameters(), lr=lr)

checkpoint_enabled = True
resume_from_checkpoint = False
checkpoint_dir = r"./checkpoints/antennanet"
resume_checkpoint_path = os.path.join(checkpoint_dir, "latest.pth")
final_model_path = r"./model_pth_saved/p_antennanet.pth"
loss_mat_path = "avglos.mat"
start_epoch = 0

trainpath = r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_train_HR\d1"
validpath = r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_valid_HR\d2"

if checkpoint_enabled:
    os.makedirs(checkpoint_dir, exist_ok=True)


def _to_float_list(value):
    values = np.asarray(value).squeeze()
    if values.ndim == 0:
        return [float(values)]
    return values.astype(float).tolist()


def load_loss_history():
    if not os.path.exists(loss_mat_path):
        return loss_list, valid_loss_list

    history = io.loadmat(loss_mat_path)
    loaded_loss_list = _to_float_list(history.get("avgloss", loss_list))
    loaded_valid_loss_list = _to_float_list(
        history.get("validloss", valid_loss_list)
    )
    return loaded_loss_list, loaded_valid_loss_list


def load_resume_state():
    if os.path.exists(final_model_path):
        final_state = torch.load(final_model_path)
        if isinstance(final_state, dict) and "model_state_dict" in final_state:
            net.load_state_dict(final_state["model_state_dict"])
            if "optimizer_state_dict" in final_state:
                optimizer.load_state_dict(final_state["optimizer_state_dict"])
            loaded_loss_list = final_state.get("loss_list", loss_list)
            loaded_valid_loss_list = final_state.get(
                "valid_loss_list",
                valid_loss_list,
            )
            loaded_start_epoch = int(final_state.get("epoch", -1)) + 1
        else:
            net.load_state_dict(final_state)
            loaded_loss_list, loaded_valid_loss_list = load_loss_history()
            loaded_start_epoch = min(
                len(loaded_loss_list),
                len(loaded_valid_loss_list),
            )
        print(
            f"Resumed model weights from final pth {final_model_path} "
            f"at epoch {loaded_start_epoch}"
        )
        return loaded_loss_list, loaded_valid_loss_list, loaded_start_epoch

    if os.path.exists(resume_checkpoint_path):
        checkpoint = torch.load(resume_checkpoint_path)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        loaded_loss_list = checkpoint.get("loss_list", loss_list)
        loaded_valid_loss_list = checkpoint.get(
            "valid_loss_list",
            valid_loss_list,
        )
        loaded_start_epoch = int(checkpoint.get("epoch", -1)) + 1
        print(
            f"Resumed from {resume_checkpoint_path} "
            f"at epoch {loaded_start_epoch}"
        )
        return loaded_loss_list, loaded_valid_loss_list, loaded_start_epoch

    return loss_list, valid_loss_list, start_epoch


if resume_from_checkpoint:
    loss_list, valid_loss_list, start_epoch = load_resume_state()


for epoch in trange(start_epoch, num):
    train_loss_sum = 0.0
    valid_loss_sum = 0.0

    epoch_conditions = [
        (wavelength, pitch_value)
        for wavelength in wavelength_values
        for pitch_value in pitch_values
    ]
    epoch_conditions *= trainnum // len(epoch_conditions)
    epoch_conditions += epoch_conditions[: trainnum % len(epoch_conditions)]
    random.shuffle(epoch_conditions)

    for i in range(trainnum):
        optimizer.zero_grad()

        wavelength, pitch_value = epoch_conditions[i]
        channel = wavelength_to_channel[int(round(wavelength * 1e9))]
        z_current = random.choice(distance_values)

        # training subset 0100-0799 (700 images)
        image_index = train_start_index + i
        flip = np.random.randint(0, 100)

        target_amp = tools.loadimage(
            path=trainpath,
            image_index=image_index,
            channel=channel,
            flip=flip,
            m=m,
            n=n,
            convert=convert,
        )
        input_complex = torch.complex(
            target_amp,
            torch.zeros_like(target_amp),
        )

        holo_phase = net(input_complex, wavelength, z_current, pitch=pitch_value)
        loss, _ = criterion(
            holo_phase,
            target_amp,
            wavelength,
            z_current,
            pitch_value,
        )

        train_loss_sum += loss.item()
        loss.backward()
        optimizer.step()

    print(
        f"Epoch {epoch + 1}/{num} - "
        f"Train Loss: {train_loss_sum / trainnum:.6f}"
    )
    loss_list.append(train_loss_sum / trainnum)

    with torch.no_grad():
        for i in range(validnum):
            wavelength = random.choice(wavelength_values)
            pitch_value = random.choice(pitch_values)
            channel = wavelength_to_channel[int(round(wavelength * 1e9))]
            z_valid = random.choice(distance_values)
            image_index = 801 + i
            flip = np.random.randint(0, 100)

            target_amp = tools.loadimage(
                path=validpath,
                image_index=image_index,
                channel=channel,
                flip=flip,
                m=m,
                n=n,
                convert=convert,
            )
            input_complex = torch.complex(
                target_amp,
                torch.zeros_like(target_amp),
            )
            holo_phase = net(input_complex, wavelength, z_valid, pitch=pitch_value)
            valid_loss, _ = criterion(
                holo_phase,
                target_amp,
                wavelength,
                z_valid,
                pitch_value,
            )
            valid_loss_sum += valid_loss.item()

            if epoch % 10 == 0 and i == 38:
                phase_img = torch.squeeze(holo_phase)
                phase_norm = (
                    (phase_img + torch.pi) % (2.0 * torch.pi)
                ) / (2.0 * torch.pi)
                cv2.imwrite(
                    f"h\\phase_{epoch}.png",
                    np.uint8(phase_norm.cpu().numpy() * 255),
                )

    avg_valid_loss = valid_loss_sum / validnum
    print(
        f"Epoch {epoch + 1}/{num} - "
        f"Valid Loss: {avg_valid_loss:.6f}"
    )
    valid_loss_list.append(avg_valid_loss)

    save_loss_curve("antennanet", loss_list, valid_loss_list)
    io.savemat(
        loss_mat_path,
        {
            "avgloss": np.array(loss_list),
            "validloss": np.array(valid_loss_list),
        },
    )

    if checkpoint_enabled:
        checkpoint_state = {
            "epoch": epoch,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss_list": loss_list,
            "valid_loss_list": valid_loss_list,
        }
        torch.save(checkpoint_state, resume_checkpoint_path)


torch.save(net.state_dict(), final_model_path)
