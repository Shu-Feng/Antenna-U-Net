"""Train the native depth-only Ryu NetB cascade on DIV2K."""

import argparse
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import savemat
import torch
from tqdm import trange

from config import (CHECKPOINT_PATH, DEFAULT_LOSS, DEFAULT_PROPAGATION, DEPTHS_MM,
                    GRID, LOSS_DIR, MODEL_PATH, PITCH, PREVIEW_DIR, TRAIN_INDICES,
                    VALID_INDICES, WAVELENGTH, training_paths)
from loss import HologramLoss, build_loss, loss_description
from model import RyuNetB
from tools import load_amplitude, resolve_device, save_phase


def run_split(net, objective, directory, indices, device, rng, optimizer=None, preview=None):
    training = optimizer is not None
    net.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for index in indices:
            depth = rng.choice(DEPTHS_MM) / 1000
            amplitude = load_amplitude(directory / f"{index:04d}.png", GRID, device,
                                       flip=rng.randrange(4))
            if training:
                optimizer.zero_grad(set_to_none=True)
            phase = net(amplitude, z=depth)
            loss, _ = objective(phase, amplitude, WAVELENGTH, depth, PITCH)
            if training:
                loss.backward()
                optimizer.step()
            if preview is not None and index == indices[0]:
                save_phase(preview, phase)
            total += loss.item()
    return total / len(indices)


def save_history(train_losses, valid_losses):
    path = LOSS_DIR / "loss_ryu_netb"
    savemat(path.with_suffix(".mat"), {"avgloss": train_losses, "validloss": valid_losses})
    with path.with_suffix(".txt").open("w", encoding="utf-8") as file:
        file.write("epoch\ttrain_loss\tvalidation_loss\n")
        for epoch, (train_value, valid_value) in enumerate(zip(train_losses, valid_losses), 1):
            file.write(f"{epoch}\t{train_value:.8f}\t{valid_value:.8f}\n")

    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train")
    ax.plot(epochs, valid_losses, label="Validation")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Native Ryu NetB")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40, help="Total epochs, including resumed epochs.")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/latest.pth.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--loss", choices=("aligned", "official"), default=DEFAULT_LOSS)
    parser.add_argument("--propagation", choices=("asm", "fresnel"), default=DEFAULT_PROPAGATION)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    try:
        device = resolve_device(args.device)
    except ValueError as error:
        parser.error(str(error))

    config = {"loss": args.loss, "propagation": args.propagation, "resolution": GRID}
    start_epoch, train_losses, valid_losses = 0, [], []
    if args.resume:
        if not CHECKPOINT_PATH.is_file():
            parser.error(f"Checkpoint not found: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config:
            parser.error(f"Resume requires the checkpoint's settings: {checkpoint['config']}")
        start_epoch = checkpoint["epoch"]
        if start_epoch > args.epochs:
            parser.error(f"Checkpoint has already completed {start_epoch} epochs.")
        train_losses, valid_losses = checkpoint["train_losses"], checkpoint["valid_losses"]

    train_path, valid_path = training_paths()
    for directory, indices in ((train_path, TRAIN_INDICES), (valid_path, VALID_INDICES)):
        missing = next((image for index in indices
                        if not (image := directory / f"{index:04d}.png").is_file()), None)
        if missing is not None:
            parser.error(f"Missing DIV2K image: {missing}. "
                         "Set RYU_NETB_DATA_ROOT or RYU_NETB_TRAIN_DIR / RYU_NETB_VALID_DIR.")

    torch.manual_seed(12)
    net = RyuNetB(args.propagation).to(device)
    objective = HologramLoss(build_loss(args.loss), args.propagation).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    if args.resume:
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        del checkpoint

    for directory in (CHECKPOINT_PATH.parent, MODEL_PATH.parent, LOSS_DIR, PREVIEW_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    print(net.describe())
    print(f"Loss: {loss_description(args.loss)}")
    for epoch in trange(start_epoch, args.epochs, desc="Native Ryu NetB"):
        rng = random.Random(12 + epoch)
        train_losses.append(run_split(net, objective, train_path, TRAIN_INDICES, device,
                                      rng, optimizer=optimizer))
        preview = PREVIEW_DIR / f"phase_ryu_netb_{epoch + 1:03d}.png" if epoch % 10 == 0 else None
        valid_losses.append(run_split(net, objective, valid_path, VALID_INDICES, device,
                                      rng, preview=preview))
        print(f"Epoch {epoch + 1}: train {train_losses[-1]:.6f}, valid {valid_losses[-1]:.6f}")

        temporary_checkpoint = CHECKPOINT_PATH.with_suffix(".tmp")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_losses": train_losses,
            "valid_losses": valid_losses,
            "config": config,
        }, temporary_checkpoint)
        temporary_checkpoint.replace(CHECKPOINT_PATH)
        save_history(train_losses, valid_losses)

    torch.save({"model_state_dict": net.state_dict(), "config": config}, MODEL_PATH)
    print(f"Saved final weights to {MODEL_PATH}")


if __name__ == "__main__":
    main()
