from pathlib import Path


def save_loss_curve(version, train_losses, valid_losses=None, output_dir="loss_curves"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; loss curve was not saved.")
        return

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss", linewidth=2)

    if valid_losses:
        valid_epochs = range(1, len(valid_losses) + 1)
        plt.plot(valid_epochs, valid_losses, label="Valid Loss", linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Version {version} Loss Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path / f"loss_curve_{version}.png", dpi=200)
    plt.close()
