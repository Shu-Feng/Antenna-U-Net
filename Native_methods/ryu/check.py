"""Check native Ryu depth conditioning and end-to-end gradients."""

import argparse

import torch

from loss import HologramLoss
from model import RyuNet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--4k", dest="full_resolution", action="store_true")
    parser.add_argument("--official-loss", action="store_true", help="Also load pretrained VGG16.")
    args = parser.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this PyTorch installation.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    torch.manual_seed(12)
    shape = (2160, 3840) if args.full_resolution else (64, 128)
    net = RyuNet().to(device).train()
    target = torch.rand((1, 1, *shape), device=device)
    field = torch.complex(target, torch.zeros_like(target))
    wavelength, pitch = 532e-9, 3.6e-6
    depths = torch.tensor([0.18, 0.23], device=device)
    bias = net.compute_parameter_bias(depths)
    assert bias.shape[-2:] == (1, 1)
    assert torch.any(bias[0] != bias[1]), "The bottleneck bias must respond to depth."
    modes = ("aligned", "official") if args.official_loss else ("aligned",)

    for backend in ("asm", "fresnel"):
        for mode in modes:
            net.zero_grad(set_to_none=True)
            phase = net(field, z=0.205)
            objective = HologramLoss(mode, backend).to(device)
            value, reconstruction = objective(phase, target, wavelength, 0.205, pitch)
            assert phase.shape == reconstruction.shape == target.shape
            assert torch.isfinite(value) and torch.isfinite(phase).all()
            value.backward()
            assert any(p.grad is not None and torch.any(p.grad != 0)
                       for p in net.embed_distance.parameters())
            print(f"{backend}: {mode} loss={value.item():.6f}; depth gradients OK")

    net.eval()
    with torch.no_grad():
        for depth in (0.15, 0.26):
            phase = net(field, z=depth)
            assert torch.isfinite(phase).all() and phase.abs().max() <= torch.pi
    print(f"Ryu self-check passed on {device}.")


if __name__ == "__main__":
    main()
