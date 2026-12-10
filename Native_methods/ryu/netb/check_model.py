"""Check NetB's two depth embeddings, phase shapes, and reconstruction gradients."""

import argparse
import math

import torch

from config import DEFAULT_PROPAGATION, PITCH, WAVELENGTH
from holonet_unet import count_parameters
from loss import HologramLoss, build_loss
from model import RyuNetB
from tools import resolve_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--propagation", choices=("asm", "fresnel"), default=DEFAULT_PROPAGATION)
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(12)
    net = RyuNetB(args.propagation).to(device)
    assert net.divisible_by == 256
    assert net.initial_phase.embed_distance is not net.final_phase.embed_distance
    for subnetwork, input_channels in ((net.initial_phase, 1), (net.final_phase, 2)):
        assert subnetwork.unet.in_layer[0].net[1].in_channels == input_channels
        assert subnetwork.unet.center_channels == 256
        assert count_parameters(subnetwork.embed_distance) == 131328
        depth = torch.tensor([0.18, 0.23], device=device)
        with torch.no_grad():
            bias = subnetwork.embed_distance(subnetwork.norm_distance(depth))
        assert bias.shape == (2, 256, 1, 1) and torch.any(bias[0] != bias[1])

    amplitude = torch.rand(1, 1, 250, 254, device=device)
    phase, initial = net(amplitude, z=0.19, return_aux=True)
    for output in (phase, initial):
        assert output.shape == amplitude.shape
        assert torch.isfinite(output).all() and output.abs().max() <= math.pi
    objective = HologramLoss(build_loss("aligned"), args.propagation).to(device)
    loss, reconstruction = objective(phase, amplitude, WAVELENGTH, 0.19, PITCH)
    assert reconstruction.shape == amplitude.shape and torch.isfinite(loss)
    loss.backward()
    for subnetwork in (net.initial_phase, net.final_phase):
        gradients = [p.grad for p in subnetwork.embed_distance.parameters()]
        assert all(grad is not None and torch.isfinite(grad).all() for grad in gradients)
        assert any(torch.any(grad != 0) for grad in gradients)
    print(net.describe())
    print(f"NetB forward and reconstruction backward passed on {device}.")


if __name__ == "__main__":
    main()
