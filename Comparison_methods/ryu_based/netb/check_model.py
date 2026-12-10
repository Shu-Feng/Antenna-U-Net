"""Structural smoke test for the Net-B cascade."""

import torch

import model
from config import NET_KWARGS


def main():
    net = model.RyuHoloNet(**NET_KWARGS).eval()

    assert net.initial_phase is not net.final_phase
    assert net.initial_phase.embed_distance is not net.final_phase.embed_distance
    assert net.initial_phase.unet.in_layer[0].net[1].in_channels == 1
    assert net.final_phase.unet.in_layer[0].net[1].in_channels == 2

    for subnetwork in (net.initial_phase, net.final_phase):
        for block in (subnetwork.embed_distance, subnetwork.embed_wavelength,
                      subnetwork.embed_pitch):
            assert sum(p.numel() for p in block.parameters()) == 131328
    assert net.injection_parameters() == 6 * 131328

    with torch.no_grad():
        padded, _ = net._pad_to_divisible(torch.rand(1, 1, 1024, 1024))
        bottleneck, _ = net.initial_phase.unet.encode_to_bottleneck(padded)
    assert bottleneck.shape == (1, 256, 4, 4), bottleneck.shape

    image = torch.rand(1, 1, 1024, 1024)
    depth = torch.tensor([0.205])
    with torch.no_grad():
        phase, initial_phase = net(
            image, z=depth, wavelength=532e-9, pitch=3.6e-6, return_aux=True)
        other = net(image, z=depth, wavelength=660e-9, pitch=3.74e-6)

    assert phase.shape == image.shape
    assert initial_phase.shape == image.shape
    assert torch.isfinite(phase).all() and torch.isfinite(initial_phase).all()
    assert (phase - other).abs().max().item() > 0, "conditions do not affect output"
    assert net.initial_phase.bottleneck_channels == 256

    print(net.describe())
    print("cascade smoke test: OK")


if __name__ == "__main__":
    main()
