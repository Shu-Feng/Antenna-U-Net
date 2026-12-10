"""Verify that the Ryu bottleneck hook preserves the unpatched HoloNet U-Net."""

import torch

from holonet_unet import HoloNetUnet, UnfoldedHoloNetUnet, import_official_unet_modules
from holonet_unet import convert_nested_to_unfolded


def main():
    torch.manual_seed(12)
    config = dict(in_channels=1, out_channels=1, nf0=8, num_down=4, max_channels=128)
    official_unet, _, _, _ = import_official_unet_modules()
    reference = official_unet(1, 1, 8, 4, 128, use_dropout=False, outermost_linear=True).eval()
    patched = HoloNetUnet(**config).eval()
    unfolded = UnfoldedHoloNetUnet(**config).eval()
    patched.net.load_state_dict(reference.state_dict())
    legacy = convert_nested_to_unfolded(reference.state_dict(), num_down=4, src_prefix="")
    unfolded.load_state_dict(legacy)

    for shape in ((1, 1, 64, 128), (2, 1, 128, 256)):
        image = torch.rand(shape, requires_grad=True)
        expected = reference(image)
        current = patched(image)
        torch.testing.assert_close(current, expected, rtol=0, atol=0)
        torch.testing.assert_close(unfolded(image), expected, rtol=0, atol=0)
        expected_grad, = torch.autograd.grad(expected.square().mean(), image)
        current_grad, = torch.autograd.grad(current.square().mean(), image)
        torch.testing.assert_close(current_grad, expected_grad, rtol=0, atol=0)
    print("Patched and unfolded U-Nets match the reference before depth injection.")


if __name__ == "__main__":
    main()
