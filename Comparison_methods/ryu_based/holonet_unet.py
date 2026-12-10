"""
==============================================================================
==============================================================================
"The proposed network consists of an encoder, a decoder, and a depth embedding
block. The structures of the encoder and the decoder refer to HoloNet [18]"
"The encoder and the decoder refer to HoloNet [18], but we set strides to 4,
initially 2."
patch is a single forward pre-hook at the bottleneck."
style="unfolded"
==============================================================================
==============================================================================
for i in reversed(range(num_down - 1)):
self.unet_block = UnetSkipConnectionBlock(..., submodule=self.unet_block)
# UnetSkipConnectionBlock.forward
def forward(self, x):
forward_passed = self.model(x)        # model = [DownBlock, (sub), UpBlock]
return torch.cat([x, forward_passed], 1)
② monkey-patch `UpBlock.forward`
"""

import os
import sys

import torch
import torch.nn as nn

# This is the same Unet class used by HoloNet's PhaseOnlyUnet. The dependency
# is vendored inside this directory, so importing it never reaches outside the
# clean baseline folder.
from utils.pytorch_prototyping.pytorch_prototyping import Unet


# =====================================================================
# =====================================================================

def import_official_unet_modules():
    """Load the vendored HoloNet prototyping U-Net, with no external paths."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here in sys.path:
        sys.path.remove(here)
    sys.path.insert(0, here)
    try:
        from utils.pytorch_prototyping.pytorch_prototyping import (
            Conv2dSame as OfficialConv2dSame,
            DownBlock as OfficialDownBlock,
            Unet as OfficialUnet,
            UpBlock as OfficialUpBlock,
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "missing local HoloNet U-Net dependency: "
            "utils/pytorch_prototyping/pytorch_prototyping.py"
        ) from exc
    return OfficialUnet, OfficialConv2dSame, OfficialDownBlock, OfficialUpBlock


_import_official_unet_modules = import_official_unet_modules


# =====================================================================
# =====================================================================


class Conv2dSame(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, bias=True,
                 padding_layer=nn.ReflectionPad2d):
        super().__init__()
        ka = kernel_size // 2
        kb = ka - 1 if kernel_size % 2 == 0 else ka
        self.net = nn.Sequential(
            padding_layer((ka, kb, ka, kb)),
            nn.Conv2d(in_channels, out_channels, kernel_size, bias=bias, stride=1),
        )
        self.weight = self.net[1].weight
        self.bias = self.net[1].bias

    def forward(self, x):
        return self.net(x)


class DownBlock(nn.Module):
    """
    stride=4 -> kernel=8, pad=2
    """

    def __init__(self, in_channels, out_channels, prep_conv=True,
                 middle_channels=None, use_dropout=False, dropout_prob=0.1,
                 norm=nn.BatchNorm2d, stride=2):
        super().__init__()
        if middle_channels is None:
            middle_channels = in_channels

        net = []
        if prep_conv:
            net += [
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_channels, middle_channels, kernel_size=3,
                          padding=0, stride=1,
                          bias=True if norm is None else False),
            ]
            if norm is not None:
                net += [norm(middle_channels, affine=True)]
            net += [nn.LeakyReLU(0.2, True)]
            if use_dropout:
                net += [nn.Dropout2d(dropout_prob, False)]

        pad = stride // 2
        kernel = stride + 2 * pad
        net += [
            nn.ReflectionPad2d(pad),
            nn.Conv2d(middle_channels, out_channels, kernel_size=kernel,
                      padding=0, stride=stride,
                      bias=True if norm is None else False),
        ]
        if norm is not None:
            net += [norm(out_channels, affine=True)]
        net += [nn.LeakyReLU(0.2, True)]
        if use_dropout:
            net += [nn.Dropout2d(dropout_prob, False)]

        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):

    def __init__(self, in_channels, out_channels, post_conv=True,
                 use_dropout=False, dropout_prob=0.1, norm=nn.BatchNorm2d,
                 upsampling_mode="transpose", stride=2):
        super().__init__()
        bias_flag = True if norm is None else False

        pad = stride // 2
        kernel = stride + 2 * pad

        net = []
        if upsampling_mode == "transpose":
            net += [
                nn.ConvTranspose2d(in_channels, out_channels,
                                   kernel_size=kernel, stride=stride,
                                   padding=pad, bias=bias_flag),
            ]
        elif upsampling_mode == "bilinear":
            net += [
                nn.UpsamplingBilinear2d(scale_factor=stride),
                Conv2dSame(in_channels, out_channels, kernel_size=3, bias=bias_flag),
            ]
        elif upsampling_mode == "nearest":
            net += [
                nn.UpsamplingNearest2d(scale_factor=stride),
                Conv2dSame(in_channels, out_channels, kernel_size=3, bias=bias_flag),
            ]
        else:
            raise ValueError(f"Unknown upsampling mode: {upsampling_mode}")

        if norm is not None:
            net += [norm(out_channels, affine=True)]
        net += [nn.ReLU(True)]
        if use_dropout:
            net += [nn.Dropout2d(dropout_prob, False)]

        if post_conv:
            net += [Conv2dSame(out_channels, out_channels, kernel_size=3,
                               bias=bias_flag)]
            if norm is not None:
                net += [norm(out_channels, affine=True)]
            net += [nn.ReLU(True)]
            if use_dropout:
                net += [nn.Dropout2d(dropout_prob, False)]

        self.net = nn.Sequential(*net)

    def forward(self, x, skipped=None):
        if skipped is not None:
            return self.net(torch.cat([skipped, x], dim=1))
        return self.net(x)


def resolve_unet_modules(backend):
    if backend == "official":
        return import_official_unet_modules()
    raise ValueError("this version supports only the local official HoloNet U-Net backend.")


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# =====================================================================
# =====================================================================


def find_patch_point(unet):
    node = unet.unet_block
    depth = 0
    while len(node.model) > 2:
        node = node.model[1]
        depth += 1
    assert len(node.model) == 2, (
        f"inner block model length must be 2, got {len(node.model)}")
    return node.model[-1], depth


class HoloNetUnet(nn.Module):
    """
    net = [Unet(1, 1, num_features_init, num_down, max_features,
    use_dropout=False, upsampling_mode='transpose',
    norm=norm, outermost_linear=True),
    nn.Hardtanh(-math.pi, math.pi)]
    """

    def __init__(self, in_channels=1, out_channels=1,
                 num_features_init=8, num_down=4, max_features=128,
                 nf0=None, max_channels=None,
                 use_dropout=False, dropout_prob=0.1,
                 upsampling_mode="transpose", norm=nn.BatchNorm2d,
                 outermost_linear=True, backend="official"):
        super().__init__()

        if nf0 is not None:
            num_features_init = nf0
        if max_channels is not None:
            max_features = max_channels

        if backend != "official":
            raise ValueError(
                "style='patched' requires backend='official' (needs the official Unet class)."
                f"current backend={backend!r}; "
                "without official utils, use style='unfolded'.")

        self.backend = backend
        self.style = "patched"
        self.num_down = num_down
        self.num_features_init = num_features_init
        self.max_features = max_features
        self.level_channels = [min(2 ** k * num_features_init, max_features)
                               for k in range(num_down)]
        self.center_channels = self.level_channels[-1]

        # Same construction form as HoloNet's PhaseOnlyUnet:
        #   Unet(1, 1, num_features_init, num_down, max_features, ...)
        self.net = Unet(
            in_channels,
            out_channels,
            num_features_init,
            num_down,
            max_features,
            use_dropout=use_dropout,
            upsampling_mode=upsampling_mode,
            norm=norm,
            outermost_linear=outermost_linear,
        )

        patch_point, self._patch_depth = find_patch_point(self.net)
        self._parameter_patch = None
        self._hook_handle = patch_point.register_forward_pre_hook(
            self._apply_parameter_patch)

    @property
    def patch_point(self):
        return find_patch_point(self.net)[0]

    @property
    def patch_depth(self):
        return self._patch_depth


    def _apply_parameter_patch(self, module, args):
        patch = self._parameter_patch
        if patch is None:
            return None
        return (args[0] + patch,) + tuple(args[1:])


    def forward(self, x, parameter_bias=None):
        self._parameter_patch = parameter_bias
        try:
            return self.net(x)
        finally:
            self._parameter_patch = None

    def remove_patch_hook(self):
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def __repr__(self):
        return (f"HoloNetUnet(style='patched', backend={self.backend!r}, "
                f"num_features_init={self.num_features_init}, "
                f"num_down={self.num_down}, max_features={self.max_features}, "
                f"level_channels={self.level_channels}, "
                f"patch_point=innermost UpBlock @ depth {self.patch_depth})")


# =====================================================================
# =====================================================================
#
#     for i in reversed(range(num_down - 1)):
#         unet_block = UnetSkipConnectionBlock(c_i, c_{i+1}, submodule=unet_block)
#
#     a_0 = in_layer(x)                      # c_0 @ level 0
#     a_k = Down_{k-1}(a_{k-1})              # c_k @ level k,  k = 1..num_down-1
#     h   = Up_c(b) ; h = cat([a_{num_down-1}, h], 1)        # 2*c_{num_down-1}
#     for k = num_down-2 .. 0:
#         h = Up_k(h) ; h = cat([a_k, h], 1)                 # 2*c_k
#     out = out_layer(h)                     # Conv2dSame(2*nf0, out_channels)
#
#       UnetSkipConnectionBlock(outer=c, inner=c, submodule=None)


class UnfoldedHoloNetUnet(nn.Module):

    def __init__(self, in_channels=1, out_channels=1,
                 num_features_init=8, num_down=4, max_features=128,
                 nf0=None, max_channels=None,
                 use_dropout=False, dropout_prob=0.1,
                 upsampling_mode="transpose", norm=nn.BatchNorm2d,
                 outermost_linear=True, down_stride=2, center_norm=None,
                 backend="official"):
        super().__init__()
        assert num_down > 0, "Need at least one downsampling layer in UNET."

        if nf0 is not None:
            num_features_init = nf0
        if max_channels is not None:
            max_features = max_channels

        UnetCls, Conv2dSameImpl, DownBlockImpl, UpBlockImpl = \
            resolve_unet_modules(backend)
        self.backend = backend
        self.style = "unfolded"
        self.official_unet_cls = UnetCls

        self.num_down = num_down
        self.num_features_init = num_features_init
        self.max_features = max_features
        self.down_stride = down_stride
        self.upsampling_mode = upsampling_mode

        self.level_channels = [min(2 ** k * num_features_init, max_features)
                               for k in range(num_down)]

        in_layer = [Conv2dSameImpl(in_channels, num_features_init, kernel_size=3,
                                   bias=True if norm is None else False)]
        if norm is not None:
            in_layer += [norm(num_features_init, affine=True)]
        in_layer += [nn.LeakyReLU(0.2, True)]
        if use_dropout:
            in_layer += [nn.Dropout2d(dropout_prob)]
        self.in_layer = nn.Sequential(*in_layer)

        # ---- encoder: Down_{k-1}: c_k -> c_{k+1} ----
        self.down_blocks = nn.ModuleList()
        for k in range(num_down - 1):
            if backend == "local":
                self.down_blocks.append(
                    DownBlockImpl(self.level_channels[k],
                                  self.level_channels[k + 1],
                                  use_dropout=use_dropout,
                                  dropout_prob=dropout_prob,
                                  norm=norm, stride=down_stride))
            else:
                self.down_blocks.append(
                    DownBlockImpl(self.level_channels[k],
                                  self.level_channels[k + 1],
                                  use_dropout=use_dropout,
                                  dropout_prob=dropout_prob,
                                  norm=norm))

        use_official_center = (backend == "official" and down_stride == 2)
        center_channels = self.level_channels[-1]
        self.center_channels = center_channels
        if use_official_center:
            self.center_down = DownBlockImpl(
                center_channels, center_channels,
                use_dropout=use_dropout, dropout_prob=dropout_prob,
                norm=center_norm)
            self.center_up = UpBlockImpl(
                center_channels, center_channels,
                use_dropout=use_dropout, dropout_prob=dropout_prob,
                norm=center_norm, upsampling_mode=upsampling_mode)
        else:
            self.center_down = DownBlock(
                center_channels, center_channels,
                use_dropout=use_dropout, dropout_prob=dropout_prob,
                norm=center_norm, stride=down_stride)
            self.center_up = UpBlock(
                center_channels, center_channels,
                use_dropout=use_dropout, dropout_prob=dropout_prob,
                norm=center_norm, upsampling_mode=upsampling_mode,
                stride=down_stride)

        # ---- decoder: Up_k: 2*c_{k+1} -> c_k ----
        self.up_blocks = nn.ModuleList()
        for k in range(num_down - 2, -1, -1):
            if backend == "official" and down_stride == 2:
                self.up_blocks.append(
                    UpBlockImpl(2 * self.level_channels[k + 1],
                                self.level_channels[k],
                                use_dropout=use_dropout,
                                dropout_prob=dropout_prob,
                                norm=norm, upsampling_mode=upsampling_mode))
            else:
                self.up_blocks.append(
                    UpBlock(2 * self.level_channels[k + 1],
                            self.level_channels[k],
                            use_dropout=use_dropout,
                            dropout_prob=dropout_prob,
                            norm=norm, upsampling_mode=upsampling_mode,
                            stride=down_stride))

        out_layer = [Conv2dSameImpl(2 * num_features_init, out_channels,
                                    kernel_size=3,
                                    bias=outermost_linear or (norm is None))]
        if not outermost_linear:
            if norm is not None:
                out_layer += [norm(out_channels, affine=True)]
            out_layer += [nn.ReLU(True)]
            if use_dropout:
                out_layer += [nn.Dropout2d(dropout_prob)]
        self.out_layer = nn.Sequential(*out_layer)
        self.out_layer_weight = self.out_layer[0].weight


    def encode_to_bottleneck(self, x):
        h = self.in_layer(x)
        skips = [h]
        for down in self.down_blocks:
            h = down(h)
            skips.append(h)
        bottleneck = self.center_down(h)
        return bottleneck, skips

    def decode_from_bottleneck(self, bottleneck, skips):
        h = self.center_up(bottleneck)
        h = torch.cat([skips[-1], h], dim=1)
        for up, skip in zip(self.up_blocks, reversed(skips[:-1])):
            h = up(h)
            h = torch.cat([skip, h], dim=1)
        return self.out_layer(h)

    def forward(self, x, parameter_bias=None):
        bottleneck, skips = self.encode_to_bottleneck(x)
        if parameter_bias is not None:
            bottleneck = bottleneck + parameter_bias
        return self.decode_from_bottleneck(bottleneck, skips)

    def forward_official_style(self, x):
        return self.forward(x, parameter_bias=None)

    def __repr__(self):
        return (f"UnfoldedHoloNetUnet(style='unfolded', backend={self.backend!r}, "
                f"num_features_init={self.num_features_init}, "
                f"num_down={self.num_down}, max_features={self.max_features}, "
                f"level_channels={self.level_channels})")


# =====================================================================
# =====================================================================

STYLES = ("patched",)


def build_holonet_unet(style="patched", backend="official", **kwargs):
    if style != "patched" or backend != "official":
        raise ValueError(
            "this version supports only style='patched', backend='official',"
            "and the local HoloNet U-Net.")
    return HoloNetUnet(backend=backend, **kwargs)


# =====================================================================
# =====================================================================
#
#     unfolded:  unet.in_layer.*  unet.down_blocks.{k}.*  unet.center_down.*
#                unet.center_up.*  unet.up_blocks.{k}.*  unet.out_layer.*
#     nested:    unet.in_layer.*  unet.unet_block.model.1.model.1...model.0.*
#                unet.out_layer.*
#


def _nested_prefix(depth):
    return "unet_block" + ".model.1" * depth


def _unfolded_rel_to_nested_rel(rest, num_down):
    if rest.startswith(("in_layer.", "out_layer.", "out_layer_weight")):
        return rest
    if rest.startswith("center_down."):
        return _nested_prefix(num_down - 1) + ".model.0." + \
            rest[len("center_down."):]
    if rest.startswith("center_up."):
        return _nested_prefix(num_down - 1) + ".model.1." + \
            rest[len("center_up."):]
    if rest.startswith("down_blocks."):
        index_str, _, tail = rest[len("down_blocks."):].partition(".")
        return _nested_prefix(int(index_str)) + ".model.0." + tail
    if rest.startswith("up_blocks."):
        index_str, _, tail = rest[len("up_blocks."):].partition(".")
        return _nested_prefix(num_down - 2 - int(index_str)) + ".model.2." + tail
    return None


def _nested_rel_to_unfolded_rel(rest, num_down):
    """
    unet_block.model.1.model.1.model.1.model.1.net.0.bias
    """
    if rest.startswith(("in_layer.", "out_layer.", "out_layer_weight")):
        return rest
    if not rest.startswith("unet_block"):
        return None

    tokens = rest.split(".")
    cursor = 1
    depth = 0
    while (cursor + 3 < len(tokens)
           and tokens[cursor] == "model" and tokens[cursor + 1] == "1"
           and tokens[cursor + 2] == "model"):
        depth += 1
        cursor += 2

    if cursor + 1 >= len(tokens) or tokens[cursor] != "model":
        return None
    slot = int(tokens[cursor + 1])
    tail = ".".join(tokens[cursor + 2:])

    is_center = (depth == num_down - 1)
    if slot == 0:
        head = "center_down" if is_center else f"down_blocks.{depth}"
    else:
        head = "center_up" if is_center else f"up_blocks.{num_down - 2 - depth}"
    return f"{head}.{tail}" if tail else head


def convert_unfolded_to_nested(state_dict, num_down=4,
                               src_prefix="", dst_prefix="net.", verbose=False):
    """
    src_prefix
    dst_prefix
    """
    out = {}
    for key, value in state_dict.items():
        if src_prefix:
            if not key.startswith(src_prefix):
                out[key] = value
                continue
            rel = key[len(src_prefix):]
            new_rel = _unfolded_rel_to_nested_rel(rel, num_down)
            out[dst_prefix + (new_rel if new_rel is not None else rel)] = value
        else:
            new_rel = _unfolded_rel_to_nested_rel(key, num_down)
            out[(dst_prefix + new_rel) if new_rel is not None else key] = value
    if verbose:
        print(f"[unfolded->nested] {len(state_dict)} -> {len(out)}  keys")
    return out


def convert_nested_to_unfolded(state_dict, num_down=4,
                               src_prefix="net.", dst_prefix="", verbose=False):
    out = {}
    for key, value in state_dict.items():
        if src_prefix:
            if not key.startswith(src_prefix):
                out[key] = value
                continue
            rel = key[len(src_prefix):]
            new_rel = _nested_rel_to_unfolded_rel(rel, num_down)
            out[dst_prefix + (new_rel if new_rel is not None else rel)] = value
        else:
            new_rel = _nested_rel_to_unfolded_rel(key, num_down)
            out[(dst_prefix + new_rel) if new_rel is not None else key] = value
    if verbose:
        print(f"[nested->unfolded] {len(state_dict)} -> {len(out)}  keys")
    return out


if __name__ == "__main__":
    print("=" * 70)
    print("holonet_unet.py self-check (CPU, small size)")
    print("=" * 70)
    cfg = dict(in_channels=1, out_channels=1, num_features_init=8, num_down=4,
               max_features=128, use_dropout=False, upsampling_mode="transpose",
               norm=nn.BatchNorm2d, outermost_linear=True)

    patched = build_holonet_unet(style="patched", backend="official", **cfg).eval()
    unfolded = build_holonet_unet(style="unfolded", backend="official", **cfg).eval()
    p_p = count_parameters(patched)
    p_u = count_parameters(unfolded)
    print(f"patched  params: {p_p:,}")
    print(f"unfolded params: {p_u:,}")
    print(f"difference    : {p_u - p_p:+,}")
    assert p_p == p_u, "both styles must have the same parameter count"

    sd_unf = unfolded.state_dict()
    sd_nested = convert_unfolded_to_nested(sd_unf, num_down=4,
                                           src_prefix="", dst_prefix="net.")
    missing, unexpected = patched.load_state_dict(sd_nested, strict=False)
    print(f"weight transfer: missing={len(missing)}, unexpected={len(unexpected)}")
    assert not missing and not unexpected, (missing[:5], unexpected[:5])

    torch.manual_seed(0)
    x = torch.rand(1, 1, 64, 128)
    with torch.no_grad():
        bias = torch.randn(1, patched.center_channels, 1, 1)
        y_p_plain = patched(x)
        y_u_plain = unfolded(x)
        y_p = patched(x, parameter_bias=bias)
        y_u = unfolded(x, parameter_bias=bias)
    d_plain = (y_p_plain - y_u_plain).abs().max().item()
    d_patch = (y_p - y_u).abs().max().item()
    print(f"no patch  max|patched - unfolded| = {d_plain:.4e}")
    print(f"patched   max|patched - unfolded| = {d_patch:.4e}")
    assert d_plain == 0.0 and d_patch == 0.0, "both styles must be bit-identical"

    sd_back = convert_nested_to_unfolded(sd_nested, num_down=4,
                                         src_prefix="net.", dst_prefix="")
    assert set(sd_back.keys()) == set(sd_unf.keys()), "round-trip keys must match"
    print("round-trip keys match OK")
    print("\nOK")
