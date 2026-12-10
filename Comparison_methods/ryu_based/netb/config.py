"""Shared experiment configuration."""

NET_KWARGS = dict(
    in_channels=1,
    num_features_init=16,
    num_down=4,
    max_features=256,
    down_stride=4,
    channel_schedule=(16, 128, 256, 256, 256),
    distance_range=(180e-3, 230e-3),
    wavelength_range=(473e-9, 660e-9),
    pitch_range=(3.6e-6, 3.74e-6),
    wavelength=532e-9,
    pitch=3.6e-6,
    propagation_backend="asm",
)

OUTPUT_TAG = "netb_rgb"
WAVELENGTHS = [473e-9, 532e-9, 660e-9]
WAVELENGTH_TO_CHANNEL = {473: 0, 532: 1, 660: 2}  # OpenCV BGR
PITCH_VALUES = [3.6e-6, 3.74e-6]
TRAIN_DISTANCES = [value * 1e-3 for value in range(180, 231)]
EVAL_DISTANCES = [value * 1e-3 for value in range(150, 261)]

GRID = (2160, 3840)
