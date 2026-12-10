"""Image loading and colour-space helpers."""

import cv2
import numpy
import torch


def srgb_to_lin(image):
    thresh = 0.04045

    if torch.is_tensor(image):
        low_val = image <= thresh
        im_out = torch.zeros_like(image)
        im_out[low_val] = 25 / 323 * image[low_val]
        im_out[torch.logical_not(low_val)] = (
            (200 * image[torch.logical_not(low_val)] + 11) / 211) ** (12 / 5)
    else:
        im_out = numpy.where(image <= thresh, image / 12.92,
                             ((image + 0.055) / 1.055) ** (12 / 5))

    return im_out


def lin_to_srgb(image):
    thresh = 0.0031308

    return numpy.where(image <= thresh, 12.92 * image,
                       1.055 * (image ** (1 / 2.4)) - 0.055)


def _prepare(gray, flip, convert):
    flip = flip % 4
    if flip == 1:
        gray = cv2.flip(gray, flipCode=1)
    if flip == 2:
        gray = cv2.flip(gray, flipCode=0)
    if flip == 3:
        gray = cv2.flip(gray, flipCode=-1)

    gray = gray / 255.0
    if convert:
        gray = srgb_to_lin(gray)
    return gray


def Loadimage(path, channel=2, flip=0, m=3840, n=2160, convert=True):
    img = cv2.imread(path)
    img2 = cv2.resize(img, (m, n))
    gray = cv2.split(img2)[channel]
    return _prepare(gray, flip, convert)


def loadimage(path, image_index, channel=2, flip=0, m=3840, n=2160,
              convert=False):
    """Load one DIV2K frame as a (1, 1, n, m) amplitude tensor on the GPU."""
    image_path = path + "\\" + f"{image_index:04d}" + ".png"
    img = cv2.imread(image_path)
    img2 = cv2.resize(img, (m, n))
    gray = cv2.split(img2)[channel]

    gray = _prepare(gray, flip, convert)
    gray = torch.from_numpy(gray).cuda()
    gray = torch.sqrt(gray)
    return gray.float().view(1, 1, n, m)
