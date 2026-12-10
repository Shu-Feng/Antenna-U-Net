import torch
from torch import nn
import torch.fft as fft


class ASM_split(nn.Module):
    def __init__(self, wavelength, res, roi, pitch, apply_constraint=False):
        super().__init__()
        self.pitch = pitch  # mm
        self.wavelength = wavelength * 1e-6  # mm
        self.pixelx = res[0]
        self.pixely = res[1]

        self.pad = 1
        fx = torch.linspace(-1 / 2 / self.pitch, 1 / 2 / self.pitch, (1 + self.pad) * self.pixelx)
        self.dfx = 1 / ((1 + self.pad) * self.pixelx * self.pitch)
        fy = torch.linspace(-1 / 2 / self.pitch, 1 / 2 / self.pitch, (1 + self.pad) * self.pixely)
        self.dfy = 1 / ((1 + self.pad) * self.pixely * self.pitch)
        fx, fy = torch.meshgrid(fx, fy, indexing='ij')
        self.register_buffer('fx', fx)
        self.register_buffer('fy', fy)
        self.padding = nn.ZeroPad2d((int(self.pad / 2 * self.pixely), int(self.pad / 2 * self.pixely),
                                     int(self.pad / 2 * self.pixelx), int(self.pad / 2 * self.pixelx)))

        self.cropx = (res[0] - roi[0]) // 2
        self.cropy = (res[1] - roi[1]) // 2
        self.apply_constraint = apply_constraint

    def forward(self, amplitude, phase, distance):  # holo[4,1,2160,3840] #distance[4,1]

        batchsize = distance.shape[0]
        # v2: keep the frequency grid shared across the batch to avoid
        # allocating a full copy per sample.
        fX = self.fx.unsqueeze(0).unsqueeze(0)
        fY = self.fy.unsqueeze(0).unsqueeze(0)

        distance = distance.to(dtype=amplitude.dtype).unsqueeze(2).unsqueeze(3)  ##[4,1,1,1]
        holor = amplitude * torch.cos(phase)
        holoi = amplitude * torch.sin(phase)

        holor = self.padding(holor)
        holoi = self.padding(holoi)

        bandlimitx = 1 / (torch.sqrt((2 * self.dfx * distance) ** 2 + 1) * self.wavelength)  # [4,1,1,1]
        bandlimity = 1 / (torch.sqrt((2 * self.dfy * distance) ** 2 + 1) * self.wavelength)
        bandlimit = (torch.abs(fX) < bandlimitx) & (torch.abs(fY) < bandlimity)

        if self.apply_constraint:  # apply constraint on freq domain
            fxlimit = 1 / 3 / self.pitch
            fylimit = 1 / 3 / self.pitch
            bandlimit_constraint = (torch.abs(fX) < fxlimit) & (torch.abs(fY) < fylimit)
            bandlimit = bandlimit * bandlimit_constraint

        gamma = torch.sqrt(torch.clamp(
            1 - (self.wavelength * fX) ** 2 - (self.wavelength * fY) ** 2,
            min=0,
        ))

        Hr = torch.cos(2 * torch.pi / self.wavelength * distance * gamma) * bandlimit
        Hi = torch.sin(2 * torch.pi / self.wavelength * distance * gamma) * bandlimit

        # propagation
        Fre1 = fft.fftshift(fft.fft2(fft.fftshift(holor, dim=(-2, -1)), dim=(-2, -1), norm='ortho'), dim=(-2, -1))
        Fre2 = fft.fftshift(fft.fft2(fft.fftshift(holoi, dim=(-2, -1)), dim=(-2, -1), norm='ortho'), dim=(-2, -1))
        Frer = torch.real(Fre1) - torch.imag(Fre2)
        Frei = torch.imag(Fre1) + torch.real(Fre2)
        prop_fr = Frer * Hr - Frei * Hi
        prop_fi = Frei * Hr + Frer * Hi
        reconstruct1 = fft.ifftshift(fft.ifft2(fft.ifftshift(prop_fr, dim=(-2, -1)), dim=(-2, -1), norm='ortho'),
                                     dim=(-2, -1))
        reconstruct2 = fft.ifftshift(fft.ifft2(fft.ifftshift(prop_fi, dim=(-2, -1)), dim=(-2, -1), norm='ortho'),
                                     dim=(-2, -1))
        reconstructr = torch.real(reconstruct1) - torch.imag(reconstruct2)
        reconstructi = torch.imag(reconstruct1) + torch.real(reconstruct2)
        reconstructr = reconstructr[:, :, int(self.pad / 2 * self.pixelx):int((2 + self.pad) / 2 * self.pixelx),
                       int(self.pad / 2 * self.pixely):int((2 + self.pad) / 2 * self.pixely)]
        reconstructi = reconstructi[:, :, int(self.pad / 2 * self.pixelx):int((2 + self.pad) / 2 * self.pixelx),
                       int(self.pad / 2 * self.pixely):int((2 + self.pad) / 2 * self.pixely)]

        # crop to roi region
        reconstructr = reconstructr[:, :, self.cropx:self.pixelx - self.cropx,
                       self.cropy:self.pixely - self.cropy]
        reconstructi = reconstructi[:, :, self.cropx:self.pixelx - self.cropx,
                       self.cropy:self.pixely - self.cropy]
        reconstruct_inten = torch.abs(reconstructr) ** 2 + torch.abs(reconstructi) ** 2

        return reconstructr, reconstructi, reconstruct_inten  # / torch.max(reconstruct)


class Fresnel(nn.Module):
    # change batchsize to 1
    def __init__(self):
        super().__init__()

        self.pitch = 0.008  # mm
        self.wavelength = 0.000532  # mm
        self.pixelx = 1080
        self.pixely = 1920

    def forward(self, holo, distance):  # holo[4,1,2160,3840] #distance[4,1]
        batchsize = distance.shape[0]
        distance = distance.unsqueeze(2).unsqueeze(3)  ##[4,1,1,1]
        scale = self.wavelength * distance / (self.pitch) ** 2
        padx = int((scale - self.pixelx + 1) / 2)
        pady = int((scale - self.pixely + 1) / 2)
        pad = nn.ZeroPad2d((pady, pady, padx, padx)).cuda()

        x = torch.linspace(-1 / 2 * (self.pixelx + 2 * padx) * self.pitch,
                           1 / 2 * (self.pixelx + 2 * padx) * self.pitch,
                           self.pixelx + 2 * padx).cuda()
        y = torch.linspace(-1 / 2 * (self.pixely + 2 * pady) * self.pitch,
                           1 / 2 * (self.pixely + 2 * pady) * self.pitch,
                           self.pixely + 2 * pady).cuda()

        X, Y = torch.meshgrid(x, y)

        X = X.unsqueeze(0).unsqueeze(0).repeat(batchsize, 1, 1, 1)
        Y = Y.unsqueeze(0).unsqueeze(0).repeat(batchsize, 1, 1, 1)

        circle = torch.exp(1j * torch.pi * (X ** 2 + Y ** 2) / (self.wavelength * distance))
        holo = torch.complex(torch.cos(holo), torch.sin(holo))
        holo = pad(holo)

        reconstruct = fft.fftshift(fft.fft2(fft.fftshift(holo * circle, dim=(-2, -1)), dim=(-2, -1)),
                                   dim=(-2, -1))
        reconstruct = reconstruct[:, :, padx:padx + self.pixelx,
                        pady:pady + self.pixely]

        reconstruct = torch.abs(reconstruct) ** 2

        return reconstruct / torch.max(reconstruct), padx, pady
