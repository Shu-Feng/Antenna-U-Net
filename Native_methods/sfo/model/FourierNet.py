import torch
from torch import nn
import torch.fft as fft
import math

from propagation import ASM_split
import torch.nn.functional as F

class Flex_FourierNet(nn.Module):
    """Propagate to the center distance, then predict a phase at the requested depth."""

    def __init__(self, wl, center_distance, pitch=3.74e-3,
                 n_embed=528, kernel_dim=528, resolution=(2160, 3840)):
        super().__init__()
        self.prop = ASM_split(wavelength=wl, res=resolution, roi=resolution, pitch=pitch)
        self.phase_generator = flex_phase_generator(input_dim=2, center=center_distance,
                                                    wl=wl, pitch=pitch,
                                                    n_embed=n_embed, kernel_dim=kernel_dim,
                                                    init_h=resolution[0], init_w=resolution[1])
        self.center = center_distance
    def forward(self, x, distance):
        amp0 = torch.sqrt(x)
        center_distance = torch.ones_like(distance) * self.center
        ampr, ampi, _ = self.prop(amp0, torch.zeros_like(amp0), center_distance)
        input = torch.cat([ampr, ampi], dim=1)
        holo = self.phase_generator(input, distance)
        return holo


class FourierNet(nn.Module):
    """
    固定距离的FourierNet，与上同
    """
    def __init__(self, wl):
        super().__init__()
        self.prop = ASM_split(wavelength=wl, res=(2160, 3840),
                              roi=(2160, 3840), pitch=3.74e-3)  #required_grad = False
        self.phase_generator = phase_generator(input_dim=2)
    def forward(self, x, distance):
        amp0 = torch.sqrt(x)   #amplitude
        ampr, ampi, _ = self.prop(amp0, torch.zeros_like(amp0), distance)
        input = torch.cat([ampr, ampi], dim=1)
        holo = self.phase_generator(input)
        return holo


class phase_generator(nn.Module):
    def __init__(self, input_dim, dim=4, init_h=2160, init_w=3840):
        super().__init__()
        self.inc = nn.Conv2d(input_dim, dim, kernel_size=3, stride=1, padding=1)
        # 下采样部分，SF1d, SF2d, SF3d分别是三个下采样阶段的空间频率模块
        self.SF1d = SF(dim, dim * 2, init_h, init_w)
        self.SF2d = SF(dim * 2, dim * 4, init_h // 2, init_w//2)
        self.SF3d = SF(dim * 4, dim * 8, init_h // 4, init_w//4)

        self.down1 = nn.Conv2d(dim * 2, dim * 2, kernel_size=4, stride=2, padding=1)
        self.down2 = nn.Conv2d(dim * 4, dim * 4, kernel_size=4, stride=2, padding=1)
        self.down3 = nn.Conv2d(dim * 8, dim * 8, kernel_size=4, stride=2, padding=1)

        self.bottleneck = nn.Conv2d(dim*8, dim*8, 3, 1, 1)
        self.up3 = nn.ConvTranspose2d(dim * 8, dim * 4, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(dim * 4, dim * 2, kernel_size=2, stride=2)
        self.up1 = nn.ConvTranspose2d(dim * 2, dim * 1, kernel_size=2, stride=2)

        # 上采样阶段的SF
        self.SF3u = SF(dim * 8, dim * 4, init_h // 4, init_w//4)
        self.SF2u = SF(dim * 4, dim * 2, init_h // 2, init_w//2)
        self.SF1u = SF(dim * 2, dim, init_h, init_w)

        # 输出，这段为什么不一样呢
        self.Out = nn.Sequential(
            nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim//2, 1, kernel_size=1, stride=1),
            nn.Hardtanh(0, 2*math.pi)
        )


    def forward(self, x):
        x0 = self.inc(x)

        x1 = self.SF1d(x0)
        x1 = self.down1(x1)

        x2 = self.SF2d(x1)
        x2 = self.down2(x2)

        x3 = self.SF3d(x2)
        x3 = self.down3(x3)

        x = self.bottleneck(x3)

        x = self.up3(x)
        x = self.SF3u(torch.cat([x, x2], dim=1))

        x = self.up2(x)
        x = self.SF2u(torch.cat([x, x1], dim=1))

        x = self.up1(x)
        x = self.SF1u(torch.cat([x, x0], dim=1))

        phase = self.Out(x)-math.pi

        return phase


class flex_phase_generator(nn.Module):
    """
    可以处理可变距离，其他同上
    """
            # 增加了center、wl、pitch参数
    def __init__(self, input_dim, center, wl, pitch, dim=4, init_h=2160, init_w=3840,
                 n_embed=528, kernel_dim=528):
        super().__init__()
        self.inc = nn.Conv2d(input_dim, dim, kernel_size=3, stride=1, padding=1)
        self.SF1d = Flex_SF(dim, dim * 2, init_h, init_w)
        self.SF2d = Flex_SF(dim * 2, dim * 4, init_h // 2, init_w // 2)
        self.SF3d = Flex_SF(dim * 4, dim * 8, init_h // 4, init_w // 4)

        self.down1 = nn.Conv2d(dim * 2, dim * 2, kernel_size=4, stride=2, padding=1)
        self.down2 = nn.Conv2d(dim * 4, dim * 4, kernel_size=4, stride=2, padding=1)
        self.down3 = nn.Conv2d(dim * 8, dim * 8, kernel_size=4, stride=2, padding=1)

        self.bottleneck = nn.Conv2d(dim*8, dim*8, 3, 1, 1)
        self.up3 = nn.ConvTranspose2d(dim * 8, dim * 4, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(dim * 4, dim * 2, kernel_size=2, stride=2)
        self.up1 = nn.ConvTranspose2d(dim * 2, dim * 1, kernel_size=2, stride=2)

        self.SF3u = Flex_SF(dim * 8, dim * 4, init_h // 4, init_w // 4)
        self.SF2u = Flex_SF(dim * 4, dim * 2, init_h // 2, init_w // 2)
        self.SF1u = Flex_SF(dim * 2, dim, init_h, init_w)

        self.Out = nn.Sequential(
            nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim//2, 1, kernel_size=1, stride=1),
            nn.Hardtanh(0, 2*math.pi)
        )

        self.center = center            # 增加的中心距离参数
        # 距离编码，定义在后面，输入与中心距离的插值，输出是6个卷积核参数，分别对应下采样阶段的三个SF和上采样阶段的三个SF
        self.distance_encoder = Distance_kernel(channel=dim, wl=wl, pitch=pitch,
                                                n_embed=n_embed, kernel_dim=kernel_dim)


    def forward(self, x0, distance):

        dist_norm = distance-self.center
        c1, c2, c3, c11, c22, c33 = self.distance_encoder(dist_norm)
        x0 = self.inc(x0)

        x = self.SF1d(x0, c1)
        x1s = self.down1(x)

        x = self.SF2d(x1s, c2)
        x2s = self.down2(x)

        x = self.SF3d(x2s, c3)
        x = self.down3(x)

        x = self.bottleneck(x)

        x = self.up3(x)
        x = self.SF3u(torch.cat([x, x2s], dim=1), c33)

        x = self.up2(x)
        x = self.SF2u(torch.cat([x, x1s], dim=1), c22)

        x = self.up1(x)
        x = self.SF1u(torch.cat([x, x0], dim=1), c11)

        phase = self.Out(x)-math.pi

        return phase

class SF(nn.Module):
    """
       空间-频域(Spatial-Frequency)模块
       结合空间域卷积和频域滤波的特征提取模块
    """
    def __init__(self,
                 in_channels, out_channels,
                 filter_h, filter_w):
        """
             初始化SF模块
                 in_channels: 输入通道数
                 out_channels: 输出通道数
                 filter_h: 滤波器高度
                 filter_w: 滤波器宽度
        """
        super().__init__()

        self.iniF = nn.Conv2d(in_channels, out_channels//4, kernel_size=3,
                      stride=1, padding=1)

        # 频域滤波器，直接在频域乘以一个可学习的复数权重，权重的尺寸为 (out_channels//4, filter_h, filter_w)，
        self.F = Fourier_filter(out_channels//4, filter_h, filter_w)

        # 空间域卷积，包含两层卷积，每层卷积后面跟着BatchNorm和ReLU激活函数，输出通道数为out_channels//2
        self.S = nn.Sequential(
            nn.Conv2d(in_channels, out_channels//2, kernel_size=3, dilation=1,
                      stride=1, padding=1),
            nn.BatchNorm2d(out_channels//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels//2, out_channels//2, kernel_size=3, dilation=1,
                      stride=1, padding=1),
            nn.BatchNorm2d(out_channels//2),
            nn.ReLU(inplace=True),
        )
        # 输出卷积
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, dilation=1,
                      stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        xf0 = self.iniF(x)
        xf = self.F(xf0)
        xs = self.S(x)
        x = torch.cat([xs, xf], dim=1)  # 将空域和频域的特征拼接
        return self.conv(x)

class Flex_SF(nn.Module):
    # 可变距离，其他同上
    def __init__(self,
                 in_channels, out_channels,
                 filter_h, filter_w):
        super().__init__()

        self.iniF = nn.Conv2d(in_channels, out_channels//4, kernel_size=3,
                      stride=1, padding=1)

        self.F = Flex_Fourier_filter(out_channels//4, filter_h, filter_w)
        # out_channels//4 --> out_channels//2

        self.S = nn.Sequential(
            nn.Conv2d(in_channels, out_channels//2, kernel_size=3, dilation=1,
                      stride=1, padding=1),
            nn.BatchNorm2d(out_channels//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels//2, out_channels//2, kernel_size=3, dilation=1,
                      stride=1, padding=1),
            nn.BatchNorm2d(out_channels//2),
            nn.ReLU(inplace=True),
        )

        self.conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, dilation=1,
                      stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, c):
        xf0 = self.iniF(x)
        xf = self.F(xf0, c)
        xs = self.S(x)
        x = torch.cat([xs, xf], dim=1)
        return self.conv(x)

class Fourier_filter(nn.Module):
    def __init__(self, F_dim, filter_h, filter_w):
        super().__init__()
        self.scale = 1/(F_dim)  # 缩放因子
        # 复数权重，尺寸为 (F_dim, filter_h, filter_w)，最后一个维度2表示实部和虚部，初始化为随机值乘以缩放因子
        self.complex_weight = nn.Parameter(torch.randn(F_dim, filter_h, filter_w, 2, dtype=torch.float32)*self.scale)

    def forward(self, x):
        batch, channel, a, b = x.shape
        x = fft.fft2(x, dim=(2, 3), norm='ortho')
        # print(x.shape)
        weight = self.complex_weight
        # print(weight.shape)
        # 如果滤波器大小与输入不匹配，则进行插值
        if not weight.shape[1:3] == x.shape[2:4]:
            weight = F.interpolate(weight.permute(3, 0, 1, 2), size=x.shape[2:4],
                                   mode='bilinear', align_corners=True).permute(1, 2, 3, 0)
        weight = torch.view_as_complex(weight.contiguous()) # 将权重转换为复数形式，实部和虚部分别对应最后一个维度的两个通道

        x = x * weight
        x = fft.ifft2(x, dim=(2, 3), norm='ortho')
        y = torch.cat([x.real, x.imag], dim=1)  # 实部虚部拼接输出
        return y

class Flex_Fourier_filter(nn.Module):
    # 可变距离，其他同上
    def __init__(self, F_dim, filter_h, filter_w):
        super().__init__()
        self.scale = 1/(F_dim)
        self.weight = nn.Parameter(torch.randn(F_dim, filter_h, filter_w, 2, dtype=torch.float32)*self.scale)

    def forward(self, x, c):
        batch, channel, a, b = x.shape
        assert c.shape[1] == channel*2
        x = fft.fft2(x, dim=(2, 3), norm='ortho')
        # print(x.shape)
        weight = self.weight
        # print(weight.shape)
        if not weight.shape[1:3] == x.shape[2:4]:
            weight = F.interpolate(weight.permute(3, 0, 1, 2), size=x.shape[2:4],
                                   mode='bilinear', align_corners=True).permute(1, 2, 3, 0)
        if not c.shape[2:4] == x.shape[2:4]:
            c = F.interpolate(c, size=x.shape[2:4],
                            mode='bilinear', align_corners=True)
        weight = torch.view_as_complex(weight.contiguous()) # complex weight
        c1r, c1i = torch.chunk(c, chunks=2, dim=1)
        c_complex = torch.view_as_complex(torch.stack([c1r, c1i], dim=4))
        x = x * weight * fft.ifftshift(c_complex, dim=(-2, -1))
        x = fft.ifft2(x, dim=(2, 3), norm='ortho')
        y = torch.cat([x.real, x.imag], dim=1)
        return y

# 输入是与中心距离的差值
class Distance_kernel(nn.Module): # Generate Spatial Representation of distance kernel
    def __init__(self, channel, wl, pitch, n_embed, kernel_dim):
        super().__init__()
        self.wl = wl
        self.pitch = pitch
        self.F_embed = n_embed//2
        self.channel = channel
        self.kernel_dim = kernel_dim
        # 距离嵌入转换为中间维度       #用于上采样的SF
        self.net1 = nn.Sequential(
            nn.Linear(n_embed, 512),
            nn.LayerNorm(512),
            nn.Tanh(),
            nn.Linear(512, channel*kernel_dim//2*3),
            nn.LayerNorm(channel*kernel_dim//2*3),
            nn.Tanh())

        # 第二层，将中间维度转换为最终的卷积核参数，输出维度为channel*kernel_dim*3，用于下采样的SF
        self.net2 = nn.Sequential(
            nn.Linear(channel*kernel_dim//2*3, channel*kernel_dim*3),
            nn.LayerNorm(channel*kernel_dim*3),
            nn.Tanh()
        )


    def forward(self, x):
        """
            前向传播
                x: 距离信息，形状为[batch, 1]
            Returns:
                c1, c2, c3: 用于下采样路径的距离核
                c11, c22, c33: 用于上采样路径的距离核
        """
        # 将距离信息嵌入到高维空间，得到一个形状为[batch, F_embed]的嵌入向量，这个嵌入向量包含了距离信息在不同频率下的编码
        # 距离信息是与中心距离的差值
        distance = embed(x, self.F_embed, self.wl, self.pitch) #(batchsize, F_embed)

        kv = self.net1(distance)
        kv1, kv2, kv3 = torch.chunk(kv, 3, dim=1)

        # 对(net1)kv1, kv2, kv3进行循环填充，得到c11, c22, c33，这些是用于上采样路径的距离核，形状为[batch, channel*kernel_dim//2, kernel_dim, kernel_dim]
        c11 = circular_padding(kv1, channel=self.channel//4)
        c22 = circular_padding(kv2, channel=self.channel//4*2)
        c33 = circular_padding(kv3, channel=self.channel//4*4)

        kv = self.net2(kv)
        kv1, kv2, kv3 = torch.chunk(kv, 3, dim=1)

        # 对(net2)kv1, kv2, kv3进行循环填充，得到c1, c2, c3，这些是用于下采样路径的距离核，形状为[batch, channel*kernel_dim, kernel_dim, kernel_dim]
        c1 = circular_padding(kv1, channel=self.channel//2)
        c2 = circular_padding(kv2, channel=self.channel//2 * 2)
        c3 = circular_padding(kv3, channel=self.channel//2 * 4)

        return c1, c2, c3, c11, c22, c33

# 这一段主要是干嘛？什么叫“将距离信息嵌入到高维空间”？
# 将距离z展开成不同频率的正弦和余弦函数的组合，这样就可以在高维空间中表示距离信息，
# 输入是与中心距离的差值，输出是嵌入后的距离信息，形状为[batch, 2*N_freqs]
def embed(distance, N_freqs, wv, pitch):
    """
    将距离信息嵌入到高维空间
    使用正弦和余弦函数将距离信息编码到不同频率
    Args:
        distance: 距离信息，形状为[batch, 1]
        N_freqs: 频率数量
        wv: 波长(nm)
        pitch: 像素间距(mm)
    Returns:
        distance_scaled: 嵌入后的距离信息，形状为[batch, 2*N_freqs]
    """
    # distance: [batchsize,1]
    # N_freqs: int
    assert distance.shape[-1] == 1  # 确保输入的距离信息是单通道的
    wavelength = wv*1e-6
    batchsize = distance.shape[0]
    # 根据波长和像素间距计算最小和最大频率，确保频率范围适合当前的光学系统
    min_fre = 2*torch.pi/wavelength * (1-2*(wavelength/pitch/2)**2)**(1/2)  # 这是咋么算的？
    max_fre = 2*torch.pi/wavelength
    # 生成频率带，使用线性间隔的频率带覆盖从最小频率到最大频率的范围，确保频率带适合当前的光学系统
    # freq_bands = 2 ** torch.linspace(0, N_freqs-1, steps=N_freqs).to(distance.device)
    freq_bands = (max_fre-min_fre)/N_freqs*torch.linspace(1, N_freqs, steps=N_freqs).to(distance.device)+min_fre
    # 将距离信息乘以频率带，得到不同频率下的距离编码，然后使用正弦和余弦函数将编码转换为高维空间中的表示，最后将实部和虚部拼接在一起作为最终的嵌入结果
    distance_scaled = distance*freq_bands.repeat(batchsize, 1)
    distance_scaled = torch.cat((torch.cos(distance_scaled), torch.sin(distance_scaled)), dim=-1)
    # 因为拼接在一起，所以维度是两倍
    return distance_scaled

def circular_padding(x, channel):
    """
    将一维距离核转换为二维圆形核
    Args:
        x: 一维距离核，形状为[batch, kernel_dim]
        channel: 通道数
    Returns:
        circle: 二维圆形核，形状为[batch, channel*2, size, size]
    """
    batch, kernel_dim = x.shape
    # length是圆形核的半径，计算方法是将kernel_dim除以channel*2，因为每个通道对应一个长度为kernel_dim//(channel*2)的一维距离核
    # 为什么length这么算呢？
    length = kernel_dim//(channel*2)    # channel*2表示？

    # 将一维距离核x重塑为二维圆形核的形式，首先将x重塑为[batch, channel*2, length]，然后在最后两个维度上添加两个新的维度，使其成为[batch, channel*2, length, 1, 1]，这样就可以方便地进行后续的操作
    # 这是为什么？
    components = torch.reshape(x, (batch, channel*2, length))
    x_axis = y_axis = torch.linspace(-length, length, 2*length, device=x.device)
    x_axis, y_axis = torch.meshgrid(x_axis, y_axis)
    # 距离中心的距离
    dis_axis = torch.sqrt(x_axis**2 + y_axis**2)
    interval = torch.max(dis_axis)/length   # 计算距离轴的间隔，确保距离轴覆盖从0到最大距离的范围，并且每个长度单位对应一个间隔
    dis_index = dis_axis//(interval+1e-4)   # 计算距离轴上的索引，将距离轴上的每个点映射到对应的长度单位上，得到一个索引矩阵，其中每个元素表示该位置对应的长度单位索引

    # Index the radial bins directly instead of broadcasting a one-hot mask.
    dis_index = dis_index.long()
    circle = components[:, :, dis_index]
    return circle

