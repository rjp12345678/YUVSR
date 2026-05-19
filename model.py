import math
from torch import nn
import torch


class ResBlock(nn.Module):
    """Residual block: Conv → PReLU → Conv with an identity skip connection.

    Keeps the channel count constant (in_channels == out_channels)
    """

    def __init__(self, in_channels, out_channels):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.prelu = nn.PReLU()  # learnable negative slope — better than ReLU for chroma residuals
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.prelu(out)
        out = self.conv2(out)
        return x + out  # identity residual: gradients flow directly to input


class YUVSR(nn.Module):
    """Lightweight YUV420 → YUV444 chroma super-resolution network.

    Architecture (all convolutions are 3x3, padding=1):
        layer1   : [U, V] (2ch, H/2xW/2) → 6ch feature map
        layer2-4 : ResBlock(6→6) — non-linear feature refinement
        layer5   : 6ch → 8ch  (provides 2 x 2²=8 sub-pixel channels)
        layer6   : PixelShuffle(x2) → 2ch @ full HxW
        output   : cat[Y, U, V] → 3ch YUV444

    The Y channel is passed through unchanged; only U/V are learned.
    """

    def __init__(self):
        super(YUVSR, self).__init__()
        # Input: concatenated half-resolution U and V channels (2 channels)
        self.layer1 = nn.Conv2d(2, 6, kernel_size=3, padding=1)
        # Residual feature refinement at half resolution
        self.layer2_4 = ResBlock(6, 6)
        # Channel expansion before sub-pixel shuffle: 6 → 8 = 2 × (scale=2)²
        self.layer5 = nn.Conv2d(6, 8, kernel_size=3, padding=1)
        # Sub-pixel convolution: rearranges (8, H/2, W/2) → (2, H, W)
        self.layer6 = nn.PixelShuffle(2)
        self._initialize_weights()

    def _initialize_weights(self):
        """He init for all conv layers except layer5.

        layer5 feeds directly into PixelShuffle; near-zero init avoids
        checkerboard artefacts at the start of training
        """
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d):
                if name == 'layer5':
                    # Near-zero init to prevent early PixelShuffle artefacts
                    nn.init.normal_(m.weight.data, mean=0.0, std=0.001)
                    nn.init.zeros_(m.bias.data)
                else:
                    # He init: variance = 2 / fan_in
                    nn.init.normal_(
                        m.weight.data,
                        mean=0.0,
                        std=math.sqrt(2 / (m.out_channels * m.weight.data[0][0].numel()))
                    )
                    nn.init.zeros_(m.bias.data)

    def forward(self, y, u, v):
        """
        Args:
            y : (B, 1, H, W)
            u : (B, 1, H/2, W/2)
            v : (B, 1, H/2, W/2)
        Returns:
            out_yuv : (B, 3, H, W)
        """
        # Stack U and V into a single 2-channel tensor
        uv = torch.cat([u, v], dim=1)          # (B, 2, H/2, W/2)

        out = self.layer1(uv)                  # (B, 6, H/2, W/2)
        out = self.layer2_4(out)               # (B, 6, H/2, W/2)
        out = self.layer5(out)                 # (B, 8, H/2, W/2)
        out = self.layer6(out)                 # (B, 2,  H,   W )

        # Split the two upsampled channels
        out_u = out[:, 0:1, :, :]             # (B, 1, H, W)
        out_v = out[:, 1:2, :, :]             # (B, 1, H, W)

        # Reconstruct full YUV444 by concatenating the unchanged Y channel
        out_yuv = torch.cat([y, out_u, out_v], dim=1)  # (B, 3, H, W)
        return out_yuv
