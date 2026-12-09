import os
from typing import Optional
import cv2
import numpy as np
import torch
import torch.nn as nn


class UNetDown(nn.Module):
    def __init__(self, in_c: int, out_c: int, normalize: bool = True, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_c, out_c, 4, stride=2, padding=1, bias=False)]
        if normalize:
            layers.append(nn.InstanceNorm2d(out_c, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class UNetUp(nn.Module):
    def __init__(self, in_c: int, out_c: int, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(out_c, affine=True),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.model(x), skip), dim=1)


class Pix2PixGenerator(nn.Module):
    """256x256 U-Net Generator with InstanceNorm2d for ONNX export parity."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3):
        super().__init__()
        self.d1 = UNetDown(in_channels, 64, normalize=False)
        self.d2 = UNetDown(64, 128)
        self.d3 = UNetDown(128, 256)
        self.d4 = UNetDown(256, 512, dropout=0.5)
        self.d5 = UNetDown(512, 512, dropout=0.5)
        self.d6 = UNetDown(512, 512, dropout=0.5)
        self.d7 = UNetDown(512, 512, dropout=0.5)
        self.d8 = UNetDown(512, 512, normalize=False, dropout=0.5)

        self.u1 = UNetUp(512, 512, dropout=0.5)
        self.u2 = UNetUp(1024, 512, dropout=0.5)
        self.u3 = UNetUp(1024, 512, dropout=0.5)
        self.u4 = UNetUp(1024, 512, dropout=0.5)
        self.u5 = UNetUp(1024, 256)
        self.u6 = UNetUp(512, 128)
        self.u7 = UNetUp(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor, return_features: bool = False):
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        d6 = self.d6(d5)
        d7 = self.d7(d6)
        d8 = self.d8(d7)

        u1 = self.u1(d8, d7)
        u2 = self.u2(u1, d6)
        u3 = self.u3(u2, d5)
        u4 = self.u4(u3, d4)
        u5 = self.u5(u4, d3)
        u6 = self.u6(u5, d2)
        u7 = self.u7(u6, d1)
        out = self.final(u7)
        if return_features:
            return out, d1
        return out


class DoodleTranslator:
    """Sketch-to-cartoon translator with optional Layer-1 CNN feature map visualization."""

    def __init__(self, weight_path: str = "weights/pix2pix_doodle.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Pix2PixGenerator().to(self.device)
        self.is_trained = False
        if os.path.exists(weight_path):
            state = torch.load(weight_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.is_trained = True
        self.model.eval()

    @torch.inference_mode()
    def translate(
        self, sketch_rgb: np.ndarray, debug_features: bool = False
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        resized = cv2.resize(sketch_rgb, (256, 256), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().to(self.device) / 127.5 - 1.0
        tensor = tensor.unsqueeze(0)

        feat_grid: Optional[np.ndarray] = None
        if debug_features:
            out, feat_d1 = self.model(tensor, return_features=True)
            maps = feat_d1[0, :16].cpu().numpy()
            rows = []
            for r in range(4):
                row_imgs = []
                for c in range(4):
                    fm = maps[r * 4 + c]
                    denom = float(fm.max() - fm.min()) + 1e-6
                    fm_u8 = ((fm - fm.min()) / denom * 255.0).astype(np.uint8)
                    row_imgs.append(cv2.applyColorMap(fm_u8, cv2.COLORMAP_VIRIDIS))
                rows.append(np.hstack(row_imgs))
            feat_grid = cv2.cvtColor(np.vstack(rows), cv2.COLOR_BGR2RGB)
        else:
            out = self.model(tensor)

        img = np.clip((out[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5, 0, 255).astype(np.uint8)
        return img, feat_grid