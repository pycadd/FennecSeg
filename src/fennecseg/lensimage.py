"""FennecLens image member: X-ray-like projections of the CT and a small ConvNeXt-Tiny that reads them.

Same computation as in training (FennecSeg-dev fenneclens/image/make_projections.py and train_image.py):
- attenuation from the HU definition, mu = 0.019 / mm * (1 + HU / 1000), HU clipped to -1024..3071, mu >= 0;
- everything outside the patient set to 0 (largest connected piece above -500 HU at 3 mm, holes filled per slice,
  grown by one voxel), so the scanner table plays no part;
- parallel ray sums (Siddon) on the RAS 1.5 mm volume: front view (rays front to back) and side view (rays across),
  rows from head to feet, stored as in training (rounded to 1/2000);
- both views brought to 2.5 mm per pixel and centred on a 768 x 512 canvas, front | side side by side; channel 1 is
  the projections / 8, channel 2 marks the pixels inside the scanned volume (1) versus canvas padding (0).
The network (ConvNeXt-Tiny, 2 input channels, 4 outputs) is written out here in plain PyTorch and loads its weights
from safetensors, so no extra package and no pickle are needed. Outputs: age (years), weight (kg), height (cm) from
the standardised outputs and the training means / spreads in the package, and P(male).
"""
import json
from pathlib import Path

import numpy as np

VOXEL_MM = 1.5
MU_WATER = 0.019
QUANT = 2000.0


def _patient_mask(hu):
    from scipy import ndimage
    coarse = hu[::2, ::2, ::2] > -500
    lab, n = ndimage.label(coarse)
    if n == 0:
        return np.ones(hu.shape, bool)
    biggest = 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    m = ndimage.binary_closing(lab == biggest)
    for k in range(m.shape[2]):
        m[:, :, k] = ndimage.binary_fill_holes(m[:, :, k])
    m = ndimage.binary_dilation(m)
    full = m.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    return full[: hu.shape[0], : hu.shape[1], : hu.shape[2]]


def projections(hu):
    """hu: RAS volume at 1.5 mm (as from estimate.resample_15). Returns front (z, x) and side (z, y) path integrals."""
    hu = np.asarray(hu, np.float32)
    mu = np.maximum(MU_WATER * (1.0 + np.clip(hu, -1024.0, 3071.0) / 1000.0), 0.0).astype(np.float32)
    mu *= _patient_mask(hu)
    front = np.flip(mu.sum(axis=1).T, 0) * VOXEL_MM
    side = np.flip(mu.sum(axis=0).T, 0) * VOXEL_MM
    q = lambda a: np.clip(np.round(a * QUANT), 0, 65535).astype(np.uint16).astype(np.float32) / QUANT  # noqa: E731
    return q(np.ascontiguousarray(front)), q(np.ascontiguousarray(side))


def _rescale(img, f):
    import torch
    import torch.nn.functional as F
    if abs(f - 1) < 1e-6:
        return img
    t = torch.from_numpy(np.ascontiguousarray(img))[None, None]
    size = (max(1, int(round(img.shape[0] * f))), max(1, int(round(img.shape[1] * f))))
    return F.interpolate(t, size=size, mode="area" if f < 1 else "bilinear")[0, 0].numpy()


def _place(img, H, W):
    out, cov = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    h, w = img.shape
    oy, ox = (H - h) // 2, (W - w) // 2
    y0, x0, y1, x1 = max(0, oy), max(0, ox), min(H, oy + h), min(W, ox + w)
    if y1 > y0 and x1 > x0:
        out[y0:y1, x0:x1] = img[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        cov[y0:y1, x0:x1] = 1
    return out, cov


def canvas(front, side, H=768, W=512, mm_per_px=2.5):
    f = VOXEL_MM / mm_per_px
    a, ca = _place(_rescale(front.astype(np.float32), f), H, W // 2)
    b, cb = _place(_rescale(side.astype(np.float32), f), H, W - W // 2)
    return np.stack([np.concatenate([a, b], 1) / 8.0, np.concatenate([ca, cb], 1)]).astype(np.float32)


def _convnext_tiny(in_chans=2, n_out=4):
    import torch
    from torch import nn

    class LN2d(nn.LayerNorm):  # LayerNorm over channels of an NCHW tensor
        def forward(self, x):
            return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.conv_dw = nn.Conv2d(d, d, 7, padding=3, groups=d)
            self.norm = nn.LayerNorm(d, eps=1e-6)
            self.mlp = nn.Module()
            self.mlp.fc1, self.mlp.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
            self.gamma = nn.Parameter(torch.ones(d))

        def forward(self, x):
            y = self.conv_dw(x).permute(0, 2, 3, 1)
            y = self.mlp.fc2(nn.functional.gelu(self.mlp.fc1(self.norm(y))))
            return x + (y * self.gamma).permute(0, 3, 1, 2)

    class Stage(nn.Module):
        def __init__(self, i, o, depth, down):
            super().__init__()
            self.downsample = nn.Sequential(LN2d(i, eps=1e-6), nn.Conv2d(i, o, 2, 2)) if down else nn.Identity()
            self.blocks = nn.Sequential(*[Block(o) for _ in range(depth)])

        def forward(self, x):
            return self.blocks(self.downsample(x))

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            dims, depths = (96, 192, 384, 768), (3, 3, 9, 3)
            self.stem = nn.Sequential(nn.Conv2d(in_chans, dims[0], 4, 4), LN2d(dims[0], eps=1e-6))
            self.stages = nn.Sequential(*[Stage(dims[max(i - 1, 0)], dims[i], depths[i], i > 0) for i in range(4)])
            self.head = nn.Module()
            self.head.norm = LN2d(dims[-1], eps=1e-6)

        def forward(self, x):
            x = self.stages(self.stem(x))
            return self.head.norm(x.mean((2, 3), keepdim=True)).flatten(1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, self.head = Backbone(), nn.Linear(768, n_out)

        def forward(self, x):
            return self.head(self.backbone(x))

    return Net()


class ImageMember:
    """image.safetensors + image.json (canvas, output means and spreads) of a lens package."""

    def __init__(self, folder, device="cpu"):
        import torch
        from safetensors.torch import load_file
        folder = Path(folder)
        self.cfg = json.loads((folder / "image.json").read_text())
        self.net = _convnext_tiny(self.cfg.get("in_chans", 2), 4)
        sd = {k: v.float() for k, v in load_file(str(folder / "image.safetensors")).items()}
        self.net.load_state_dict(sd)
        self.net.eval().to(device)
        self.device, self.torch = device, torch

    def predict_canvas(self, x):
        with self.torch.inference_mode():
            o = self.net(self.torch.from_numpy(x[None]).to(self.device)).float().cpu().numpy()[0]
        st = self.cfg["stats"]
        return {"age": float(o[0] * st["age"][1] + st["age"][0]),
                "weight_kg": float(o[1] * st["weight_kg"][1] + st["weight_kg"][0]),
                "height_cm": float(o[2] * st["height_m"][1] + st["height_m"][0]),
                "p_male": float(1.0 / (1.0 + np.exp(-o[3])))}

    def predict(self, hu):
        c = self.cfg
        front, side = projections(hu)
        return self.predict_canvas(canvas(front, side, c["canvas"][0], c["canvas"][1], c["mm_per_px"]))
