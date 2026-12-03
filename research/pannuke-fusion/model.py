"""Bridge the pinned YOLOv13 block into the unfused YOLOE segmentation head."""
import importlib
import sys
from copy import copy
from pathlib import Path
from types import ModuleType

import torch
from torch import nn
from torch.nn import functional as F
import ultralytics
from ultralytics import YOLOE
from ultralytics.utils import DEFAULT_CFG

from prepare import ROOT, file_hash

LAB = ROOT.parents[1]
E = LAB / "projects/yoloe"
V13 = LAB / "projects/yolov13/third_party/yolov13/ultralytics/nn/modules"
WEIGHTS = E / "weights/yoloe-v8s-seg.pt"
SIZE = 384


def open_model():
    if not ultralytics.__file__ or not (E / "third_party/yoloe") in Path(ultralytics.__file__).resolve().parents:
        raise RuntimeError("Activate the pinned YOLOE environment")
    if WEIGHTS.stat().st_size != 31135890 or file_hash(WEIGHTS) != "ac2b90ed23011495a3e86d89caeb3432a15129cac8d849ba121293c8fc1e0536":
        raise ValueError("The open YOLOE checkpoint does not match the project manifest")
    model = YOLOE(str(WEIGHTS)).model.float().cuda().eval().requires_grad_(False)
    model.args = copy(DEFAULT_CFG)
    model.args.overlap_mask = False
    model.args.load_vp = False
    head = model.model[-1]
    assert not head.is_fused
    head.nc = 1
    for branch in [head.cv2, head.cv3, head.cv4, head.cv5, head.proto]:
        branch.requires_grad_(True)
    return model


def blocks():
    # Both repositories call their package ultralytics. Resolve v13 relative imports
    # under a private namespace while the checkpoint keeps the YOLOE class names.
    name = "pannuke_yolov13_modules"
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(V13)]
        sys.modules[name] = package
    return importlib.import_module(f"{name}.block")


def parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class LocalContext(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.align = blocks().FuseModule(width, channel_adjust=False)
        self.conv = nn.Sequential(nn.Conv2d(width, hidden, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(hidden, width, 1))

    def forward(self, levels):
        return self.conv(self.align(levels))


class Fusion(nn.Module):
    def __init__(self, arm, channels, width=32):
        super().__init__()
        self.reduce = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.expand = nn.ModuleList(nn.Conv2d(width, c, 1) for c in channels)
        self.gates = nn.Parameter(torch.zeros(len(channels)))
        core = blocks().HyperACE(width, width, channel_adjust=False)
        if arm == "hyperace":
            self.context = core
        elif arm == "conv":
            # Each additional hidden channel adds 9*w + 1 + w parameters.
            initial = LocalContext(width, 1)
            hidden = 1 + round((parameters(core) - parameters(initial)) / (10 * width + 1))
            self.context = LocalContext(width, hidden)
            assert abs(parameters(self.context) / parameters(core) - 1) < 0.1
        else:
            raise ValueError(arm)

    def forward(self, features):
        context = self.context([proj(x) for proj, x in zip(self.reduce, features)])
        return [x + gate * proj(F.interpolate(context, size=x.shape[-2:], mode="nearest"))
                for x, gate, proj in zip(features, self.gates, self.expand)]


def adapter(arm, model, enable_film=False):
    if arm == "head":
        class Identity(nn.Module):
            def forward(self, x, prompts=None):
                return x
        return Identity().cuda()
    from promptfusion import PromptFusion
    channels = [layer[0].conv.in_channels for layer in model.model[-1].savpe.cv1]
    return PromptFusion(arm, channels, enable_film=enable_film).cuda().eval()


@torch.no_grad()
def pyramid(model, x):
    saved = []
    for layer in model.model:
        if layer.f != -1:
            x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
        if layer is model.model[-1]:
            return x
        x = layer(x)
        saved.append(x if layer.i in model.save else None)
    raise RuntimeError("Missing segmentation head")
