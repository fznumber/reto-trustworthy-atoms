"""Restormer (reduced, 3.0 M parameters) used as a denoiser: 2D image in, 2D image of the same size out."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .evidence import normalize
from .third_party.restormer_arch import Restormer

WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "m_restormer.pt"
CONFIG = dict(inp_channels=1, out_channels=1, dim=24, num_blocks=[1, 2, 2, 3], num_refinement_blocks=1)


@lru_cache(maxsize=1)
def load():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Restormer(**CONFIG)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["state"])
    return net.eval().to(device), device


def denoise(image):
    net, device = load()
    h, w = image.shape
    x = np.pad(normalize(image), ((0, -h % 16), (0, -w % 16)), mode="reflect")
    with torch.no_grad():
        y = net(torch.tensor(x, dtype=torch.float32, device=device)[None, None])[0, 0]
    return y.cpu().numpy().astype(float)[:h, :w]
