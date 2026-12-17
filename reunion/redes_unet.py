"""DenoiseResUNet, AtomNAFNet y su receta basica. Solo se importa."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.shortcut(x))


class DenoiseResUNet(nn.Module):
    def __init__(self, base_ch=32):
        super().__init__()
        self.enc1 = ResBlock(1, base_ch)
        self.enc2 = ResBlock(base_ch, base_ch * 2)
        self.enc3 = ResBlock(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ResBlock(base_ch * 4, base_ch * 8)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ResBlock(base_ch * 8, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ResBlock(base_ch * 4, base_ch * 2)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ResBlock(base_ch * 2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[-2:]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        e1 = self.enc1(x_pad)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        noise_pred = self.out_conv(d1)[..., :h, :w]
        return x - noise_pred


def restoration_loss(pred, target, eps=1e-3):
    # Charbonnier (smooth L1) + spatial gradient loss to keep atom peaks sharp
    charbonnier = torch.sqrt((pred - target) ** 2 + eps ** 2).mean()
    grad_x = torch.abs((pred[:, :, :, 1:] - pred[:, :, :, :-1]) - (target[:, :, :, 1:] - target[:, :, :, :-1])).mean()
    grad_y = torch.abs((pred[:, :, 1:, :] - pred[:, :, :-1, :]) - (target[:, :, 1:, :] - target[:, :, :-1, :])).mean()
    return charbonnier + 0.2 * (grad_x + grad_y)

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c, dw_expand=2, ffn_expand=2):
        super().__init__()
        dw_ch = c * dw_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_ch // 2, dw_ch // 2, kernel_size=1),
        )
        self.conv3 = nn.Conv2d(dw_ch // 2, c, kernel_size=1)

        ffn_ch = c * ffn_expand
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_ch, kernel_size=1)
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, kernel_size=1)

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class AtomNAFNet(nn.Module):
    def __init__(self, width=32, enc_blks=(2, 2, 4), middle_blk_num=4, dec_blks=(2, 2, 2)):
        super().__init__()
        self.intro = nn.Conv2d(1, width, kernel_size=3, padding=1)
        self.ending = nn.Conv2d(width, 1, kernel_size=3, padding=1)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        chan = width
        for num in enc_blks:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2))
            chan *= 2

        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])

        for num in dec_blks:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))

        self.padder_size = 2 ** len(enc_blks)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(inp, (0, pad_w, 0, pad_h), mode="reflect")

        x = self.intro(x)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x) + enc_skip
            x = decoder(x)

        x = self.ending(x)
        return (x + inp)[..., :h, :w]

import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.ndimage import gaussian_filter, maximum_filter
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler


def _extract_patterson_descriptors(coord_map: np.ndarray, coords: np.ndarray, patch_radius: int) -> np.ndarray:
    """
    Lee et al. (2021): Extracts translation-invariant 2D Patterson (autocorrelation)
    descriptors around each detected atomic column.
    """
    h, w = coord_map.shape
    padded = np.pad(coord_map, patch_radius, mode="constant", constant_values=0.0)
    size = 2 * patch_radius + 1

    # Circular radial mask to suppress square corner artifacts in FFT
    yy, xx = np.ogrid[-patch_radius:patch_radius + 1, -patch_radius:patch_radius + 1]
    window = (xx**2 + yy**2 <= patch_radius**2).astype(np.float32)

    descriptors = []
    for x, y in coords:
        cx, cy = int(round(x)) + patch_radius, int(round(y)) + patch_radius
        patch = padded[cy - patch_radius:cy + patch_radius + 1,
                       cx - patch_radius:cx + patch_radius + 1] * window

        # 2D Patterson function: IFFT(|FFT(patch)|^2)
        fft_patch = np.fft.fft2(patch)
        patterson = np.abs(np.fft.ifft2(np.abs(fft_patch) ** 2))
        patterson = np.fft.fftshift(patterson)  # Center zero-lag peak

        vec = patterson.ravel()
        norm = np.linalg.norm(vec) + 1e-8
        descriptors.append(vec / norm)

    return np.asarray(descriptors, dtype=np.float32)


def _render_coordinate_map(shape: tuple, coords: np.ndarray, sigma: float) -> np.ndarray:
    """Renders synthetic unit Gaussians at detected coordinates (Lee et al., 2021)."""
    canvas = np.zeros(shape, dtype=np.float32)
    h, w = shape
    for x, y in coords:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < w and 0 <= iy < h:
            canvas[iy, ix] += 1.0
    return gaussian_filter(canvas, sigma=sigma)


def audit_atom_detections(
    raw_img: np.ndarray,
    denoised_img: np.ndarray,
    coords_denoised: np.ndarray,
    coords_raw: np.ndarray | None = None,
    nu: float = 0.12,
    raw_match_radius: float = 1.5,
) -> dict:
    """
    Audits atomic column detections from a denoised STEM image against the raw image.

    Parameters
    ----------
    raw_img : 2D np.ndarray
        Original noisy STEM image (normalized or raw counts).
    denoised_img : 2D np.ndarray
        Output of your denoising model.
    coords_denoised : (N, 2) np.ndarray
        (x, y) coordinates found by your fixed atom finder on `denoised_img`.
    coords_raw : (M, 2) np.ndarray, optional
        (x, y) coordinates found by the SAME fixed atom finder on `raw_img`.
    nu : float
        Expected outlier fraction for One-Class SVM (tune between 0.05 and 0.20).
    raw_match_radius : float
        Max pixel distance to consider a denoised atom supported by a raw detection.

    Returns
    -------
    dict with:
        - 'trust_scores': (N,) higher = more reliable detection
        - 'suspected_extra_mask': (N,) bool mask of likely hallucinated/edge-artifact columns
        - 'suspected_missed_coords': (K, 2) candidate coordinates of deleted columns
        - 'missed_scores': (K,) confidence that a real atom was missed at each candidate
    """
    if len(coords_denoised) < 6:
        return {
            "trust_scores": np.ones(len(coords_denoised)),
            "suspected_extra_mask": np.zeros(len(coords_denoised), dtype=bool),
            "suspected_missed_coords": np.empty((0, 2)),
            "missed_scores": np.empty((0,)),
        }

    # 1. Estimate local lattice spacing (median nearest-neighbor distance)
    tree = cKDTree(coords_denoised)
    dists, _ = tree.query(coords_denoised, k=min(7, len(coords_denoised)))
    nn1 = dists[:, 1]
    a_lattice = float(np.median(nn1))
    patch_radius = max(6, int(round(1.6 * a_lattice)))
    atom_sigma = max(1.0, 0.22 * a_lattice)

    # 2. Lee et al. (2021): Patterson + One-Class SVM on detected lattice geometry
    coord_map = _render_coordinate_map(denoised_img.shape, coords_denoised, sigma=atom_sigma)
    descriptors = _extract_patterson_descriptors(coord_map, coords_denoised, patch_radius)
    descriptors_scaled = StandardScaler().fit_transform(descriptors)

    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=nu)
    ocsvm.fit(descriptors_scaled)
    geom_normality = ocsvm.decision_function(descriptors_scaled)  # >0 normal, <0 outlier

    # 3. Physics / Raw-Signal Consistency Check (StatSTEM-inspired SNR + shift check)
    raw_smooth = gaussian_filter(raw_img.astype(np.float32), sigma=max(0.8, 0.15 * a_lattice))
    raw_bg = np.percentile(raw_smooth, 15)
    raw_std = np.std(raw_smooth[raw_smooth <= np.percentile(raw_smooth, 50)]) + 1e-8

    h, w = raw_img.shape
    raw_z_scores = np.zeros(len(coords_denoised), dtype=np.float32)
    for i, (x, y) in enumerate(coords_denoised):
        ix = np.clip(int(round(x)), 0, w - 1)
        iy = np.clip(int(round(y)), 0, h - 1)
        raw_z_scores[i] = (raw_smooth[iy, ix] - raw_bg) / raw_std

    # Distance to nearest raw detection (penalizes hallucinated peaks & large shifts)
    if coords_raw is not None and len(coords_raw) > 0:
        raw_tree = cKDTree(coords_raw)
        raw_shift, _ = raw_tree.query(coords_denoised, k=1)
        shift_penalty = np.clip(raw_shift / raw_match_radius, 0.0, 3.0)
    else:
        shift_penalty = np.zeros(len(coords_denoised), dtype=np.float32)

    # Normalize components to comparable scales and combine into single Trust Score
    geom_z = (geom_normality - np.mean(geom_normality)) / (np.std(geom_normality) + 1e-8)
    snr_z = (raw_z_scores - np.mean(raw_z_scores)) / (np.std(raw_z_scores) + 1e-8)
    trust_scores = 0.55 * geom_z + 0.45 * snr_z - 0.35 * shift_penalty

    # Flag likely false positives (low lattice normality AND weak raw signal)
    suspected_extra_mask = (geom_normality < 0) & (raw_z_scores < np.percentile(raw_z_scores, 15))

    # 4. Missed-Atom ("Ghost" Column) Detection via Delaunay Circumcenters
    # Finds large interior triangles (lattice vacancies/deletions) with positive raw signal
    tri = Delaunay(coords_denoised)
    pts = coords_denoised[tri.simplices]  # (T, 3, 2)

    # Edge lengths of each Delaunay triangle
    e0 = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)
    e1 = np.linalg.norm(pts[:, 2] - pts[:, 1], axis=1)
    e2 = np.linalg.norm(pts[:, 0] - pts[:, 2], axis=1)
    max_edge = np.maximum(e0, np.maximum(e1, e2))
    min_edge = np.minimum(e0, np.minimum(e1, e2))

    # Interior holes have an elongated edge (~1.5x to 2.3x lattice constant) without spanning vacuum
    hole_mask = (max_edge > 1.45 * a_lattice) & (max_edge < 2.35 * a_lattice) & (min_edge > 0.7 * a_lattice)

    candidate_coords = []
    candidate_scores = []
    for simplex in pts[hole_mask]:
        # Midpoint of the longest edge is the expected missing lattice site
        edges = [(simplex[0], simplex[1], np.linalg.norm(simplex[1] - simplex[0])),
                 (simplex[1], simplex[2], np.linalg.norm(simplex[2] - simplex[1])),
                 (simplex[2], simplex[0], np.linalg.norm(simplex[0] - simplex[2]))]
        p_a, p_b, _ = max(edges, key=lambda item: item[2])
        mid = 0.5 * (p_a + p_b)

        ix, iy = int(round(mid[0])), int(round(mid[1]))
        if 2 <= ix < w - 2 and 2 <= iy < h - 2:
            # Ensure no detected atom is already near this midpoint
            d_exist, _ = tree.query(mid, k=1)
            if d_exist > 0.65 * a_lattice:
                raw_peak_z = (raw_smooth[iy - 1:iy + 2, ix - 1:ix + 2].max() - raw_bg) / raw_std
                if raw_peak_z > 1.5:  # Raw image has signal that the denoiser erased
                    candidate_coords.append(mid)
                    candidate_scores.append(float(raw_peak_z))

    # Deduplicate nearby ghost candidates
    if candidate_coords:
        candidate_coords = np.array(candidate_coords)
        candidate_scores = np.array(candidate_scores)
        keep = []
        order = np.argsort(-candidate_scores)
        for idx in order:
            if not keep or np.min(np.linalg.norm(candidate_coords[keep] - candidate_coords[idx], axis=1)) > 0.6 * a_lattice:
                keep.append(idx)
        candidate_coords = candidate_coords[keep]
        candidate_scores = candidate_scores[keep]
    else:
        candidate_coords = np.empty((0, 2))
        candidate_scores = np.empty((0,))

    return {
        "trust_scores": trust_scores,
        "suspected_extra_mask": suspected_extra_mask,
        "suspected_missed_coords": candidate_coords,
        "missed_scores": candidate_scores,
    }


def compute_error_vs_coverage(
    pred_coords: np.ndarray,
    gt_coords: np.ndarray,
    trust_scores: np.ndarray,
    match_radius: float = 2.0,
    coverages: np.ndarray = np.linspace(1.0, 0.5, 11),
) -> dict:
    """
    Computes localization RMSE and precision/recall across retained-coverage thresholds
    for your hackathon evaluation plots.
    """
    order = np.argsort(-trust_scores)  # Highest trust first
    pred_sorted = pred_coords[order]
    gt_tree = cKDTree(gt_coords)

    results = {"coverage": [], "rmse": [], "precision": [], "recall": []}
    for cov in coverages:
        k = max(1, int(round(cov * len(pred_sorted))))
        sub_pred = pred_sorted[:k]
        dists, gt_idx = gt_tree.query(sub_pred, k=1)
        matched = dists <= match_radius

        rmse = float(np.sqrt(np.mean(dists[matched] ** 2))) if np.any(matched) else np.nan
        precision = float(np.mean(matched))
        recall = float(len(np.unique(gt_idx[matched])) / len(gt_coords))

        results["coverage"].append(float(cov))
        results["rmse"].append(rmse)
        results["precision"].append(precision)
        results["recall"].append(recall)

    return results
