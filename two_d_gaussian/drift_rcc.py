"""Drop-in alternative to BioMedCloud's drift_correcting(): redundant cross-correlation (RCC,
Wang et al., Opt. Express 22:15982, 2014) with FFTs. Same inputs/outputs: a list of per-segment (n_i, 2)
localization arrays in camera pixels, returns (cumulative drifts (B, 2), corrected concatenated localizations).
Cost: B forward FFTs + one inverse FFT per pair, pairs are independent (thread-parallel via scipy.fft workers).
"""
import itertools
import numpy as np
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter


def _render(loc, image_size, up, blur):
    h, w = image_size[0] * up, image_size[1] * up
    img, _, _ = np.histogram2d(loc[:, 0] * up, loc[:, 1] * up, bins=(h, w), range=((0, h), (0, w)))
    return gaussian_filter(img.astype(np.float32), blur)


def _peak_subpixel(c, r):
    """c: circular cross-correlation (fftshifted); search within +-r of centre; parabolic refinement."""
    h, w = c.shape; cy, cx = h // 2, w // 2
    win = c[cy - r:cy + r + 1, cx - r:cx + r + 1]
    i, j = np.unravel_index(np.argmax(win), win.shape)
    i = min(max(i, 1), win.shape[0] - 2); j = min(max(j, 1), win.shape[1] - 2)
    def par(a, b, c_):
        d = a - 2 * b + c_
        return 0.0 if d == 0 else 0.5 * (a - c_) / d
    di = par(win[i - 1, j], win[i, j], win[i + 1, j]); dj = par(win[i, j - 1], win[i, j], win[i, j + 1])
    return np.array([i - r + di, j - r + dj])


def drift_correcting_rcc(localizations, image_size, up=4, blur=1.0, max_shift_px=5.0,
                         max_pair_distance=None, workers=-1, rmax_px=None):
    B = len(localizations)
    imgs = [_render(np.asarray(l), image_size, up, blur) for l in localizations]
    F = [sfft.rfft2(im, workers=workers) for im in imgs]
    pairs = list(itertools.combinations(range(B), 2))
    if max_pair_distance is not None:
        pairs = [(i, j) for i, j in pairs if j - i <= max_pair_distance]
    r = int(np.ceil(max_shift_px * up))
    shifts = np.empty((len(pairs), 2))
    for k, (i, j) in enumerate(pairs):
        c = sfft.irfft2(np.conj(F[i]) * F[j], s=imgs[0].shape, workers=workers)
        shifts[k] = _peak_subpixel(sfft.fftshift(c), r) / up      # ~ d_j - d_i
    A = np.zeros((len(pairs), B - 1))
    for k, (a, b) in enumerate(pairs):
        A[k, b - 1] += 1
        if a > 0:
            A[k, a - 1] -= 1
    x = np.linalg.lstsq(A, shifts, rcond=None)[0]
    if rmax_px is not None:  # RCC outlier rejection: drop pairs with large residual, re-solve
        res = np.linalg.norm(A @ x - shifts, axis=1); keep = res <= rmax_px
        if keep.sum() >= B - 1:
            x = np.linalg.lstsq(A[keep], shifts[keep], rcond=None)[0]
    drift = np.vstack([np.zeros((1, 2)), x])
    corrected = np.concatenate([np.asarray(l) - d for l, d in zip(localizations, drift)])
    return drift, corrected
