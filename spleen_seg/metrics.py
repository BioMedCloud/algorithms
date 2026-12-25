"""Overlap, surface distance and volume, all on the original image grid."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice(a, b):
    total = int(a.sum()) + int(b.sum())
    return 2 * int((a & b).sum()) / total if total else 1.0


def volume_ml(mask, image):
    # The determinant is right for oblique images too.
    voxel_mm3 = abs(np.linalg.det(image.affine[:3, :3]))
    return round(float(mask.sum() * voxel_mm3 / 1000), 3)


def hd95(a, b, spacing):
    """95th percentile of the pooled distances between both surfaces in mm. None if a mask is empty."""
    if not a.any() or not b.any():
        return None
    # Only the region that contains both masks matters, and it is much smaller than the image.
    points = np.argwhere(a | b)
    box = tuple(slice(lo, hi + 1) for lo, hi in zip(points.min(0), points.max(0)))
    a, b = np.pad(a[box], 1), np.pad(b[box], 1)
    surface_a, surface_b = a & ~binary_erosion(a), b & ~binary_erosion(b)
    to_b = distance_transform_edt(~surface_b, sampling=spacing)[surface_a]
    to_a = distance_transform_edt(~surface_a, sampling=spacing)[surface_b]
    return round(float(np.percentile(np.concatenate([to_b, to_a]), 95)), 4)


def summarize(rows):
    """A failed case counts as Dice 0. Cases without HD95 are counted, not hidden."""
    scored = [r for r in rows if r.get("dice") is not None]
    out = {"n_images": len(rows), "n_with_reference": len(scored),
           "n_failed": sum(r["status"] == "failed" for r in rows),
           "n_without_hd95": sum(r.get("hd95_mm") is None for r in scored),
           "dice_below_0.80": [r["case"] for r in scored if r["dice"] < 0.8]}
    for key in ("dice", "hd95_mm"):
        x = np.array([r[key] for r in scored if r.get(key) is not None], dtype=float)
        if len(x):
            out[key] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else None,
                        "median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())}
    return out
