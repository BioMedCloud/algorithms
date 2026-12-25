"""Compare the spleen masks of two output folders, for example of a local run and of a run on AWS.

    python tools/compare_masks.py <reference output> <other output> <result.csv>

A case agrees if Dice is at least 0.999 and the volumes differ by at most 0.1%.
"""
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metrics import dice  # noqa: E402

MIN_DICE, MAX_VOLUME_DIFFERENCE = 0.999, 0.001


def read(path):
    image = nib.load(path)
    return np.asarray(image.dataobj) > 0, image.affine


def compare(ref_path, other_path):
    row = {"case": ref_path.name.removesuffix("_spleen.nii.gz")}
    if not other_path.exists():
        return {**row, "agrees": False, "note": "missing"}
    (a, affine_a), (b, affine_b) = read(ref_path), read(other_path)
    if a.shape != b.shape or not np.allclose(affine_a, affine_b):
        return {**row, "agrees": False, "note": "different grid"}
    difference = abs(int(a.sum()) - int(b.sum())) / max(int(a.sum()), 1)
    overlap = dice(a, b)
    return {**row, "voxels_reference": int(a.sum()), "voxels_other": int(b.sum()),
            "differing_voxels": int((a ^ b).sum()), "dice": overlap, "volume_difference": difference,
            "agrees": overlap >= MIN_DICE and difference <= MAX_VOLUME_DIFFERENCE, "note": ""}


def main():
    ref_dir, other_dir, out = map(Path, sys.argv[1:4])
    paths = sorted((ref_dir / "masks").glob("*_spleen.nii.gz"))
    extra = {p.name for p in (other_dir / "masks").glob("*_spleen.nii.gz")} - {p.name for p in paths}
    if not paths or extra:
        sys.exit(f"Reference masks: {len(paths)}. Masks only in the other folder: {sorted(extra)}")
    rows = [compare(p, other_dir / "masks" / p.name) for p in paths]
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["case", "voxels_reference", "voxels_other", "differing_voxels", "dice",
                                    "volume_difference", "agrees", "note"])
        writer.writeheader()
        writer.writerows(rows)
    compared = [r for r in rows if "dice" in r]
    print(f"{sum(r['agrees'] for r in rows)}/{len(rows)} cases agree, "
          f"{sum(r['differing_voxels'] == 0 for r in compared)} masks are identical, "
          f"{sum(r['differing_voxels'] for r in compared)} voxels differ in total, "
          f"lowest Dice {min((r['dice'] for r in compared), default=None)}, "
          f"largest volume difference {max((r['volume_difference'] for r in compared), default=None)}")
    sys.exit(0 if all(r["agrees"] for r in rows) else 1)


if __name__ == "__main__":
    main()
