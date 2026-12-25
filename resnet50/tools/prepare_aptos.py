"""Make labels.csv for APTOS 2019 without duplicates. Then train with run.py on the same folder.

Rules, fixed before training:
- duplicates are identical files and nearly identical images (similarity of at least 0.98);
- duplicates with the same grade: keep one; with different grades: exclude all of them;
- an image that duplicates an image of the external test set (IDRiD) is excluded.
APTOS has no information about patients, so two eyes of one patient can't be detected.
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import _list_images, crop_fundus  # noqa: E402

# Chosen by looking at image pairs of APTOS before training: pairs above 0.9995 show the same image, the inspected
# pairs between 0.80 and 0.94 show different eyes, and there are no pairs in between.
SIMILARITY = 0.98
SIZE = 64


def central_mask():
    """The center of the retina. The border would make all images look alike."""
    y, x = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2
    return (x ** 2 + y ** 2 < (0.40 * SIZE) ** 2) & (np.abs(y) < 0.30 * SIZE)


MASK = central_mask()


def fingerprint(path):
    """Unit vector of the fine structure (vessels, lesions) without the overall brightness."""
    gray = crop_fundus(Image.open(path).convert("RGB")).convert("L").resize((SIZE, SIZE), Image.Resampling.BOX)
    blurred = gray.filter(ImageFilter.GaussianBlur(3))
    vector = (np.asarray(gray, np.float32) - np.asarray(blurred, np.float32))[MASK]
    vector -= vector.mean()
    return vector / (np.linalg.norm(vector) + 1e-6)


def connected_groups(similar):
    """Label the connected components of a boolean matrix."""
    groups = np.full(len(similar), -1)
    for i in range(len(similar)):
        if groups[i] >= 0:
            continue
        stack = [i]
        groups[i] = i
        while stack:
            for j in np.flatnonzero(similar[stack.pop()] & (groups < 0)):
                groups[j] = i
                stack.append(j)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aptos", type=Path, required=True, help="Folder with train.csv and train_images")
    parser.add_argument("--idrid", type=Path, help="Folder with the images of IDRiD, only used to find overlaps")
    parser.add_argument("--out", type=Path, required=True, help="Input folder for run.py; gets labels.csv")
    args = parser.parse_args()

    table = pd.read_csv(args.aptos / "train.csv", dtype={"id_code": str})
    paths = [args.aptos / "train_images" / f"{name}.png" for name in table.id_code]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} images are missing, for example {missing[0]}")
    if not table.diagnosis.isin(range(5)).all() or table.id_code.duplicated().any():
        raise SystemExit("train.csv has invalid grades or repeated names")

    with ThreadPoolExecutor() as pool:
        table["sha256"] = list(pool.map(lambda p: hashlib.sha256(p.read_bytes()).hexdigest(), paths))
        prints = np.stack(list(pool.map(fingerprint, paths)))
        external = list(pool.map(fingerprint, _list_images(args.idrid))) if args.idrid else []
    if args.idrid and not external:
        raise SystemExit("There are no images in --idrid")

    table["group"] = connected_groups(prints @ prints.T >= SIMILARITY)
    table["reason"] = ""
    table.loc[table.duplicated("group"), "reason"] = "duplicate"
    table.loc[table.groupby("group").diagnosis.transform("nunique") > 1, "reason"] = "duplicate_different_grades"
    if external:
        overlap = (prints @ np.stack(external).T).max(axis=1) >= SIMILARITY
        table.loc[overlap, "reason"] = "overlaps_external_test_set"

    args.out.mkdir(parents=True, exist_ok=True)
    kept = table[table.reason == ""]
    # Absolute paths: the images stay where they are.
    pd.DataFrame({"image": [str(paths[i].resolve()) for i in kept.index],
                  "label": kept.diagnosis}).to_csv(args.out / "labels.csv", index=False)
    table.to_csv(args.out.parent / f"{args.out.name}_duplicates.csv", index=False)
    sizes = table.group.value_counts()
    print(json.dumps({"images": len(table), "kept": len(kept), "excluded": table[table.reason != ""].reason
                      .value_counts().to_dict(), "groups_of_duplicates": int((sizes > 1).sum()),
                      "largest_group": int(sizes.max()), "external_images_compared": len(external),
                      "grades": kept.diagnosis.value_counts().sort_index().to_dict()}, indent=2, default=int))


if __name__ == "__main__":
    main()
