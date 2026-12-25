"""Find the CT images and their reference masks, and read them."""
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

SUFFIXES = (".nii.gz", ".nii")


@dataclass(frozen=True)
class Case:
    name: str
    image: Path
    label: Path | None


def _stem(path):
    for suffix in SUFFIXES:
        if path.name.lower().endswith(suffix):
            return path.name[:-len(suffix)]
    return None


def find_cases(in_dir):
    """Every NIfTI file is a CT image, except the ones in a folder whose name starts with `label`.

    A reference mask has the same file name as its image, as in the Medical Segmentation Decathlon.
    """
    images, labels = [], {}
    for path in sorted(in_dir.rglob("*")):
        parts = path.relative_to(in_dir).parts
        # `._*` and `__MACOSX` are added by macOS and are not images.
        if not path.is_file() or _stem(path) is None or path.name.startswith("._") or "__MACOSX" in parts:
            continue
        if any(p.lower().startswith("label") for p in parts[:-1]):
            if _stem(path) in labels:
                raise ValueError(f"Two reference masks have the name {_stem(path)}.")
            labels[_stem(path)] = path
        else:
            images.append(path)
    if not images:
        raise FileNotFoundError("The input has no CT image (.nii or .nii.gz).")

    names = [_stem(p) for p in images]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ValueError(f"Image names must be unique. Found more than once: {sorted(duplicates)}")
    unused = set(labels) - set(names)
    if unused:
        raise ValueError(f"These reference masks have no image with the same name: {sorted(unused)}")
    return [Case(name, path, labels.get(name)) for name, path in zip(names, images)]


def load_image(path):
    image = nib.load(path)
    if len(image.shape) != 3:
        raise ValueError(f"A 3D image is required, but this one has the shape {image.shape}.")
    return image


def load_reference(path, image):
    label = nib.load(path)
    if label.shape != image.shape or not np.allclose(label.affine, image.affine, atol=1e-2):
        raise ValueError("The reference mask and the image have a different shape or position.")
    return np.asarray(label.dataobj) > 0
