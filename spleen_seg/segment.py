"""Run TotalSegmentator offline with the weights that are stored in the image."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np

HOME = Path(os.environ.setdefault("TOTALSEG_HOME_DIR", str(Path(__file__).resolve().parent / "weights")))
# 291 segments the organs at 1.5 mm. 298 finds the region of the spleen at 6 mm first.
MODELS = ("Dataset291_TotalSegmentator_part1_organs_1559subj", "Dataset298_TotalSegmentator_total_6mm_1559subj")


def check_weights():
    """Stop if the weights are missing, because TotalSegmentator would download them. Turn off its usage statistics."""
    missing = [m for m in MODELS if not (HOME / "nnunet" / "results" / m).is_dir()]
    if missing:
        raise FileNotFoundError(f"Weights are missing in {HOME}: {missing}. Run tools/download_weights.py first.")
    config = {"totalseg_id": "totalseg_offline", "send_usage_stats": False, "prediction_counter": 0,
              "statistics_disclaimer_shown": True}
    (HOME / "config.json").write_text(json.dumps(config), encoding="utf-8")


def segment_spleen(image, mask_path):
    """Segment the spleen, save the mask on the grid of the image, and return it as a boolean array."""
    from totalsegmentator import python_api
    # The task `total` has five models and downloads all of them, but the spleen only needs the ones in MODELS.
    python_api.download_pretrained_weights = lambda task_id: None
    result = python_api.totalsegmentator(image, None, ml=True, task="total", roi_subset=["spleen"], quiet=True)
    # With `ml`, the spleen keeps its class index, which is 1.
    mask = np.asarray(result.dataobj) == 1
    if mask.shape != image.shape:
        raise RuntimeError(f"The mask has the shape {mask.shape}, but the image has {image.shape}.")
    out = nib.Nifti1Image(mask.astype(np.uint8), image.affine)
    out.header.set_xyzt_units("mm")
    nib.save(out, mask_path)
    return mask


def weight_hashes():
    results = HOME / "nnunet" / "results"
    return {str(p.relative_to(results).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
            for m in MODELS for p in sorted((results / m).rglob("*.pth"))}


def model_info():
    import torch
    gpu = torch.cuda.is_available()
    return {"notice": "For research use only. Not for clinical diagnosis.",
            "algorithm": "TotalSegmentator", "task": "total", "roi_subset": ["spleen"],
            "versions": {p: importlib.metadata.version(p) for p in ("TotalSegmentator", "nnunetv2", "torch", "numpy")},
            "device": torch.cuda.get_device_name(0) if gpu else "CPU",
            "weights_sha256": weight_hashes()}
