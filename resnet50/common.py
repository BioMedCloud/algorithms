"""Config parsing, seeding and progress reporting."""
import os
import random
import re
import subprocess

import numpy as np

REPORT_SCRIPT = "/app/report_progress.py"

DR_CLASS_NAMES = ["0_No_DR", "1_Mild_NPDR", "2_Moderate_NPDR", "3_Severe_NPDR", "4_PDR"]


def dr_severity(name):
    """ICDR severity score from a class name, or None if it cannot be read.

    "0_No_DR" / "3" -> leading number; otherwise keywords:
    no/normal -> 0, mild -> 1, moderate -> 2, severe -> 3, proliferative/PDR -> 4.
    A merged class such as "Moderate_to_Severe" gets the mean (2.5).
    """
    s = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    m = re.match(r"^(\d+)", s)
    if m:
        return float(m.group(1))
    s = re.sub(r"non_?proliferative|npdr", "_", s)
    hits = []
    if "mild" in s:
        hits.append(1)
    if "moderate" in s:
        hits.append(2)
    if "severe" in s:
        hits.append(3)
    if "proliferative" in s or re.search(r"(^|_)pdr(_|$)", s):
        hits.append(4)
    if hits:
        return float(sum(hits)) / len(hits)
    if re.search(r"(^|_)(no|normal|none|healthy)(_|$)|(^|_)no_?dr(_|$)", s):
        return 0.0
    return None


def dr_endpoints(class_names):
    """Class-index groups for the clinical binary endpoints of a DR grading model.

    referable DR = moderate NPDR or worse (severity >= 2).
    vision-threatening DR = severe NPDR or PDR (severity >= 3); left out when a class
    merges moderate and severe, because it cannot be separated then.
    """
    sev = [dr_severity(n) for n in class_names]
    if any(v is None for v in sev) or len(sev) < 3:
        return {}
    out = {}
    ref = [i for i, v in enumerate(sev) if v >= 2]
    if 0 < len(ref) < len(sev):
        out["referable_dr(>=moderate)"] = ref
    if all(float(v).is_integer() for v in sev):
        vt = [i for i, v in enumerate(sev) if v >= 3]
        if 0 < len(vt) < len(sev):
            out["vision_threatening_dr(>=severe)"] = vt
    return out

DEFAULTS = {
    # what to do
    "task": "dr_grading",            # dr_grading | disease_classification
    "mode": os.environ.get("RESNET50_DEFAULT_MODE", "train"),  # train | predict (the image sets predict)
    "multi_label": False,            # disease_classification only: one image may have several diseases
    # optimisation
    "epochs": 30,
    "batch_size": 16,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "warmup_epochs": 1,
    "freeze_backbone_epochs": 0,     # train only the new head for the first N epochs
    "label_smoothing": 0.0,
    "class_weighting": True,         # inverse-frequency class weights in the loss
    "early_stopping_patience": 8,
    "amp": True,                     # mixed precision on GPU
    # data
    "image_size": 512,
    "fundus_preprocess": "crop",     # none | crop | ben_graham
    "val_ratio": 0.15,               # used only when the input has no predefined split
    "test_ratio": 0.15,
    "num_workers": 4,
    "seed": 42,
    "pretrained": True,              # ImageNet weights (baked into the image)
    # evaluation
    "tta": False,                    # horizontal-flip test-time augmentation
    "threshold": 0.5,                # multi-label decision threshold
    "bootstrap": 1000,               # bootstrap resamples for 95% CI (0 = off)
    "gradcam_samples": 8,            # Grad-CAM images saved from the test set (0 = off)
    # predict mode
    "model_path": "",                # relative to the input directory; empty = the model in the image,
                                     # or else model_best.pth in the input directory
}

_BOOL_KEYS = {"multi_label", "class_weighting", "amp", "pretrained", "tta"}
_INT_KEYS = {"epochs", "batch_size", "warmup_epochs", "freeze_backbone_epochs",
             "early_stopping_patience", "image_size", "num_workers", "seed",
             "bootstrap", "gradcam_samples"}
_FLOAT_KEYS = {"learning_rate", "weight_decay", "label_smoothing", "val_ratio",
               "test_ratio", "threshold"}


def _to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    return str(v).strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_config(raw: dict) -> dict:
    cfg = dict(DEFAULTS)
    for k, v in raw.items():
        if v is None:
            continue
        if k in _BOOL_KEYS:
            cfg[k] = _to_bool(v)
        elif k in _INT_KEYS:
            cfg[k] = int(v)
        elif k in _FLOAT_KEYS:
            cfg[k] = float(v)
        else:
            cfg[k] = v
    cfg["task"] = str(cfg["task"]).lower()
    cfg["mode"] = str(cfg["mode"]).lower()
    cfg["fundus_preprocess"] = str(cfg["fundus_preprocess"]).lower()
    if cfg["task"] not in {"dr_grading", "disease_classification"}:
        raise ValueError(f"task must be dr_grading or disease_classification, got {cfg['task']}")
    if cfg["task"] == "dr_grading" and cfg["multi_label"]:
        print("multi_label is ignored for dr_grading.", flush=True)
        cfg["multi_label"] = False
    if cfg["fundus_preprocess"] not in {"none", "crop", "ben_graham"}:
        raise ValueError("fundus_preprocess must be none, crop or ben_graham")
    return cfg


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def report_progress(progress):
    """Report progress to the batch base image; silent no-op when run locally."""
    progress = int(max(0, min(100, progress)))
    if not os.path.exists(REPORT_SCRIPT):
        return
    try:
        subprocess.run([REPORT_SCRIPT, str(progress)], check=False,
                       capture_output=False, text=True)
    except Exception as e:
        print(f"Failed to report progress: {e}", flush=True)
