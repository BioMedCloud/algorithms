"""Finding images and labels in the input directory, splitting, preprocessing, Dataset.

Supported input layouts (checked in this order):

1. labels.csv (or any single *.csv) at the input root
     image column : image | image_id | id_code | filename | file | path
                    (relative path, or bare name/stem searched anywhere under the input dir)
     single-label : label | level | diagnosis | grade | class   (int 0-4 for DR, or class names)
     multi-label  : every other column is a 0/1 disease column (set multi_label=true)
     optional     : split (train/val/test), patient_id (keeps both eyes of one patient
                    in the same split)
2. train/ val/ test/ folders, each with one sub-folder per class
3. One sub-folder per class at the input root (random stratified split)
"""
import hashlib
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from common import DR_CLASS_NAMES, dr_severity

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif"}
IMAGE_COLS = ["image", "image_id", "id_code", "filename", "file", "path", "image_path"]
LABEL_COLS = ["label", "level", "diagnosis", "grade", "class", "dr_grade"]
SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                 "validation": "val", "dev": "val", "test": "test", "testing": "test"}
NON_LABEL_COLS = {"split", "patient_id", "patient", "eye", "laterality"}


@dataclass
class Dataset:
    splits: pd.DataFrame      # columns: path, split, [patient_id], label_idx  or one column per class
    class_names: list
    multi_label: bool


# ----------------------------------------------------------------------------- discovery
def _list_images(root: Path):
    # Skip hidden files and the __MACOSX folder that macOS adds to zip files.
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT
                  and not any(s.startswith((".", "__MACOSX")) for s in p.relative_to(root).parts))


def _find_csv(root: Path):
    if (root / "labels.csv").exists():
        return root / "labels.csv"
    csvs = [p for p in root.glob("*.csv")]
    return csvs[0] if len(csvs) == 1 else None


def _pick(cols, candidates):
    low = {c.lower(): c for c in cols}
    for c in candidates:
        if c in low:
            return low[c]
    return None


def _resolve_paths(root: Path, names: pd.Series):
    all_imgs = _list_images(root)
    by_name, by_stem = {}, {}
    for p in all_imgs:
        by_name.setdefault(p.name.lower(), []).append(p)
        by_stem.setdefault(p.stem.lower(), []).append(p)
    out, missing = [], []
    for n in names.astype(str):
        p = root / n
        if p.is_file():
            out.append(str(p))
            continue
        key = Path(n).name.lower()
        hit = by_name.get(key) or by_stem.get(Path(n).stem.lower()) or by_stem.get(key)
        if hit and len(hit) > 1:
            raise ValueError(f"{n} matches {len(hit)} images; write the relative path in the CSV")
        out.append(str(hit[0]) if hit else None)
        if hit is None:
            missing.append(n)
    if missing:
        print(f"WARNING: {len(missing)} images listed in the CSV were not found, e.g. {missing[:5]}",
              flush=True)
    return out


def _dr_class_names(labels):
    n = max(5, int(max(labels)) + 1)
    return DR_CLASS_NAMES[:n] if n == 5 else [str(i) for i in range(n)]


def _encode_single(df, raw_labels, task):
    raw = raw_labels.astype(str).str.strip()
    df["label_name"] = raw.values
    if task == "dr_grading":
        nums = pd.to_numeric(raw, errors="coerce")
        if nums.notna().all():
            # plain grades 0-4
            ints = nums.astype(int)
            df["label_idx"] = ints.values
            return _dr_class_names(ints)
        # named grades (e.g. folders "No_DR", "Mild", "Moderate_to_Severe", "PDR"):
        # order the classes by severity so ordinal metrics (QWK) are meaningful
        uniq = list(raw.unique())
        sev = {n: dr_severity(n) for n in uniq}
        bad = [n for n, v in sev.items() if v is None]
        if bad:
            raise ValueError(
                f"Cannot read a DR severity from class names {bad}. Use grades 0-4, names "
                f"starting with the grade (e.g. 2_Moderate), names containing "
                f"no/mild/moderate/severe/proliferative, or task=disease_classification.")
        names = sorted(uniq, key=lambda n: (sev[n], n))
        if len(set(sev.values())) < len(uniq):
            print(f"WARNING: several classes share one severity: {sev}", flush=True)
        print("DR classes in severity order: "
              + ", ".join(f"{i}={n}" for i, n in enumerate(names)), flush=True)
        df["label_idx"] = raw.map({n: i for i, n in enumerate(names)}).values
        return names
    names = sorted(raw.unique(), key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    m = {n: i for i, n in enumerate(names)}
    df["label_idx"] = raw.map(m).values
    return names


def _from_csv(root: Path, csv: Path, cfg):
    df0 = pd.read_csv(csv)
    img_col = _pick(df0.columns, IMAGE_COLS)
    if img_col is None:
        raise ValueError(f"{csv.name}: no image column, expected one of {IMAGE_COLS}")
    df = pd.DataFrame({"path": _resolve_paths(root, df0[img_col])})
    split_col = _pick(df0.columns, ["split"])
    pid_col = _pick(df0.columns, ["patient_id", "patient"])
    if split_col:
        df["split"] = df0[split_col].astype(str).str.lower().map(SPLIT_ALIASES)
    if pid_col:
        df["patient_id"] = df0[pid_col].astype(str)

    if cfg["multi_label"]:
        lab_cols = [c for c in df0.columns
                    if c != img_col and c.lower() not in NON_LABEL_COLS]
        if len(lab_cols) < 2:
            raise ValueError("multi_label=true needs one 0/1 column per disease in the CSV")
        for c in lab_cols:
            df[c] = df0[c].fillna(0).astype(float).clip(0, 1).astype(int).values
        names = lab_cols
    else:
        lab_col = _pick(df0.columns, LABEL_COLS)
        if lab_col is None:
            raise ValueError(f"{csv.name}: no label column, expected one of {LABEL_COLS}")
        names = _encode_single(df, df0[lab_col], cfg["task"])
    df = df[df["path"].notna()].reset_index(drop=True)
    return df, names


def _from_folders(root: Path, cfg):
    split_dirs = {s: root / s for s in ["train", "val", "valid", "validation", "test"]
                  if (root / s).is_dir()}
    rows = []
    if "train" in split_dirs:
        for s, d in split_dirs.items():
            for cls_dir in sorted(p for p in d.iterdir() if p.is_dir()):
                for img in _list_images(cls_dir):
                    rows.append((str(img), cls_dir.name, SPLIT_ALIASES[s]))
    else:
        for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for img in _list_images(cls_dir):
                rows.append((str(img), cls_dir.name, None))
    if not rows:
        raise ValueError(
            f"No labelled images found in {root}. Provide labels.csv, train/val/test/<class>/ "
            f"folders, or <class>/ folders.")
    df = pd.DataFrame(rows, columns=["path", "raw_label", "split"])
    if df["split"].isna().all():
        df = df.drop(columns="split")
    names = _encode_single(df, df["raw_label"], cfg["task"])
    return df.drop(columns="raw_label"), names


# ----------------------------------------------------------------------------- splitting
def _strat_key(df, names, multi_label):
    if not multi_label:
        return df["label_idx"].values
    m = df[names].values
    # first positive class, or "normal" when none
    return np.where(m.sum(1) > 0, m.argmax(1), -1)


def _holdout(idx, strat, groups, ratio, seed):
    """Split idx into (rest, held) with roughly `ratio` held out."""
    from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                         train_test_split)
    if ratio <= 0 or len(idx) < 4:
        return idx, idx[:0]
    if groups is not None:
        try:
            k = max(2, int(round(1 / ratio)))
            sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            rest, held = next(sgkf.split(idx, strat, groups))
            return idx[rest], idx[held]
        except ValueError:
            gss = GroupShuffleSplit(n_splits=1, test_size=ratio, random_state=seed)
            rest, held = next(gss.split(idx, strat, groups))
            return idx[rest], idx[held]
    try:
        return tuple(train_test_split(idx, test_size=ratio, stratify=strat, random_state=seed))
    except ValueError:
        return tuple(train_test_split(idx, test_size=ratio, random_state=seed))


def _make_splits(df, names, cfg):
    multi = cfg["multi_label"]
    seed = cfg["seed"]
    has_split = "split" in df.columns and df["split"].notna().any()
    if has_split:
        df["split"] = df["split"].fillna("train")
    else:
        df["split"] = "train"
        idx = np.arange(len(df))
        groups = df["patient_id"].values if "patient_id" in df else None
        strat = _strat_key(df, names, multi)
        rest, test = _holdout(idx, strat, groups, cfg["test_ratio"], seed)
        df.loc[test, "split"] = "test"
    if not (df["split"] == "val").any():
        tr = np.where(df["split"].values == "train")[0]
        groups = df["patient_id"].values[tr] if "patient_id" in df else None
        strat = _strat_key(df.iloc[tr], names, multi)
        ratio = cfg["val_ratio"] / max(1e-6, 1 - (cfg["test_ratio"] if not has_split else 0))
        _, val = _holdout(tr, strat, groups, min(0.5, ratio), seed + 1)
        df.loc[val, "split"] = "val"
    return df


def _unwrap(root: Path) -> Path:
    """An extracted zip often adds one wrapper folder (in/<name>/<class>/...): step into it."""
    root = Path(root)
    while True:
        subs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "__MACOSX"))]
        loose = [p for p in root.iterdir() if p.is_file()
                 and (p.suffix.lower() in IMG_EXT or p.suffix.lower() == ".csv")]
        if len(subs) == 1 and not loose:
            print(f"Using sub-folder {subs[0].name}/ as the data root", flush=True)
            root = subs[0]
        else:
            return root


def discover_dataset(root: Path, cfg) -> Dataset:
    root = _unwrap(root)
    csv = _find_csv(root)
    if csv is not None:
        print(f"Reading labels from {csv.name}", flush=True)
        df, names = _from_csv(root, csv, cfg)
    else:
        if cfg["multi_label"]:
            raise ValueError("multi_label=true requires a labels.csv with one 0/1 column per disease")
        print("No CSV found, reading labels from folder names", flush=True)
        df, names = _from_folders(root, cfg)
    df = _make_splits(df, names, cfg)

    print(f"Classes ({len(names)}): {names}", flush=True)
    for s in ["train", "val", "test"]:
        part = df[df["split"] == s]
        if cfg["multi_label"]:
            counts = part[names].sum().to_dict()
        else:
            counts = part["label_idx"].value_counts().sort_index().to_dict()
        print(f"  {s:5s}: {len(part):6d} images  {counts}", flush=True)
    if (df["split"] == "train").sum() == 0 or (df["split"] == "val").sum() == 0:
        raise ValueError("Need at least some train and val images.")
    if not cfg["multi_label"] and df["label_idx"].nunique() < 2:
        # For example, the original folders of a dataset were taken for classes.
        raise ValueError(f"All images have the same label ({df['label_idx'].iloc[0]}). Provide labels.csv.")
    return Dataset(splits=df, class_names=list(names), multi_label=cfg["multi_label"])


def discover_predict_images(root: Path, cfg):
    """Predict mode. If a labels CSV / class folders exist they are used for evaluation too."""
    root = _unwrap(root)
    csv = _find_csv(root)
    if csv is not None:
        try:
            df, _ = _from_csv(root, csv, cfg)
            return {"df": df, "labelled": True}
        except ValueError as e:
            print(f"CSV not usable as labels ({e}); predicting all images without metrics", flush=True)
    imgs = [str(p) for p in _list_images(root)]
    if not cfg["multi_label"] and imgs and not any(Path(p).parent == root for p in imgs):
        # every image sits in a sub-folder: treat the folder names as true labels
        try:
            df, _ = _from_folders(root, cfg)
            if len(df) == len(imgs):
                return {"df": df, "labelled": True, "all_paths": imgs}
        except ValueError:
            pass
    if not imgs:
        raise ValueError(f"No images found in {root}")
    return {"df": pd.DataFrame({"path": imgs}), "labelled": False}


# ----------------------------------------------------------------------------- preprocessing
def crop_fundus(img: Image.Image, thresh=12) -> Image.Image:
    """Crop the black border around the fundus and pad to a square."""
    g = np.asarray(img.convert("L"))
    mask = g > thresh
    if mask.sum() > 0.05 * mask.size:
        ys, xs = np.where(mask)
        img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def ben_graham(img: Image.Image, size: int) -> Image.Image:
    """Ben Graham's local colour normalisation (Kaggle DR 2015), then a circular mask."""
    img = img.resize((size, size), Image.BICUBIC)
    a = np.asarray(img).astype(np.float32)
    b = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=size / 30))).astype(np.float32)
    out = np.clip(4 * a - 4 * b + 128, 0, 255)
    yy, xx = np.ogrid[:size, :size]
    r = size / 2
    circle = (yy - r) ** 2 + (xx - r) ** 2 <= (0.95 * r) ** 2
    out[~circle] = 128
    return Image.fromarray(out.astype(np.uint8))


class Preprocessor:
    """Crops / normalises once and caches a resized copy, so later epochs are fast."""

    def __init__(self, mode: str, image_size: int, cache_dir=None):
        self.mode = mode
        self.size = int(round(image_size * 1.15))  # margin for random crops
        self.cache = Path(cache_dir or os.path.join(tempfile.gettempdir(), "resnet50_cache"))
        self.cache.mkdir(parents=True, exist_ok=True)

    def __call__(self, path: str) -> Image.Image:
        key = hashlib.md5(f"{path}|{self.mode}|{self.size}".encode()).hexdigest()
        cp = self.cache / f"{key}.png"
        if cp.exists():
            try:
                return Image.open(cp).convert("RGB")
            except Exception:
                pass
        img = Image.open(path).convert("RGB")
        if self.mode in {"crop", "ben_graham"}:
            img = crop_fundus(img)
        if self.mode == "ben_graham":
            img = ben_graham(img, self.size)
        else:
            img = img.resize((self.size, self.size), Image.BICUBIC)
        tmp = cp.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp.png")
        img.save(tmp)
        os.replace(tmp, cp)
        return img

    def warm(self, paths):
        """Fill the cache with threads, which need no shared memory. Return {path: error} of unreadable images."""
        def load(path):
            try:
                self(path)
            except Exception as e:
                return path, f"{type(e).__name__}: {e}"

        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        with ThreadPoolExecutor(cpus or 1) as pool:
            return dict(r for r in pool.map(load, paths) if r)


def build_transforms(image_size: int, train: bool):
    from torchvision import transforms as T
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        return T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(180),
            T.ColorJitter(0.2, 0.2, 0.1, 0.02),
            T.ToTensor(), norm])
    return T.Compose([T.Resize(image_size), T.CenterCrop(image_size), T.ToTensor(), norm])


class FundusDataset:
    """torch Dataset. Returns (image_tensor, target, index)."""

    def __init__(self, df, class_names, multi_label, pre: Preprocessor, tfm, labelled=True):
        self.paths = df["path"].tolist()
        self.labelled = labelled
        if labelled:
            if multi_label:
                self.targets = df[class_names].values.astype(np.float32)
            else:
                self.targets = df["label_idx"].values.astype(np.int64)
        self.pre = pre
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = self.tfm(self.pre(self.paths[i]))
        t = self.targets[i] if self.labelled else -1
        return img, t, i
