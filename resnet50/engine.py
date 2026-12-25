"""Model, training loop, evaluation and prediction."""
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import DR_CLASS_NAMES, report_progress
from data import FundusDataset, Preprocessor, build_transforms
import report

# The trained model that is copied into the Docker image.
IMAGE_MODEL = Path(__file__).resolve().parent / "model" / "model_best.pth"


# ----------------------------------------------------------------------------- model
def build_model(num_classes: int, pretrained: bool):
    from torchvision.models import resnet50, ResNet50_Weights
    model = None
    if pretrained:
        # An error stops the training. Training from scratch instead would give different results unnoticed.
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        print("Loaded ImageNet (IMAGENET1K_V2) weights", flush=True)
    if model is None:
        model = resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    return model


def _device():
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}", flush=True)
        return torch.device("cuda")
    print("WARNING: no GPU found, running on CPU (slow)", flush=True)
    return torch.device("cpu")


def _safe_workers(n):
    """Docker's default /dev/shm (64 MB) kills multi-worker DataLoaders; fall back to 0."""
    if n <= 0 or os.name == "nt":
        return max(0, n)
    try:
        total = shutil.disk_usage("/dev/shm").total
        if total < 1 << 30:
            print(f"WARNING: /dev/shm is only {total >> 20} MB, using num_workers=0. "
                  f"Run docker with --shm-size=8g to speed up loading.", flush=True)
            return 0
    except Exception:
        pass
    return n


def _loader(ds, cfg, shuffle, device):
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=shuffle,
                      num_workers=_safe_workers(cfg["num_workers"]),
                      pin_memory=device.type == "cuda", drop_last=False)


def _set_backbone_trainable(model, trainable: bool):
    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad = trainable


@torch.no_grad()
def run_inference(model, loader, device, multi_label, tta=False, amp=True):
    model.eval()
    probs, targets = [], []
    use_amp = amp and device.type == "cuda"
    for x, t, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            if tta:
                logits = (logits + model(torch.flip(x, dims=[3]))) / 2
        logits = logits.float()
        p = torch.sigmoid(logits) if multi_label else torch.softmax(logits, 1)
        probs.append(p.cpu().numpy())
        targets.append(np.asarray(t))
    return np.concatenate(probs), np.concatenate(targets)


def _monitor_value(task, multi_label, m):
    if multi_label:
        v = m.get("macro_auc")
        return v if v is not None and not math.isnan(v) else m.get("mAP", 0.0)
    return m["quadratic_weighted_kappa"] if task == "dr_grading" else m["macro_f1"]


def _monitor_name(task, multi_label):
    if multi_label:
        return "macro_auc"
    return "quadratic_weighted_kappa" if task == "dr_grading" else "macro_f1"


# ----------------------------------------------------------------------------- train
def train(ds, cfg, out_dir: Path):
    device = _device()
    df, names, multi = ds.splits, ds.class_names, ds.multi_label
    n_cls = len(names)
    pre = Preprocessor(cfg["fundus_preprocess"], cfg["image_size"])
    tf_train = build_transforms(cfg["image_size"], True)
    tf_eval = build_transforms(cfg["image_size"], False)

    d_train = FundusDataset(df[df.split == "train"], names, multi, pre, tf_train)
    d_val = FundusDataset(df[df.split == "val"], names, multi, pre, tf_eval)
    failed = pre.warm(df["path"].tolist())
    if failed:
        raise ValueError(f"{len(failed)} images cannot be read, e.g. {next(iter(failed.items()))}")
    l_train = _loader(d_train, cfg, True, device)
    l_val = _loader(d_val, cfg, False, device)

    model = build_model(n_cls, cfg["pretrained"]).to(device)

    # ---- loss with optional inverse-frequency class weights
    if multi:
        pos = d_train.targets.sum(0)
        neg = len(d_train.targets) - pos
        pw = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1, 50), dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw.to(device) if cfg["class_weighting"] else None)
    else:
        counts = np.bincount(d_train.targets, minlength=n_cls).astype(np.float64)
        w = None
        if cfg["class_weighting"]:
            w = counts.sum() / (n_cls * np.maximum(counts, 1))
            w = torch.tensor(w / w.mean(), dtype=torch.float32).to(device)
            print(f"Class weights: {np.round(w.cpu().numpy(), 3).tolist()}", flush=True)
        criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg["label_smoothing"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    steps_per_epoch = max(1, len(l_train))
    total = cfg["epochs"] * steps_per_epoch
    warm = cfg["warmup_epochs"] * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mon_name = _monitor_name(cfg["task"], multi)
    best, best_epoch, bad = -float("inf"), -1, 0
    history = []
    ckpt_path = out_dir / "model_best.pth"

    for epoch in range(1, cfg["epochs"] + 1):
        _set_backbone_trainable(model, epoch > cfg["freeze_backbone_epochs"])
        model.train()
        run_loss, n_seen = 0.0, 0
        for x, t, _ in l_train:
            x = x.to(device, non_blocking=True)
            t = t.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x).float(), t)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            run_loss += loss.item() * x.size(0)
            n_seen += x.size(0)
        train_loss = run_loss / max(1, n_seen)

        prob, y = run_inference(model, l_val, device, multi, amp=cfg["amp"])
        with torch.no_grad():
            pt = torch.from_numpy(prob)
            if multi:
                val_loss = nn.functional.binary_cross_entropy(
                    pt.clamp(1e-7, 1 - 1e-7), torch.from_numpy(y.astype(np.float32))).item()
            else:
                val_loss = nn.functional.nll_loss(torch.log(pt.clamp_min(1e-7)),
                                                  torch.from_numpy(y.astype(np.int64))).item()
        m = report.compute_metrics(y, prob, names, cfg["task"], multi, cfg["threshold"], bootstrap=0)
        val_score = _monitor_value(cfg["task"], multi, m)
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": train_loss,
               "val_loss": val_loss, f"val_{mon_name}": val_score}
        if not multi:
            row["val_accuracy"] = m["accuracy"]
        history.append(row)
        print(f"epoch {epoch:3d}/{cfg['epochs']}  train_loss {train_loss:.4f}  "
              f"val_loss {val_loss:.4f}  val_{mon_name} {val_score:.4f}", flush=True)

        if val_score > best:
            best, best_epoch, bad = val_score, epoch, 0
            torch.save({"state_dict": model.state_dict(), "class_names": names,
                        "task": cfg["task"], "multi_label": multi,
                        "image_size": cfg["image_size"],
                        "fundus_preprocess": cfg["fundus_preprocess"],
                        "epoch": epoch, f"val_{mon_name}": val_score, "config": cfg},
                       ckpt_path)
        else:
            bad += 1
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        report_progress(5 + 80 * epoch / cfg["epochs"])
        if cfg["early_stopping_patience"] > 0 and bad >= cfg["early_stopping_patience"]:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})", flush=True)
            break

    report.plot_history(pd.DataFrame(history), mon_name, out_dir / "training_curves.png")
    print(f"Best val_{mon_name} = {best:.4f} at epoch {best_epoch}", flush=True)

    # ---- final evaluation with the best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    cfg = dict(cfg, amp=False)  # same precision as predict mode
    torch.backends.cudnn.allow_tf32 = False
    eval_split = "test" if (df.split == "test").any() else "val"
    if eval_split == "val":
        print("No test split; reporting final metrics on the validation set", flush=True)
    part = df[df.split == eval_split].reset_index(drop=True)
    d_eval = FundusDataset(part, names, multi, pre, tf_eval)
    prob, y = run_inference(model, _loader(d_eval, cfg, False, device), device, multi,
                            tta=cfg["tta"], amp=cfg["amp"])
    report_progress(90)
    summary = {"eval_split": eval_split, "best_epoch": best_epoch,
               f"best_val_{mon_name}": best}
    _write_eval(part, y, prob, names, cfg, multi, out_dir, model, d_eval, device, summary)


# ----------------------------------------------------------------------------- predict
def load_checkpoint(cfg, in_dir: Path):
    """Find and load the checkpoint for predict mode; returns (path, ckpt, cfg_from_ckpt)."""
    if cfg["model_path"]:
        mp = in_dir / cfg["model_path"]  # an absolute path replaces in_dir
    elif IMAGE_MODEL.exists():
        mp = IMAGE_MODEL
    else:
        cands = sorted(in_dir.rglob("*.pth"))
        if len(cands) != 1:
            raise FileNotFoundError(f"No model in {IMAGE_MODEL}, and {len(cands)} .pth files "
                                    f"instead of 1 in the input directory")
        mp = cands[0]
    print(f"Loading checkpoint {mp}", flush=True)
    # weights_only: a model file from an unknown source must not be able to run code.
    ckpt = torch.load(mp, map_location="cpu", weights_only=True)
    cfg = dict(cfg, task=ckpt.get("task", cfg["task"]), multi_label=ckpt["multi_label"],
               image_size=ckpt["image_size"], fundus_preprocess=ckpt["fundus_preprocess"])
    return mp, ckpt, cfg


def predict(items, cfg, in_dir: Path, out_dir: Path, mp, ckpt):
    device = _device()
    names, multi = ckpt["class_names"], ckpt["multi_label"]
    task = cfg["task"]
    cfg = dict(cfg, amp=False)  # full precision, so that different computers give the same result
    torch.backends.cudnn.allow_tf32 = False

    model = build_model(len(names), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    pre = Preprocessor(cfg["fundus_preprocess"], cfg["image_size"])
    tf_eval = build_transforms(cfg["image_size"], False)

    df = items["df"]
    labelled = False
    if items["labelled"] and multi:
        labelled = all(c in df for c in names)
    elif items["labelled"] and not multi and "label_name" in df:
        numeric_dr = (task == "dr_grading"
                      and pd.to_numeric(df["label_name"], errors="coerce").notna().all())
        if numeric_dr:
            if names != DR_CLASS_NAMES:
                raise ValueError(f"The labels are grades 0-4, but the classes of the model are {names}")
        else:
            # map label names onto the checkpoint's class order (the input may lack some
            # classes, so its own indices cannot be trusted); case/space-insensitive
            norm = lambda v: str(v).strip().lower().replace(" ", "_").replace("-", "_")
            lut = {norm(n): i for i, n in enumerate(names)}
            df["label_idx"] = df["label_name"].map(lambda v: lut.get(norm(v)))
            unknown = df["label_idx"].isna().sum()
            if unknown:
                print(f"WARNING: {unknown} labels not in the model's classes {names}; "
                      f"they are evaluated as missing and dropped", flush=True)
                df = df[df["label_idx"].notna()].reset_index(drop=True)
            df["label_idx"] = df["label_idx"].astype(int)
        labelled = len(df) > 0
        if not labelled:
            print("Folder/CSV labels do not match the model's classes; predicting without metrics",
                  flush=True)
            df = pd.DataFrame({"path": items.get("all_paths") or items["df"]["path"].tolist()})
    failed = pre.warm(df["path"].tolist())
    if failed:
        print(f"WARNING: {len(failed)} images cannot be read, see unreadable_images.csv", flush=True)
        pd.DataFrame([(_relative(p, in_dir), e) for p, e in failed.items()],
                     columns=["image", "error"]).to_csv(out_dir / "unreadable_images.csv", index=False)
        df = df[~df["path"].isin(failed)].reset_index(drop=True)
        if df.empty:
            raise ValueError("None of the images can be read")
    report_progress(50)
    ds = FundusDataset(df, names, multi, pre, tf_eval, labelled=labelled)
    prob, y = run_inference(model, _loader(ds, cfg, False, device), device, multi,
                            tta=cfg["tta"], amp=cfg["amp"])
    report_progress(90)
    if labelled:
        _write_eval(df, y, prob, names, cfg, multi, out_dir, model, ds, device,
                    {"eval_split": "input", "checkpoint": str(mp)}, in_dir)
    else:
        report.write_predictions(df.assign(path=df["path"].map(lambda p: _relative(p, in_dir))),
                                 None, prob, names, multi, cfg["threshold"],
                                 out_dir / "predictions.csv")
        print(f"Saved predictions for {len(df)} images to {out_dir / 'predictions.csv'}", flush=True)
        if cfg["gradcam_samples"] > 0:
            report.save_gradcam(model, ds, device, names, multi, cfg["gradcam_samples"],
                                out_dir / "gradcam.png")
    # preview image for the batch UI (same filename as the other algorithms)
    report.save_contact_sheet(ds, prob, names, multi, cfg["threshold"], out_dir / "preview_image.tiff")
    with open(out_dir / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({"notice": report.NOTICE, "model_sha256": hashlib.sha256(mp.read_bytes()).hexdigest(),
                   "class_names": names, "epoch": ckpt.get("epoch"), "device": str(device),
                   "torch": torch.__version__}, f, indent=2)


def _relative(path, in_dir):
    """Path below the input directory, so that results from different computers can be compared."""
    path = Path(path)
    return path.relative_to(in_dir).as_posix() if path.is_relative_to(in_dir) else str(path)


def _nan_to_none(value):
    """NaN is not valid in JSON. It appears when a class has no images."""
    if isinstance(value, dict):
        return {k: _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_nan_to_none(v) for v in value]
    return None if isinstance(value, float) and math.isnan(value) else value


def _write_eval(part, y, prob, names, cfg, multi, out_dir, model, ds, device, summary, in_dir=None):
    m = report.compute_metrics(y, prob, names, cfg["task"], multi, cfg["threshold"],
                               bootstrap=cfg["bootstrap"], seed=cfg["seed"])
    m.update(summary)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(_nan_to_none(m), f, indent=2, ensure_ascii=False, default=float)
    report.print_summary(m, cfg["task"], multi)
    if in_dir is not None:
        part = part.assign(path=part["path"].map(lambda p: _relative(p, in_dir)))
    report.write_predictions(part, y, prob, names, multi, cfg["threshold"],
                             out_dir / "predictions.csv")
    if multi:
        report.plot_multilabel_confusion(y, prob, names, cfg["threshold"],
                                         out_dir / "confusion_matrix.png")
    else:
        report.plot_confusion(y, prob.argmax(1), names, out_dir / "confusion_matrix.png")
    report.plot_roc(y, prob, names, cfg["task"], multi, out_dir / "roc_curves.png")
    if in_dir is None:  # predict mode writes its own preview image
        report.make_preview(out_dir / "confusion_matrix.png", out_dir / "preview_image.tiff")
    if cfg["gradcam_samples"] > 0:
        report.save_gradcam(model, ds, device, names, multi, cfg["gradcam_samples"],
                            out_dir / "gradcam.png")
