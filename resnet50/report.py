"""Metrics (with bootstrap 95% CI), plots, prediction tables and Grad-CAM."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score,
                             roc_curve, precision_score, recall_score, hamming_loss)

from common import dr_endpoints

NAN = float("nan")
NOTICE = "For research use only. Not for clinical diagnosis."


def _safe_auc(y, s):
    try:
        if len(np.unique(y)) < 2:
            return NAN
        return float(roc_auc_score(y, s))
    except ValueError:
        return NAN


def _wilson(k, n, z=1.96):
    """95% confidence interval of the proportion k / n."""
    if n == 0:
        return [NAN, NAN]
    p, d = k / n, 1 + z * z / n
    center, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, center - half), min(1.0, center + half)]


def _binary_stats(y, pred, score):
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else NAN
    spec = tn / (tn + fp) if tn + fp else NAN
    ppv = tp / (tp + fp) if tp + fp else NAN
    npv = tn / (tn + fn) if tn + fn else NAN
    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv,
            "sensitivity_ci95": _wilson(tp, tp + fn), "specificity_ci95": _wilson(tn, tn + fp),
            "ppv_ci95": _wilson(tp, tp + fp),
            "auc": _safe_auc(y, score), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "support_pos": int((y == 1).sum()), "support_neg": int((y == 0).sum())}


# ----------------------------------------------------------------------------- core metrics
def _single_core(y, prob, task, names=None):
    n = prob.shape[1]
    pred = prob.argmax(1)
    aucs = [_safe_auc((y == k).astype(int), prob[:, k]) for k in range(n)]
    m = {"accuracy": float(accuracy_score(y, pred)),
         "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
         "macro_f1": float(f1_score(y, pred, average="macro", labels=range(n), zero_division=0)),
         "weighted_f1": float(f1_score(y, pred, average="weighted", labels=range(n), zero_division=0)),
         "cohen_kappa": float(cohen_kappa_score(y, pred, labels=range(n))),
         "macro_auc": float(np.nanmean(aucs)) if not all(math.isnan(a) for a in aucs) else NAN}
    if task == "dr_grading":
        m["quadratic_weighted_kappa"] = float(
            cohen_kappa_score(y, pred, labels=range(n), weights="quadratic"))
        ref = dr_endpoints(names or []).get("referable_dr(>=moderate)")
        if ref:
            m["referable_dr_auc"] = _safe_auc(np.isin(y, ref).astype(int), prob[:, ref].sum(1))
    return m


def _multi_core(y, prob, thr):
    pred = (prob >= thr).astype(int)
    aucs = [_safe_auc(y[:, k], prob[:, k]) for k in range(y.shape[1])]
    aps = []
    for k in range(y.shape[1]):
        aps.append(float(average_precision_score(y[:, k], prob[:, k])) if y[:, k].any() else NAN)
    return {"macro_auc": float(np.nanmean(aucs)) if not all(math.isnan(a) for a in aucs) else NAN,
            "mAP": float(np.nanmean(aps)) if not all(math.isnan(a) for a in aps) else NAN,
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
            "subset_accuracy": float(accuracy_score(y, pred)),
            "hamming_loss": float(hamming_loss(y, pred))}


def _bootstrap(y, prob, core_fn, n_boot, seed):
    rng = np.random.default_rng(seed)
    base = core_fn(y, prob)
    samples = {k: [] for k in base}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            r = core_fn(y[idx], prob[idx])
        except Exception:
            continue
        for k, v in r.items():
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                samples[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in samples.items() if len(v) > 10}


def compute_metrics(y, prob, names, task, multi_label, threshold=0.5, bootstrap=0, seed=0):
    n = len(names)
    if multi_label:
        y = y.astype(int)
        core = lambda a, b: _multi_core(a, b, threshold)
        m = core(y, prob)
        pred = (prob >= threshold).astype(int)
        m["per_class"] = {}
        for k, name in enumerate(names):
            st = _binary_stats(y[:, k], pred[:, k], prob[:, k])
            st["f1"] = float(f1_score(y[:, k], pred[:, k], zero_division=0))
            st["average_precision"] = (float(average_precision_score(y[:, k], prob[:, k]))
                                       if y[:, k].any() else NAN)
            m["per_class"][name] = st
    else:
        y = y.astype(int)
        core = lambda a, b: _single_core(a, b, task, names)
        m = core(y, prob)
        pred = prob.argmax(1)
        m["confusion_matrix"] = confusion_matrix(y, pred, labels=range(n)).tolist()
        prec = precision_score(y, pred, labels=range(n), average=None, zero_division=0)
        rec = recall_score(y, pred, labels=range(n), average=None, zero_division=0)
        f1 = f1_score(y, pred, labels=range(n), average=None, zero_division=0)
        m["per_class"] = {}
        for k, name in enumerate(names):
            st = _binary_stats((y == k).astype(int), (pred == k).astype(int), prob[:, k])
            st.update(precision=float(prec[k]), recall=float(rec[k]), f1=float(f1[k]))
            m["per_class"][name] = st
        if task == "dr_grading":
            # clinically used binary endpoints derived from the graded output
            for key, idx in dr_endpoints(names).items():
                yb = np.isin(y, idx).astype(int)
                pb = np.isin(pred, idx).astype(int)
                m[key] = _binary_stats(yb, pb, prob[:, idx].sum(1))
                m[key]["classes"] = [names[i] for i in idx]
    m["n_images"] = int(len(y))
    if bootstrap and bootstrap > 0 and len(y) > 10:
        m["ci95"] = _bootstrap(y, prob, core, bootstrap, seed)
    return m


def print_summary(m, task, multi):
    keys = (["macro_auc", "mAP", "macro_f1", "micro_f1", "subset_accuracy"] if multi else
            ["accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa", "macro_auc"])
    if task == "dr_grading" and not multi:
        keys = ["quadratic_weighted_kappa", "referable_dr_auc"] + keys
    print(f"==== Final metrics on {m.get('eval_split')} ({m['n_images']} images) ====", flush=True)
    ci = m.get("ci95", {})
    for k in keys:
        if k in m:
            s = f"  {k:26s} {m[k]:.4f}"
            if k in ci:
                s += f"  (95% CI {ci[k][0]:.4f}-{ci[k][1]:.4f})"
            print(s, flush=True)
    for name, st in m["per_class"].items():
        print(f"  [{name}] sens {st['sensitivity']:.3f} spec {st['specificity']:.3f} "
              f"AUC {st['auc']:.3f} n+={st['support_pos']}", flush=True)


# ----------------------------------------------------------------------------- tables
def write_predictions(df, y, prob, names, multi, thr, path):
    out = pd.DataFrame({"image": df["path"].values})
    for k, name in enumerate(names):
        out[f"prob_{name}"] = prob[:, k]
    if multi:
        for k, name in enumerate(names):
            out[f"pred_{name}"] = (prob[:, k] >= thr).astype(int)
            if y is not None:
                out[f"true_{name}"] = y[:, k].astype(int)
    else:
        out["pred_idx"] = prob.argmax(1)
        out["pred_class"] = [names[i] for i in out["pred_idx"]]
        if y is not None:
            out["true_idx"] = y.astype(int)
            out["true_class"] = [names[i] for i in out["true_idx"]]
    out.to_csv(path, index=False)


# ----------------------------------------------------------------------------- plots
def plot_history(h, mon_name, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h["epoch"], h["train_loss"], label="train")
    ax[0].plot(h["epoch"], h["val_loss"], label="val")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].plot(h["epoch"], h[f"val_{mon_name}"], label=f"val {mon_name}")
    if "val_accuracy" in h:
        ax[1].plot(h["epoch"], h["val_accuracy"], label="val accuracy")
    ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_confusion(y, pred, names, path):
    n = len(names)
    cm = confusion_matrix(y, pred, labels=range(n))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(1, 2, figsize=(5 + 1.6 * n, 2.5 + 0.8 * n))
    for a, mat, title, fmt in ((ax[0], cm, "Counts", "d"), (ax[1], cmn, "Row-normalised", ".2f")):
        a.imshow(mat, cmap="Blues", vmin=0)
        a.set_xticks(range(n)); a.set_yticks(range(n))
        a.set_xticklabels(names, rotation=45, ha="right"); a.set_yticklabels(names)
        a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title(title)
        thr = mat.max() / 2 if mat.max() > 0 else 0.5
        for i in range(n):
            for j in range(n):
                a.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                       color="white" if mat[i, j] > thr else "black", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_multilabel_confusion(y, prob, names, thr, path):
    pred = (prob >= thr).astype(int)
    n = len(names)
    cols = min(4, n); rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for k, name in enumerate(names):
        a = axes[k // cols][k % cols]
        cm = confusion_matrix(y[:, k], pred[:, k], labels=[0, 1])
        a.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, cm[i, j], ha="center", va="center")
        a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.set_title(name, fontsize=9)
        a.set_xlabel("Pred"); a.set_ylabel("True")
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_roc(y, prob, names, task, multi, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for k, name in enumerate(names):
        yk = y[:, k] if multi else (y == k).astype(int)
        if len(np.unique(yk)) < 2:
            continue
        fpr, tpr, _ = roc_curve(yk, prob[:, k])
        ax.plot(fpr, tpr, lw=1.3, label=f"{name} (AUC {roc_auc_score(yk, prob[:, k]):.3f})")
    ref = dr_endpoints(names).get("referable_dr(>=moderate)") if task == "dr_grading" else None
    if ref and not multi:
        yb = np.isin(y, ref).astype(int)
        if len(np.unique(yb)) == 2:
            s = prob[:, ref].sum(1)
            fpr, tpr, _ = roc_curve(yb, s)
            ax.plot(fpr, tpr, "k--", lw=2, label=f"Referable DR (AUC {roc_auc_score(yb, s):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def make_preview(src_png, dst_tiff):
    from PIL import Image
    try:
        Image.open(src_png).convert("RGB").save(dst_tiff)
    except Exception as e:
        print(f"Could not write preview image: {e}", flush=True)


def save_contact_sheet(ds, prob, names, multi, thr, path, n_images=20):
    """The first images with their predicted classes."""
    from PIL import Image, ImageDraw, ImageFont
    n, cols, tile = min(n_images, len(ds)), 5, 256
    rows = int(math.ceil(n / cols))
    sheet = Image.new("RGB", (cols * tile, 40 + rows * (tile + 40)), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(14)
    draw.text((6, 10), f"First {n} of {len(ds)} images. {NOTICE}", "black", font)
    for i in range(n):
        x, y = i % cols * tile, 40 + i // cols * (tile + 40)
        sheet.paste(ds.pre(ds.paths[i]).resize((tile, tile)), (x, y))
        if multi:
            text = ", ".join(name for name, p in zip(names, prob[i]) if p >= thr) or "none"
        else:
            text = f"{names[prob[i].argmax()]} (p={prob[i].max():.2f})"
        draw.text((x + 4, y + tile + 2), ds.paths[i].replace("\\", "/").split("/")[-1][-32:], "black", font)
        draw.text((x + 4, y + tile + 20), text[:36], "black", font)
    sheet.save(path, compression="tiff_lzw")


# ----------------------------------------------------------------------------- Grad-CAM
def save_gradcam(model, ds, device, names, multi, n_samples, path):
    import torch
    import torch.nn.functional as F
    try:
        n = min(n_samples, len(ds))
        if n == 0:
            return
        idx = np.linspace(0, len(ds) - 1, n).astype(int)
        store = {}

        def fwd_hook(_, __, out):
            store["act"] = out
            out.register_hook(lambda g: store.__setitem__("grad", g))

        h = model.layer4.register_forward_hook(fwd_hook)
        model.eval()
        mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
        cols = min(4, n); rows = int(math.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols * 2, figsize=(5 * cols, 2.6 * rows), squeeze=False)
        for j, i in enumerate(idx):
            x, t, _ = ds[i]
            x = x.unsqueeze(0).to(device).requires_grad_(True)
            logits = model(x)
            cls = int(logits.argmax(1))
            model.zero_grad(set_to_none=True)
            logits[0, cls].backward()
            w = store["grad"].mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * store["act"]).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            img = np.clip(x[0].detach().cpu().permute(1, 2, 0).numpy() * std + mean, 0, 1)
            r, c = divmod(j, cols)
            axes[r][2 * c].imshow(img); axes[r][2 * c].axis("off")
            true = ""
            if ds.labelled and not multi:
                true = f"true {names[int(t)]}\n"
            axes[r][2 * c].set_title(f"{true}pred {names[cls]}", fontsize=7)
            axes[r][2 * c + 1].imshow(img); axes[r][2 * c + 1].imshow(
                cam.detach().cpu().numpy(), cmap="jet", alpha=0.45)
            axes[r][2 * c + 1].axis("off")
        for j in range(n, rows * cols):
            r, c = divmod(j, cols)
            axes[r][2 * c].axis("off"); axes[r][2 * c + 1].axis("off")
        h.remove()
        fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
        print(f"Saved Grad-CAM to {path}", flush=True)
    except Exception as e:
        print(f"Grad-CAM failed (non-fatal): {e}", flush=True)
