"""
SMLM localization pipeline (CLI/argparse version)

Mandatory:
  --raw_dir              Folder containing raw TIFF frames

Optional:
  --scmos_mat             .mat file with ccdoffset_ch1, gain_ch1, ccdvar_ch1
  --boxsz                 subregion crop size
  --false_positive_rate   emitter detection FPR
  --min_pixels            min cluster size
  --max_pixels            max cluster size
  --min_distance          min distance between emitters
  --batch_size            frames per batch for cropping/localization

  --psf_sigma_initial     initial PSF sigma
  --learning_rates        list for [I, bg, x, y, z] (even if 2D, keep signature)
  --niter                 max GD iterations

  --rejection_threshold   TODO placeholder (kept for future)

  --amplify_factor
  --sr_rendering_sigma
  --contrast_percentile
  --gamma

Outputs:
  --out_dir (default: output/)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Callable, Optional, Dict, Any, List

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import pandas as pd
import taichi as ti

import utilities.image_stream as image_stream
from utilities.image_stream import ImageStream
from cropsubregion import cropsubregion_statistic
from localization import localize_2D
from drift_correction_gradient_descent import drift_correcting
from SR_visualization import SR_visualize


import argparse, json, os
from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict

@dataclass
class Config:
    # Mandatory
    raw_dir: str

    # Optional (defaults match your current code usage)
    scmos_mat: str = "input/sCMOS_calibration_ast.mat"
    boxsz: int = 11
    false_positive_rate: float = 1e-10
    min_pixels: int = 5
    max_pixels: int = 15
    min_distance: int = 15
    batch_size: int = 2000

    psf_sigma_initial: float = 2.0
    learning_rates: List[float] = field(default_factory=lambda: [10, 1, 0.01, 0.01, 0.1])
    niter: int = 200
    rejection_threshold: Optional[float] = None  # TODO placeholder

    amplify_factor: int = 10
    sr_rendering_sigma: float = 2.0
    contrast_percentile: float = 99.0
    gamma: float = 0.8

    out_dir: str = "output"
    imgsz: List[int] = field(default_factory=lambda: [256, 256])
    taichi_arch: str = "cuda"

    show_debug_subregions: bool = False
    debug_subregions_n: int = 5
    save_sr_png: bool = True
    sr_png_name: str = "SR_image_contrast.png"
    csv_name: str = "2d_particles.csv"
    drift_plot_name: str = "drift_plot.png"


def parse_config_only() -> str:
    p = argparse.ArgumentParser(
        prog="smlm_localize",
        description="JSON-only SMLM localization pipeline"
    )
    p.add_argument("--config", type=str, default=None, help="Path to config.json")
    args = p.parse_args()

    # Allow env var too (very useful in Docker/AWS Batch)
    if "CONFIG_PATH" in os.environ:
        return os.environ["CONFIG_PATH"]
    if args.config:
        return args.config

    raise SystemExit("ERROR: Provide config via --config config.json or set CONFIG_PATH.")


def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    if "raw_dir" not in data or not data["raw_dir"]:
        raise ValueError("Config must contain non-empty 'raw_dir'")

    # Merge JSON onto defaults via dataclass construction
    return Config(**data)

# ----------------------------
# Helpers
# ----------------------------
def dynamic_post_process(frames: np.ndarray, offset: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Apply offset and gain correction."""
    frames = np.array(frames, dtype=np.float32)
    offset = np.asarray(offset, dtype=np.float32)
    gain = np.asarray(gain, dtype=np.float32)

    if offset.shape not in [(1,), frames.shape[1:]]:
        raise ValueError(
            f"Offset shape {offset.shape} must be scalar or match (H,W)={frames.shape[1:]}"
        )
    if gain.shape not in [(1,), frames.shape[1:]]:
        raise ValueError(
            f"Gain shape {gain.shape} must be scalar or match (H,W)={frames.shape[1:]}"
        )

    return (frames - offset) / gain


def load_scmos_calibration(mat_path: str) -> Dict[str, np.ndarray]:
    cal = loadmat(mat_path)
    # Required keys
    for k in ("ccdoffset_ch1", "gain_ch1", "ccdvar_ch1"):
        if k not in cal:
            raise KeyError(f"Calibration MAT missing variable '{k}' in {mat_path}")
    return {
        "offset": cal["ccdoffset_ch1"],
        "gain": cal["gain_ch1"],
        "var": cal["ccdvar_ch1"],
    }


def init_taichi(preferred: str) -> None:
    """Initialize Taichi exactly once. Try preferred arch, fall back to CPU if needed."""
    try:
        if preferred == "cuda":
            ti.init(arch=ti.cuda)
            print("Using CUDA (GPU)")
        else:
            ti.init(arch=ti.cpu)
            print("Using CPU")
    except Exception as e:
        print("Taichi init failed for preferred arch; falling back to CPU.")
        print("Reason:", e)
        ti.init(arch=ti.cpu)
        print("Using CPU")


def make_stream_from_folder(raw_dir: str) -> ImageStream:
    raw_dir = Path(raw_dir)
    files = image_stream.search_numbered_files_in_folder(str(raw_dir), extensions=["tif", "tiff"])
    if len(files) == 0:
        raise FileNotFoundError(f"No TIFF files found in folder: {raw_dir}")

    streams = [image_stream.from_file(str(raw_dir / file)) for file in files]
    return image_stream.merge(streams)


def crop_subregion(
    stream: ImageStream,
    *,
    boxsz: int,
    camera_gain_map=None,
    camera_var_map=None,
    false_positive_rate: float = 1e-10,
    min_pixels: int = 5,
    max_pixels: int = 15,
    min_distance: int = 15,
    batch_size: int = 2000,
    on_progress_updated: Optional[Callable[[float], None]] = None,
) -> Dict[str, List[np.ndarray]]:
    """
    Iterate through frames, detect emitters, crop subregions, return lists per batch.
    """
    result_coordinates = []
    result_subregions = []
    result_sCMOS_noise_factor = []
    result_frame_index = []

    if on_progress_updated:
        on_progress_updated(0.0)
        total_frames = len(stream)
    else:
        total_frames = None

    processed = 0
    while not stream.ended:
        images = stream.get_frames(batch_size)
        if len(images) == 0:
            break

        res = cropsubregion_statistic(
            images,
            camera_gain_map=camera_gain_map,
            camera_var_map=camera_var_map,
            boxsz=boxsz,
            false_positive_rate=false_positive_rate,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            min_distance=min_distance,
            max_emitters_per_frame=200,
            background_estimation_mask_size=11,
            boundary_distance=10,
        )

        print("number of subregions =", res["subregions"].shape[0])

        result_coordinates.append(res["coordinates"])
        result_subregions.append(res["subregions"])
        result_sCMOS_noise_factor.append(np.sqrt(res["var"]) / res["gain"])
        result_frame_index.append(res["frame_index"])

        processed += len(images)
        if on_progress_updated and total_frames:
            on_progress_updated(processed / total_frames)

    if on_progress_updated:
        on_progress_updated(1.0)

    return {
        "subregions": result_subregions,
        "sCMOS_noise_factor": result_sCMOS_noise_factor,
        "frame_index": result_frame_index,
        "coordinates": result_coordinates,
    }


def show_debug_subregions(subregions: np.ndarray, n: int = 5) -> None:
    n = min(n, subregions.shape[0])
    fig, axes = plt.subplots(1, n, figsize=(2 * n, 4))
    if n == 1:
        axes = [axes]
    for i in range(n):
        axes[i].imshow(subregions[i], cmap="gray")
        axes[i].axis("off")
    plt.tight_layout()
    plt.show()


def concat_localization_outputs(
    all_results: List[Dict[str, Any]],
    all_subregion_results: Dict[str, List[np.ndarray]],
) -> Dict[str, np.ndarray]:
    """Flatten per-batch results into single arrays."""
    all_sub_localizations = np.empty((0, all_results[0]["sublocalizations"].shape[1]))
    all_LLR = np.empty((0, 1))
    all_intensity = np.empty((0, 1))
    all_background = np.empty((0, 1))
    all_frame_index = np.empty((0, 1))

    for i in range(len(all_results)):
        intensity_i = all_results[i]["intensities"].reshape(-1, 1)
        background_i = all_results[i]["background"].reshape(-1, 1)
        LLR_i = all_results[i]["loglikelihood_ratio"].reshape(-1, 1)

        all_intensity = np.concatenate((all_intensity, intensity_i), axis=0)
        all_background = np.concatenate((all_background, background_i), axis=0)
        all_LLR = np.concatenate((all_LLR, LLR_i), axis=0)

        all_sub_localizations = np.concatenate(
            (all_sub_localizations, all_results[i]["sublocalizations"]), axis=0
        )

        frame_index_i = all_subregion_results["frame_index"][i].reshape(-1, 1)
        all_frame_index = np.concatenate((all_frame_index, frame_index_i), axis=0)

    return {
        "sub_localizations": all_sub_localizations,
        "LLR": all_LLR,
        "intensity": all_intensity,
        "background": all_background,
        "frame_index": all_frame_index,
    }


# ----------------------------
# Main pipeline
# ----------------------------
def main() -> None:
    cfg_path = parse_config_only()
    cfg = load_config(cfg_path)

    raw_dir = cfg.raw_dir
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Taichi init
    init_taichi(cfg.taichi_arch)

    # Stream
    stream = make_stream_from_folder(raw_dir)
    # Optional camera calibration
    camera_gain_map = None
    camera_var_map = None
    if cfg.scmos_mat:
        cal = load_scmos_calibration(cfg.scmos_mat)
        camera_offset_map = cal["offset"]
        camera_gain_map = cal["gain"]
        camera_var_map = cal["var"]
        stream.post_process = lambda frames: dynamic_post_process(frames, camera_offset_map, camera_gain_map)
        print(f"Loaded sCMOS calibration from: {cfg.scmos_mat}")

    # Crop subregions
    stream.reset()
    all_sub = crop_subregion(
        stream,
        boxsz=cfg.boxsz,
        camera_gain_map=camera_gain_map,
        camera_var_map=camera_var_map,
        false_positive_rate=cfg.false_positive_rate,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
        min_distance=cfg.min_distance,
        batch_size=cfg.batch_size,
    )

    # Debug show a few subregions
    if cfg.show_debug_subregions and len(all_sub["subregions"]) > 0:
        show_debug_subregions(all_sub["subregions"][0], n=cfg.debug_subregions_n)

    # Localize per batch
    all_results = []
    for i in range(len(all_sub["subregions"])):
        subregions = all_sub["subregions"][i]
        coordinates = all_sub["coordinates"][i]
        sCMOS_noise_factor = all_sub["sCMOS_noise_factor"][i]

        res = localize_2D(
            subregions,
            coordinates,
            PSFSigma_initial=cfg.psf_sigma_initial,
            sCMOS_noise_factor=sCMOS_noise_factor,
            niter=cfg.niter,
            learning_rates=cfg.learning_rates,
        )
        all_results.append(res)

        # Adjust frame indices to global frame count
        all_sub["frame_index"][i] += cfg.batch_size * i
        print("localized batch", i)

    # Drift correction
    imgsz = cfg.imgsz
    locations = [r["localizations"].copy() for r in all_results]
    drift, localizations = drift_correcting(
        locations,
        imgsz,
        gradian_descent_iterations=50,
        gradian_descent_learning_rate=0.001,
    )

    plt.plot(drift[:, 0])
    plt.plot(drift[:, 1])
    drift_plot_path = out_dir / cfg.drift_plot_name
    plt.savefig(drift_plot_path, dpi=300, bbox_inches="tight", pad_inches=0)
    print(f"Saved drift plot to {drift_plot_path}")

    # Flatten & export
    flat = concat_localization_outputs(all_results, all_sub)

    reject_criteria = np.zeros(len(localizations), dtype=bool)  # TODO: implement rejection using args.rejection_threshold
    filtered_localizations = localizations[~reject_criteria]
    filtered_sublocalizations = flat["sub_localizations"][~reject_criteria]
    filtered_frame_index = flat["frame_index"][~reject_criteria]
    filtered_LLR = flat["LLR"][~reject_criteria]
    filtered_intensity = flat["intensity"][~reject_criteria]
    filtered_background = flat["background"][~reject_criteria]

    df = pd.DataFrame(
        {
            "x": filtered_localizations[:, 0],
            "y": filtered_localizations[:, 1],
            "sub_x": filtered_sublocalizations[:, 0],
            "sub_y": filtered_sublocalizations[:, 1],
            "frame": filtered_frame_index.flatten(),
            "LLR": filtered_LLR.flatten(),
            "intensity": filtered_intensity.flatten(),
            "background": filtered_background.flatten(),
        }
    )
    csv_path = out_dir / cfg.csv_name
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} localizations to {csv_path}")

    # SR visualization
    sr_img = SR_visualize(
        filtered_localizations,
        imgsz,
        amplify_factor=cfg.amplify_factor,
        SR_rendering_sigma=cfg.sr_rendering_sigma,
        contrast_stretching_percentile=cfg.contrast_percentile,
        gamma=cfg.gamma,
    )
    plt.imshow(sr_img, cmap="hot", vmax=256, origin="lower")
    plt.axis("off")

    if cfg.save_sr_png:
        png_path = out_dir / cfg.sr_png_name
        plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0)
        print(f"Saved SR image to {png_path}")

    # plt.show()


if __name__ == "__main__":
    main()
