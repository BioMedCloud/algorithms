#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from shutil import copy
from typing import cast

import numpy as np
from smlm_localize import *


BYTES_PER_PIXEL = 48  # 36 B of detection fields + input copies and headroom, measured on 256x256 and 512x512 frames


def container_memory_bytes():
    """cgroup v2/v1 memory limit of the container, else the physical memory."""
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = Path(f).read_text().strip()
            if v.isdigit() and int(v) < 1 << 60:
                return int(v)
        except OSError:
            pass
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def choose_batch_size(requested, h, w, max_batch=2000, min_batch=100, budget_fraction=0.6):
    if requested > 0:
        return requested
    budget = float(os.environ.get("FRAME_BATCH_MEMORY_BYTES", 0)) or budget_fraction * container_memory_bytes()
    return int(max(min_batch, min(max_batch, budget // (BYTES_PER_PIXEL * h * w))))


def main():
    # There's no need for allowing abbreviation, for now.
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--config", type=str, required=True, help="Configuration in JSON"
    )
    parser.add_argument(
        "--input-dir-path", type=str, required=True, help="Input directory path"
    )
    parser.add_argument(
        "--output-dir-path", type=str, required=True, help="Output directory path"
    )
    args = parser.parse_args()

    # Run actual computation.
    print(f"Running computation for config: \n{json.loads(args.config)}", flush=True)
    print(f"Input directory path is: {args.input_dir_path}", flush=True)
    print(f"Output directory path is: {args.output_dir_path}", flush=True)
    print(f"running two_d_Gaussian algorithm.", flush=True)
    # Parse config JSON
    config = json.loads(args.config)

    # -----------------------------
    # Required parameter
    # -----------------------------
    pixel_size = float(config["pixel_size"])

    # -----------------------------
    # Optional parameters
    # -----------------------------
    psf_sigma = float(config.get("psf_sigma", 2.0))
    false_positive_rate = float(config.get("false_positive_rate", 1e-9))
    subregion_size = int(config.get("subregion_size", 11))

    # NOTE: NA / wavelength are OPTIONAL now (do not default them if you want to detect "not provided")
    numerical_aperture = config.get("na", None)
    wavelength = config.get("wavelength", None)

    amplify_factor = int(config.get("amplify_factor", 10))
    sr_rendering_sigma = float(config.get("super_resolution_image_rendering_sigma", 2.0))
    contrast_stretching_percentile = int(config.get("contrast_stretching_percentile", 99))

    # gain/offset: optional user inputs
    gain = config.get("gain", None)
    offset = config.get("offset", None)

    # Cast if provided
    numerical_aperture = float(numerical_aperture) if numerical_aperture is not None else None
    wavelength = float(wavelength) if wavelength is not None else None
    gain = float(gain) if gain is not None else None
    offset = float(offset) if offset is not None else None

    # -----------------------------
    # Internal fixed parameters
    # -----------------------------
    min_pixels = 5
    max_pixels = 15
    min_distance = 8
    batch_size = 2000
    learning_rates = [10, 1, 0.01, 0.01, 0.1]
    niter = 200
    gamma = 2

    # Output directory
    out_dir = Path(args.output_dir_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # Load data (only needed if we must estimate gain/offset)
    # -----------------------------
    # raw_dir = args.input_dir_path
    # stream = make_stream_from_folder(raw_dir)
    # -----------------------------
    # Load data (support folder or zip from config["raw_dir"])
    # -----------------------------
    raw_dir = config.get("raw_dir", args.input_dir_path)
    
    # If raw_dir is a relative path, resolve it against input-dir-path
    raw_dir_path = Path(raw_dir)
    if not raw_dir_path.is_absolute():
        raw_dir_path = Path(args.input_dir_path) / raw_dir_path
    
    raw_dir = prepare_raw_dir(str(raw_dir_path))
    print(f"Resolved raw_dir is: {raw_dir}", flush=True)
    
    stream = make_stream_from_folder(raw_dir)

    # Decide gain/offset using your rules:
    # 1) If BOTH gain and offset provided -> use them
    # 2) Else if gain/offset not provided AND (NA and wavelength provided) -> estimate
    # 3) Else -> fallback to gain=1, offset=100

    if gain is not None and offset is not None:
        # Rule 1
        pass
    else:
        # gain/offset not fully provided
        if (numerical_aperture is not None) and (wavelength is not None):
            # Rule 2: estimate from a small sample of frames
            try:
                images = stream.get_frames(100)
            except Exception as e:
                print(f"Failed to grab 100 frames of images: {e}")
                images = stream.get_frames(1)

            gain, offset = Gain_est(
                images,
                NA=numerical_aperture,
                wavelength=wavelength,
                pixel_size=pixel_size,
            )
        else:
            # Rule 3
            gain, offset = 1.0, 100.0

    print(f"gain: {gain}, offset: {offset}")

    stream.post_process = lambda frames: dynamic_post_process(frames, offset, gain)

    # `get_frames` returns an ndarray; cast so the type checker knows `shape` exists.
    temp_img = cast(np.ndarray, stream.get_frames(1))
    z, h, w = temp_img.shape
    imgsz = [h, w]
    # Crop subregions
    stream.reset()

    progress = 5
    try:
        subprocess.run(
            ["/app/report_progress.py", str(progress)],
            check=False,
            capture_output=False,
            text=True
        )
    except Exception as e:
        print(f"Failed to report progress: {e}")

    # Choose the frame batch from the frame size and the container memory limit, instead of a fixed 2000.
    # The detection step keeps about 36 bytes per pixel per frame in Taichi fields (cropsubregion_2d.py), so the
    # batch is capped at budget / (BYTES_PER_PIXEL * h * w). frame_batch_size > 0 in the config overrides it.
    batch_size = choose_batch_size(int(config.get("frame_batch_size", 0)), h, w)
    print(f"Frame batch size: {batch_size}", flush=True)

    all_sub = crop_subregion(
        stream,
        boxsz=subregion_size,
        false_positive_rate=false_positive_rate,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        min_distance=min_distance,
        batch_size=batch_size,
    )

    progress = 30
    try:
        subprocess.run(
            ["/app/report_progress.py", str(progress)],
            check=False,
            capture_output=False,
            text=True
        )
    except Exception as e:
        print(f"Failed to report progress: {e}")

    # Localize per batch
    all_results = []
    for i in range(len(all_sub["subregions"])):
        subregions = all_sub["subregions"][i]
        coordinates = all_sub["coordinates"][i]

        res = localize_2D(
            subregions,
            coordinates,
            PSFSigma_initial=psf_sigma,
            niter=niter,
            learning_rates=learning_rates,
        )
        all_results.append(res)

        # Adjust frame indices to global frame count
        all_sub["frame_index"][i] += batch_size * i
        print("localized batch", i)

    progress = 60
    # subprocess.run(["/app/report_progress.py", str(progress)], capture_output=False, text=True)

    # Drift correction
    locations = [r["localizations"].copy() for r in all_results]
    drift, localizations = drift_correcting(
        locations,
        imgsz,
        gradian_descent_iterations=50,
        gradian_descent_learning_rate=0.001,
    )
    plt.plot(drift[:, 0])
    plt.plot(drift[:, 1])
    drift_plot_path = out_dir / "drift_plot.png"
    plt.savefig(drift_plot_path, dpi=300, bbox_inches="tight", pad_inches=0)
    print(f"Saved drift plot to {drift_plot_path}")

    progress = 90
    try:
        subprocess.run(
            ["/app/report_progress.py", str(progress)],
            check=False,
            capture_output=False,
            text=True
        )
    except Exception as e:
        print(f"Failed to report progress: {e}")
    # Flatten & export
    flat = concat_localization_outputs(all_results, all_sub)

    # TODO: implement rejection using args.rejection_threshold
    reject_criteria = np.zeros(len(localizations), dtype=bool)
    filtered_localizations = localizations[~reject_criteria]
    filtered_sublocalizations = flat["sub_localizations"][~reject_criteria]
    filtered_frame_index = flat["frame_index"][~reject_criteria]
    filtered_LLR = flat["LLR"][~reject_criteria]
    filtered_intensity = flat["intensity"][~reject_criteria]
    filtered_background = flat["background"][~reject_criteria]

    df = pd.DataFrame(
        {
            "x": filtered_localizations[:, 0] * pixel_size,
            "y": filtered_localizations[:, 1] * pixel_size,
            "sub_x": filtered_sublocalizations[:, 0] * pixel_size,
            "sub_y": filtered_sublocalizations[:, 1] * pixel_size,
            "frame": filtered_frame_index.flatten(),
            "LLR": filtered_LLR.flatten(),
            "intensity": filtered_intensity.flatten(),
            "background": filtered_background.flatten(),
        }
    )
    csv_path = out_dir / "coordinates.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} localizations to {csv_path}")

    # SR visualization
    sr_img = SR_visualize(
        filtered_localizations,
        imgsz,
        amplify_factor=amplify_factor,
        SR_rendering_sigma=sr_rendering_sigma,
        contrast_stretching_percentile=contrast_stretching_percentile,
        gamma=gamma,
    )

    plt.imshow(sr_img, cmap="hot", vmax=256, origin="lower")
    plt.axis("off")
    tiff_path = out_dir / "preview_image.tiff"
    plt.savefig(tiff_path, dpi=300, bbox_inches="tight", pad_inches=0)
    print(f"Saved SR image to {tiff_path}")

    # TODO: insert the progress report
    progress = 100
    try:
        subprocess.run(
            ["/app/report_progress.py", str(progress)],
            check=False,
            capture_output=False,
            text=True
        )
    except Exception as e:
        print(f"Failed to report progress: {e}")


if __name__ == "__main__":
    main()
