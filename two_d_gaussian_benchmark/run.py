#!/usr/bin/env python3
import argparse
import json
import subprocess
import time
from pathlib import Path
from shutil import copy
import os
from smlm_localize import *
import sys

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
    config = json.loads(args.config)
    psf_sigma = float(config["psf_sigma"])
    subregion_size = int(config.get("subregion_size", 11))
    intensity_threshold = float(config.get("intensity_threshold", 25))
    distance_threshold = float(config.get("distance_threshold", 5))
    amplify_factor = int(config.get("amplify_factor", 10))
    sr_rendering_sigma = float(config.get("super_resolution_image_rendering_sigma", 0.3))
    contrast_stretching_percentile = float(config.get("contrast_stretching_percentile", 99))


    # New optional parameters
    false_positive_rate =1e-9
    min_pixels = 5
    max_pixels = 15
    min_distance = 8
    batch_size = 2000
    psf_sigma_initial = 2.0
    learning_rates = [10, 1, 0.01, 0.01, 0.1]
    niter = 200
    gamma = 2
    # Optional camera calibration
    camera_gain_map = None
    camera_var_map = None
    out_dir = Path(args.output_dir_path)
    out_dir.mkdir(parents=True, exist_ok=True)


    # load the data and start the program
    raw_dir = args.input_dir_path
    init_taichi("cuda")
    stream = make_stream_from_folder(raw_dir)
    temp_img = stream.get_frames(1)
    z, h, w = temp_img.shape
    imgsz = [h, w]
    # Crop subregions
    stream.reset()

    progress = 5
    # # Locate report_progress.py (relative to this script)
    # reporter = Path(__file__).resolve().parents[2] / "common" / "report_progress.py"
    # if reporter.exists():
    #     subprocess.run(
    #         [sys.executable, str(reporter), str(progress)],
    #         check=False
    #     )
    # else:
    #     print(f"Progress: {progress}%", flush=True)
    # subprocess.run(["/app/report_progress.py", str(progress)], capture_output=False, text=True)


    all_sub = crop_subregion(
        stream,
        boxsz=subregion_size,
        camera_gain_map=camera_gain_map,
        camera_var_map=camera_var_map,
        false_positive_rate=false_positive_rate,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        min_distance=min_distance,
        batch_size=batch_size,
    )

    progress = 30
    # subprocess.run(["/app/report_progress.py", str(progress)], capture_output=False, text=True)

    # Localize per batch
    all_results = []
    for i in range(len(all_sub["subregions"])):
        subregions = all_sub["subregions"][i]
        coordinates = all_sub["coordinates"][i]
        sCMOS_noise_factor = all_sub["sCMOS_noise_factor"][i]

        res = localize_2D(
            subregions,
            coordinates,
            PSFSigma_initial = psf_sigma_initial,
            sCMOS_noise_factor = sCMOS_noise_factor,
            niter = niter,
            learning_rates = learning_rates,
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
    # subprocess.run(["/app/report_progress.py", str(progress)], capture_output=False, text=True)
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
    csv_path = out_dir / "coordinates.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} localizations to {csv_path}")

    # SR visualization
    sr_img = SR_visualize(
        filtered_localizations,
        imgsz,
        amplify_factor = amplify_factor,
        SR_rendering_sigma = sr_rendering_sigma,
        contrast_stretching_percentile = contrast_stretching_percentile,
        gamma = gamma,
    )
    
    plt.imshow(sr_img, cmap="hot", vmax=256, origin="lower")
    plt.axis("off")
    tiff_path = out_dir / "preview_image.tiff"
    plt.savefig(tiff_path, dpi=300, bbox_inches="tight", pad_inches=0)
    print(f"Saved SR image to {tiff_path}")  

    # TODO: insert the progress report  
    progress = 100
    # subprocess.run(["/app/report_progress.py", str(progress)], capture_output=False, text=True)


if __name__ == "__main__":
    main()
