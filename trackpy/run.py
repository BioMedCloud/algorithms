#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Author: Henry Shen <hshen14@stevens.edu>
"""Find and track particles in TIFF movies with trackpy 0.7."""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import trackpy as tp
from PIL import Image, ImageDraw

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)            # a JSON string
parser.add_argument("--input-dir-path", type=Path, required=True)
parser.add_argument("--output-dir-path", type=Path, required=True)
args = parser.parse_args()


def progress(percent):
    if Path("/app/report_progress.py").exists():
        subprocess.run([sys.executable, "/app/report_progress.py", str(int(percent))])


# 1. Read the parameters and check them.
config = json.loads(args.config or "{}")
try:
    diameter = int(config.get("diameter", 11))
    search_range = float(config.get("search_range", 5.0))
    minmass = float(config.get("minmass", 1000))
    memory = int(config.get("memory", 3))
    min_length = int(config.get("min_track_length", 10))
except (TypeError, ValueError) as e:
    sys.exit(f"Invalid parameter: {e}")
if diameter % 2 == 0:
    diameter += 1                                         # trackpy needs an odd diameter
if not (3 <= diameter <= 101 and 0.5 <= search_range <= 100 and minmass >= 0
        and 0 <= memory <= 100 and min_length >= 1):
    sys.exit("A parameter is out of range; see config.json.")

# 2. Find the input files. A ZIP can contain folders, so search in all of them.
files = sorted(p for p in args.input_dir_path.rglob("*")
               if p.is_file() and p.suffix.lower() in (".tif", ".tiff"))
if not files:
    sys.exit("The input has no TIFF files.")

tp.quiet()
tables, first_movie = [], None
for i, path in enumerate(files):
    movie = tifffile.imread(path)
    if movie.ndim == 2:
        movie = movie[np.newaxis]
    if movie.ndim != 3:
        sys.exit(f"{path.name}: expected (frames, height, width), got shape {movie.shape}.")
    # 3. Locate, link and filter. processes=1 keeps the result reproducible.
    found = tp.batch(movie, diameter, minmass=minmass or None, processes=1)
    if len(found):
        linked = tp.link(found, search_range, memory=memory)
        linked = tp.filter_stubs(linked, min_length).reset_index(drop=True)
    else:
        linked = pd.DataFrame(columns=["frame", "particle", "x", "y"])
    linked["file"] = str(path.relative_to(args.input_dir_path))
    tables.append(linked)
    if first_movie is None:
        first_movie = movie
    progress(95 * (i + 1) // len(files))

# 4. Write one CSV file with the results and a preview picture.
tracks = pd.concat(tables, ignore_index=True)
if len(files) > 1:                                        # particle ids unique across movies
    tracks["particle"] = tracks.groupby(["file", "particle"], sort=True).ngroup()
tracks = tracks.sort_values(["particle", "frame"])
cols = ["particle", "frame", "x", "y"] + [c for c in ("mass", "size", "ecc", "signal") if c in tracks]
cols += ["file"] if len(files) > 1 else []
args.output_dir_path.mkdir(parents=True, exist_ok=True)
tracks[cols].to_csv(args.output_dir_path / "tracks.csv", index=False)

# Preview: maximum projection of the first movie with the tracks drawn on it.
proj = first_movie.max(axis=0).astype(float)
scaled = 255 * (proj - proj.min()) / max(np.ptp(proj), 1e-9)
preview = Image.fromarray(scaled.astype(np.uint8)).convert("RGB")
draw = ImageDraw.Draw(preview)
first = tracks[tracks["file"] == str(files[0].relative_to(args.input_dir_path))]
for _, t in first.groupby("particle"):
    pts = list(zip(t["x"], t["y"]))
    if len(pts) > 1:
        draw.line(pts, fill=(255, 0, 0), width=1)
preview.save(args.output_dir_path / "preview_image.tiff")
progress(100)
