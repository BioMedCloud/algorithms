#!/usr/bin/env python3
"""ResNet-50 for fundus images: DR grading and diabetic eye-disease classification.

Same calling convention as the other algorithms in this repo:

    python run.py --config '<JSON>' --input-dir-path <in> --output-dir-path <out>

Inside the batch base image, the base CMD calls this script with /input and /output.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from common import report_progress, set_seed, parse_config
from data import discover_dataset, discover_predict_images
from engine import train, predict, load_checkpoint


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config", type=str, required=True, help="Configuration in JSON")
    parser.add_argument("--input-dir-path", type=str, required=True, help="Input directory path")
    parser.add_argument("--output-dir-path", type=str, required=True, help="Output directory path")
    args = parser.parse_args()

    raw = json.loads(args.config) if args.config.strip() else {}
    print(f"Running computation for config: \n{raw}", flush=True)
    print(f"Input directory path is: {args.input_dir_path}", flush=True)
    print(f"Output directory path is: {args.output_dir_path}", flush=True)
    print("running resnet50 algorithm.", flush=True)

    cfg = parse_config(raw)
    in_dir = Path(args.input_dir_path).resolve()
    out_dir = Path(args.output_dir_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save the fully-resolved config (with defaults) for reproducibility.
    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    set_seed(cfg["seed"])
    report_progress(2)
    t0 = time.time()

    if cfg["mode"] == "train":
        ds = discover_dataset(in_dir, cfg)
        ds.splits.to_csv(out_dir / "data_split.csv", index=False)
        train(ds, cfg, out_dir)
    elif cfg["mode"] == "predict":
        mp, ckpt, cfg = load_checkpoint(cfg, in_dir)
        items = discover_predict_images(in_dir, cfg)
        predict(items, cfg, in_dir, out_dir, mp, ckpt)
    else:
        print(f"Unknown mode: {cfg['mode']}", flush=True)
        sys.exit(1)

    print(f"Finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    report_progress(100)


if __name__ == "__main__":
    main()
