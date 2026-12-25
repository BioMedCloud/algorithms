#!/usr/bin/env python3
"""Spleen segmentation in CT images with TotalSegmentator (task `total`, class `spleen`).

Same calling convention as the other algorithms in this repo:

    python run.py --config '<JSON>' --input-dir-path <in> --output-dir-path <out>

For research use only. Not for clinical diagnosis.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from cases import find_cases, load_image, load_reference
from metrics import dice, hd95, summarize, volume_ml
from preview import draw_case, save_contact_sheet
from report import report_progress, write_csv, write_json
from segment import check_weights, model_info, segment_spleen


def parse_args():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config", type=str, required=True, help="Configuration in JSON")
    parser.add_argument("--input-dir-path", type=Path, required=True, help="Input directory path")
    parser.add_argument("--output-dir-path", type=Path, required=True, help="Output directory path")
    return parser.parse_args()


def process_case(case, out_dir):
    """Segment one CT image, save the mask, and return the row of the result table and the preview."""
    image = load_image(case.image)
    row = {"case": case.name, "shape": "x".join(map(str, image.shape)),
           "spacing_mm": "x".join(f"{s:.4g}" for s in image.header.get_zooms()[:3])}

    start = time.perf_counter()
    mask = segment_spleen(image, out_dir / "masks" / f"{case.name}_spleen.nii.gz")
    row["segmentation_seconds"] = round(time.perf_counter() - start, 2)
    row["volume_ml"] = volume_ml(mask, image)

    reference = None
    if case.label:
        reference = load_reference(case.label, image)
        row["reference_volume_ml"] = volume_ml(reference, image)
        row["dice"] = dice(mask, reference)
        row["hd95_mm"] = hd95(mask, reference, image.header.get_zooms()[:3])
    return row, draw_case(case.name, image, mask, reference, row.get("dice"))


def main():
    args = parse_args()
    config = json.loads(args.config) if args.config.strip() else {}
    preview_cases = int(config.get("preview_cases", 12))
    if not 1 <= preview_cases <= 50:
        sys.exit("preview_cases must be between 1 and 50.")

    out_dir = args.output_dir_path
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "previews").mkdir(exist_ok=True)

    check_weights()
    cases = find_cases(args.input_dir_path)
    print(f"Found {len(cases)} CT images, {sum(c.label is not None for c in cases)} with a reference mask.", flush=True)
    report_progress(2)

    rows, tiles = [], []
    for i, case in enumerate(cases):
        # One unreadable image must not discard the results of the others. The failure is kept in the table.
        try:
            row, tile = process_case(case, out_dir)
            row["status"] = "ok"
            tile.save(out_dir / "previews" / f"{case.name}.png")
            if len(tiles) < preview_cases:
                tiles.append(tile)
        except Exception as e:
            traceback.print_exc()
            row = {"case": case.name, "status": "failed", "error": f"{type(e).__name__}: {e}"}
            if case.label:
                row["dice"] = 0.0
        rows.append(row)
        print(f"[{i + 1}/{len(cases)}] {row}", flush=True)
        report_progress(2 + 96 * (i + 1) // len(cases))

    write_csv(rows, out_dir / "segmentation_results.csv")
    info = model_info()
    info["config"] = {"preview_cases": preview_cases}
    write_json(info, out_dir / "model_info.json")
    if any(c.label for c in cases):
        summary = summarize(rows)
        write_json(summary, out_dir / "metrics.json")
        print(f"Summary: {json.dumps(summary)}", flush=True)
    if all(row["status"] == "failed" for row in rows):
        sys.exit("Every image failed. See the errors above.")
    save_contact_sheet(tiles, len(cases), out_dir)
    report_progress(100)


if __name__ == "__main__":
    main()
