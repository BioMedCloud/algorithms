"""Write the result files and report the progress."""
import csv
import json
import os
import subprocess

REPORT_SCRIPT = "/app/report_progress.py"
COLUMNS = ["case", "status", "volume_ml", "reference_volume_ml", "dice", "hd95_mm", "shape", "spacing_mm",
           "segmentation_seconds", "error"]


def report_progress(progress):
    """Tell the batch base image the percentage. Does nothing outside the image."""
    if os.path.exists(REPORT_SCRIPT):
        subprocess.run([REPORT_SCRIPT, str(int(progress))], check=False)


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_json(data, path):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
