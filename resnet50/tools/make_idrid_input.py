"""Make an input zip for predict mode from the images of IDRiD that are used (keep = 1).

Without --count: the 507 images of the external test and labels.csv, so that the metrics are computed too.
With --count: only for measuring time. Images are drawn with a fixed seed, have no labels, and are repeated
under new names if there are not enough.
"""
import argparse
import random
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--list", type=Path, required=True, help="IDRiD_external_test_list.csv")
parser.add_argument("--idrid", type=Path, required=True, help='The folder "B. Disease Grading"')
parser.add_argument("--count", type=int)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

table = pd.read_csv(args.list, encoding="utf-8-sig")
table = table[table.keep == 1]
names = table.path.tolist()
with ZipFile(args.out, "w", ZIP_STORED) as archive:  # JPG files are already compressed.
    if args.count:
        random.Random(2026).shuffle(names)
    else:
        labels = table[["path", "dr_grade"]].set_axis(["image", "label"], axis=1)
        archive.writestr("labels.csv", labels.to_csv(index=False))
    for i in range(args.count or len(names)):
        copy, k = divmod(i, len(names))
        archive.write(args.idrid / names[k], f"copy_{copy}/{names[k]}" if copy else names[k])
print(f"{args.out}: {args.count or len(names)} images, {args.out.stat().st_size / 1024 ** 2:.1f} MB")
