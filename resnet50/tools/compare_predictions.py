"""Check that two predictions.csv files (local and platform) agree. The exit code is 1 if they don't."""
import argparse

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("local")
parser.add_argument("platform")
parser.add_argument("--tolerance", type=float, default=1e-3, help="Largest accepted difference of a probability")
args = parser.parse_args()

a, b = (pd.read_csv(path).set_index("image") for path in (args.local, args.platform))
if a.empty or set(a.index) != set(b.index) or a.index.has_duplicates or b.index.has_duplicates:
    raise SystemExit("The two files don't have the same images")
if list(a.filter(like="prob_")) != list(b.filter(like="prob_")):
    raise SystemExit("The two files don't have the same classes")
b = b.loc[a.index]
same = int((a.pred_idx == b.pred_idx).sum())
largest = float(np.abs(a.filter(like="prob_").to_numpy() - b.filter(like="prob_").to_numpy()).max())
print(f"Images: {len(a)}\nSame grade: {same}\nLargest difference of a probability: {largest:.2e}")
raise SystemExit(0 if same == len(a) and largest <= args.tolerance else 1)
