"""Write the split files in splits/ from final_fm/split_manifest.json.

split_manifest.json is written by Cell 3 of the notebook. It lists, for every
condition and split, the image paths and labels (0 = real, 1 = synthetic).
This script stores the same lists without machine-specific paths:
real images as their path inside CrisisMMD (data_image/<event>/<date>/<id>.jpg),
synthetic images as their file name.

Usage:
    python tools/manifest_to_csv.py path/to/split_manifest.json splits/
"""
import csv
import json
import os
import sys


def rel(path, label):
    if int(label) == 0 and "data_image/" in path:
        return path[path.find("data_image/"):]
    return os.path.basename(path)


def main(manifest, out_dir):
    man = json.load(open(manifest))
    os.makedirs(out_dir, exist_ok=True)
    for cond, splits in man.items():
        out = os.path.join(out_dir, f"{cond}.csv")
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "label", "file"])
            n = 0
            for split, items in splits.items():
                for path, label in items:
                    w.writerow([split, int(label), rel(path, label)])
                    n += 1
        print(f"{cond}: {n} rows -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
