# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""Find the lava stones in each 2DeteCT slice, for the ``lava_pixels`` and
``has_lava`` columns of the data record.

Lava stones are in all three sample mixes and are much denser than the fruit
and nuts. The reference segmentation has no class for them (its highest label,
4, is every sample-mix object), so they are found by brightness:

1. the threshold: Otsu's, on the mode2 reconstruction values of the object
   pixels (segmentation label 4) of ``--calibration-slices`` random slices,
   unless ``--threshold`` is given;
2. in each slice, the object pixels above it, with specks removed (a
   binary opening, scipy's default structure); ``lava_pixels`` is the area
   of the blobs of at least ``--min-area`` pixels, and ``has_lava`` is
   ``lava_pixels > 0``.

The threshold is not validated: it has not been checked by eye on the slices.
The columns of the data record were made with threshold 0.003884 (Otsu's, seed
0) and min area 30.

Usage::

    python LION/data_loaders/2deteCT/find_lava_stones.py                # report
    python LION/data_loaders/2deteCT/find_lava_stones.py --write-record # and write the columns

``--write-record`` writes both columns into this folder's
``default_data_records.csv`` and the processed dataset's copy, which the
loader reads.
"""

import argparse
import pathlib
import random
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import ndimage

OBJECT_LABEL = 4
RECORD = pathlib.Path(__file__).resolve().parent / "default_data_records.csv"


def load(processed, slice_identifier):
    """The mode2 reconstruction (float32) and the reference segmentation of
    one slice of the processed dataset."""
    folder = processed / slice_identifier / "mode2"
    return (
        np.load(folder / "reconstruction.npy").astype(np.float32),
        np.load(folder / "segmentation.npy"),
    )


def object_values(args):
    """The reconstruction values of a slice's object pixels (segmentation
    label 4). ``args``: (processed folder, slice identifier), for
    ``Pool.map``."""
    rec, seg = load(*args)
    return rec[seg == OBJECT_LABEL]


def otsu(values, bins=2048):
    """The threshold maximising the between-class variance."""
    hist, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centres)
    mu0 = m0 / np.maximum(w0, 1)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1)
    return centres[np.argmax(w0 * w1 * (mu0 - mu1) ** 2)]


def lava_area(args):
    """The lava area of one slice, in pixels: object pixels brighter than
    the threshold, opened to remove specks, in blobs of at least
    ``min_area`` pixels. ``args``: (processed folder, slice identifier,
    threshold, min_area), for ``Pool.imap``."""
    processed, slice_identifier, threshold, min_area = args
    rec, seg = load(processed, slice_identifier)
    bright = ndimage.binary_opening((seg == OBJECT_LABEL) & (rec > threshold))
    labels, n = ndimage.label(bright)
    areas = np.bincount(labels.ravel())[1:]
    return int(areas[areas >= min_area].sum()) if n else 0


def main():
    """Finds the threshold (unless given) and the lava area of every slice,
    and reports them; with ``--write-record``, writes the columns (see the
    module's docstring)."""
    from tqdm import tqdm

    from LION.utils import paths

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--processed", type=pathlib.Path, default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--min-area", type=int, default=30)
    p.add_argument("--calibration-slices", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--write-record", action="store_true")
    a = p.parse_args()

    processed = a.processed or paths.DETECT_PROCESSED_DATASET_PATH
    record = pd.read_csv(RECORD)
    slices = list(record["slice_identifier"])

    with Pool(a.workers) as pool:
        threshold = a.threshold
        if threshold is None:
            sample = random.Random(a.seed).sample(slices, a.calibration_slices)
            values = np.concatenate(
                pool.map(object_values, [(processed, s) for s in sample])
            )
            threshold = float(otsu(values))
        print(f"threshold {threshold:.6g}, min area {a.min_area} px")
        jobs = [(processed, s, threshold, a.min_area) for s in slices]
        areas = list(
            tqdm(pool.imap(lava_area, jobs, chunksize=4), total=len(jobs), unit="slice")
        )

    record["lava_pixels"] = areas
    record["has_lava"] = record["lava_pixels"] > 0
    n_free = int((~record["has_lava"]).sum())
    print(f"{n_free} of {len(record)} slices with no lava found")
    if a.write_record:
        for path in (RECORD, processed / "default_data_records.csv"):
            record.to_csv(path, index=False)
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
