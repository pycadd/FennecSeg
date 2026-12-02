"""Dice and NSD per organ: multilabel prediction vs TotalSegmentator-dataset ground truth.

Ground truth layout (TotalSegmentator dataset): <subject>/segmentations/<organ>.nii.gz (binary masks).
Prediction: multilabel NIfTI with TotalSegmentator 'total' label ids (as written with ml=True).

Usage:
  python eval_seg.py --pred preds/s0011.nii.gz --gt-dir Totalsegmentator_dataset_v300/s0011 --out metrics.csv \
         --organs abdomen14 --class-map total_v3 [--tag fennecseg] [--nsd3]
"""
import argparse
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from labels import TASKS, ABDOMEN14 as ABDOMEN


def same_grid(a, b, tol_frac=0.05):
    """True when two images put every voxel at the same physical place: same shape and voxel corners within
    tol_frac of the smallest voxel size (float rounding in headers passes, a shifted or flipped grid does not)."""
    if a.shape[:3] != b.shape[:3]:
        return False
    corners = np.array([[i, j, k, 1] for i in (0, a.shape[0] - 1) for j in (0, a.shape[1] - 1)
                        for k in (0, a.shape[2] - 1)], dtype=float).T
    gap = np.abs(a.affine @ corners - b.affine @ corners)[:3].max()
    return gap <= tol_frac * min(a.header.get_zooms()[:3])


def surface(mask):
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=0)


def nsd(gt, pr, spacing, tol_mm=2.0):
    """Normalised surface distance (surface Dice) at tolerance tol_mm."""
    sg, sp = surface(gt), surface(pr)
    if not sg.any() and not sp.any():
        return np.nan
    if not sg.any() or not sp.any():
        return 0.0
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    ok = (dt_g[sp] <= tol_mm).sum() + (dt_p[sg] <= tol_mm).sum()
    return ok / (sg.sum() + sp.sum())


def bbox_crop(*masks, margin=3):
    """Crop to the union bounding box of all masks to speed up distance transforms."""
    union = np.zeros_like(masks[0], dtype=bool)
    for m in masks:
        union |= m
    if not union.any():
        return masks
    idx = np.argwhere(union)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = idx.max(0) + margin + 1
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    return tuple(m[sl] for m in masks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--organs", default="abdomen", help="'abdomen', 'all', a group name (labels.py) or comma-separated names")
    ap.add_argument("--tag", default="")
    ap.add_argument("--class-map", default="total", help="'total' or 'total_v3'")
    ap.add_argument("--nsd3", action="store_true", help="also NSD at 3 mm (column nsd3mm), TotalSegmentator's tolerance")
    args = ap.parse_args()

    from totalsegmentator.map_to_binary import class_map
    name2id = {v: int(k) for k, v in class_map[args.class_map].items()}
    organs = ABDOMEN if args.organs == "abdomen" else (
        list(name2id) if args.organs == "all" else
        TASKS[args.organs]["labels"] if args.organs in TASKS else args.organs.split(","))

    pred_img = nib.load(args.pred)
    pred = np.asanyarray(pred_img.dataobj).astype(np.int16)
    spacing = tuple(float(s) for s in pred_img.header.get_zooms()[:3])
    seg_dir = Path(args.gt_dir) / "segmentations"

    new = not Path(args.out).exists()
    with open(args.out, "a", newline="") as f:
        cols = ["subject", "tag", "organ", "gt_voxels", "pred_voxels", "dice", "nsd2mm"] + (["nsd3mm"] if args.nsd3 else [])
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        for organ in organs:
            gt_path = seg_dir / f"{organ}.nii.gz"
            if not gt_path.exists():
                continue
            gt_img = nib.load(gt_path)
            if not same_grid(gt_img, pred_img):  # scores compare voxel by voxel, so both grids must match in mm
                sys.exit(f"{args.pred}: voxel grid differs from {gt_path} (shape {pred_img.shape} vs {gt_img.shape}, "
                         f"affine\n{np.round(pred_img.affine, 3)}\nvs\n{np.round(gt_img.affine, 3)}); resample the prediction "
                         f"onto the reference grid first")
            gt = np.asanyarray(gt_img.dataobj) > 0
            pr = pred == name2id[organ]
            g, p = gt.sum(), pr.sum()
            if g == 0 and p == 0:
                dice = np.nan
            else:
                dice = 2 * (gt & pr).sum() / (g + p)
            gc, pc = bbox_crop(gt, pr)
            row = {"subject": Path(args.gt_dir).name, "tag": args.tag, "organ": organ,
                   "gt_voxels": int(g), "pred_voxels": int(p),
                   "dice": round(float(dice), 4), "nsd2mm": round(float(nsd(gc, pc, spacing)), 4)}
            if args.nsd3:
                row["nsd3mm"] = round(float(nsd(gc, pc, spacing, tol_mm=3.0)), 4)
            w.writerow(row)


if __name__ == "__main__":
    main()
