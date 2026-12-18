"""FennecSeg speed benchmark across GPUs and scan types (demo / LinkedIn / README).

  python bench_gpus.py --scans scans/ --out out/ [--models abdomen14,...] [--repeats 3] [--save-seg]

For every scan and every model: segment it --repeats times after one warm-up run and keep the median wall time
(read + resample + network + restore + clean-up, the whole predict() call, GPU synchronised), the peak GPU memory
of that call (torch max_memory_allocated), and the parts reported by predict(). Models are loaded once per job
(load time reported separately). One CSV row per (scan, model). Also writes env.json (GPU, driver, CUDA, torch,
CPU, library version) so results from different machines can be put side by side.
"""
import argparse
import csv
import gc
import json
import platform
import statistics
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

import fennecseg
from fennecseg import load, predict

MODELS = "abdomen14,thorax7,vessels14,spine26,ribs26,skeleton11,muscles10,organs9,limbs28"


def env():
    p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    e = {"gpu": torch.cuda.get_device_name(0) if p else "cpu", "gpu_mem_gb": round(p.total_memory / 2**30, 1) if p else 0,
         "cuda": torch.version.cuda, "torch": torch.__version__, "fennecseg": fennecseg.__version__,
         "python": platform.python_version(), "cpu": platform.processor() or platform.machine(), "host": platform.node()}
    try:
        import pynvml
        pynvml.nvmlInit()
        e["driver"] = pynvml.nvmlSystemGetDriverVersion()
    except Exception:  # noqa: BLE001
        pass
    try:
        e["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:  # noqa: BLE001
        pass
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-seg", action="store_true", help="also save each segmentation (first timed run)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    E = env()
    print(json.dumps(E), flush=True)
    dev = torch.device(a.device)
    scans = sorted(Path(a.scans).glob("*.nii.gz"))
    models, load_s = {}, {}
    for fam in a.models.split(","):
        t0 = time.perf_counter()
        models[fam] = load(fam, device=dev)
        load_s[fam] = round(time.perf_counter() - t0, 2)
    E["load_seconds"] = load_s
    E["models"] = {f: m.manifest.get("version") for f, m in models.items()}
    (out / "env.json").write_text(json.dumps(E, indent=1))
    # warm-up: every model once on the first scan (CUDA kernels, cuDNN autotune, allocator)
    img0 = nib.load(str(scans[0]))
    for m in models.values():
        predict(m, img0)
    torch.cuda.synchronize() if dev.type == "cuda" else None
    rows = []
    with open(out / "timings.csv", "w", newline="") as f:
        w = None
        for s in scans:
            img = nib.load(str(s))
            sh, zm = img.shape[:3], tuple(float(z) for z in img.header.get_zooms()[:3])
            for fam, m in models.items():
                times, mems, parts, seg = [], [], None, None
                for r in range(a.repeats):
                    res = None
                    gc.collect()
                    if dev.type == "cuda":
                        # free the caching allocator between calls: with 9 models resident, cached blocks from the
                        # previous call make predict() think the card is full and move its buffer to CPU memory
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                    T = {}
                    t0 = time.perf_counter()
                    res = predict(m, img, timings=T)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
                    mems.append(torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0)
                    if r == 0:
                        parts, seg = T, res
                k = int(np.argsort(times)[len(times) // 2])
                row = {"gpu": E["gpu"], "scan": s.name.replace(".nii.gz", ""), "shape": "x".join(map(str, sh)),
                       "spacing_mm": "x".join(f"{z:.2f}" for z in zm), "extent_mm": "x".join(str(round(n * z)) for n, z in zip(sh, zm)),
                       "voxels_m": round(np.prod(sh) / 1e6, 1), "model": fam, "seconds": round(statistics.median(times), 3),
                       "seconds_min": round(min(times), 3), "peak_gb": round(max(mems), 2),
                       "labels_found": int(len(np.unique(np.asanyarray(seg.dataobj))) - 1),
                       **{f"t_{p}": round(v, 3) for p, v in parts.items() if isinstance(v, (int, float)) and p != "crop_frac"}}
                if a.save_seg and seg is not None:
                    (out / "seg").mkdir(exist_ok=True)
                    nib.save(seg, str(out / "seg" / f"{row['scan']}__{fam}.nii.gz"))
                if w is None:
                    keys = list(row) + ["t_read", "t_prepare", "t_network", "t_restore", "t_post"]
                    keys = list(dict.fromkeys(keys))
                    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
                    w.writeheader()
                w.writerow(row)
                f.flush()
                rows.append(row)
                print(f"{row['scan']:32s} {fam:11s} {row['seconds']:7.2f}s {row['peak_gb']:5.1f} GB {row['labels_found']:3d} labels", flush=True)
    tot = {}
    for r in rows:
        tot[r["scan"]] = tot.get(r["scan"], 0) + r["seconds"]
    print("ALL MODELS PER SCAN:", json.dumps({k: round(v, 1) for k, v in tot.items()}), flush=True)
    print("BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
