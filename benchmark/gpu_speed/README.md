# GPU speed benchmark (December 2026)

How long FennecSeg takes on real CT scans of very different sizes, on five NVIDIA GPUs.

![Seconds for all 9 models per scan on five GPUs](chart.png)

## What was measured

- **All 9 free models** (`abdomen14`, `thorax7`, `vessels14`, `spine26`, `ribs26`, `skeleton11`, `muscles10`,
  `organs9`, `limbs28`) run one after the other on each scan.
- **Time** is the whole `predict()` call: read the file, resample to the model grid, sliding window, map back to
  the scan's own grid, clean-up. GPU synchronised, median of 3 runs after one warm-up run per model.
- **Peak GPU memory** is `torch.cuda.max_memory_allocated()` for that call.
- PyTorch 2.11 with CUDA 12.8, models loaded once per run (loading time not counted).

## Scans

Two region-cropped test scans from the paper's benchmark, plus seven full-resolution scans as they come from the
scanner. All from public collections under CC BY licences.

| scan | size (voxels) | spacing (mm) | source |
|---|---|---|---|
| Paper test scan s0735 | 229×136×229 | 1.5 | TotalSegmentator v3, test split |
| Paper test scan s1854 | 291×291×337 | 1.5 | TotalSegmentator v3, test split |
| Small abdomen | 512×512×41 | 0.75 × 5.0 | TCIA Colorectal-Liver-Metastases, CRLM-CT-1034 |
| Chest | 512×512×133 | 0.70 × 2.5 | TCIA LIDC-IDRI, LIDC-IDRI-0001 |
| Chest–abdomen–pelvis | 512×512×721 | 0.79 × 1.0 | TCIA CT Lymph Nodes, ABD_LYMPH_015 |
| Abdomen, thin slices | 512×512×734 | 0.70 × 0.62 | TCIA CPTAC-PDA, C3L-03126 |
| Torso, thin slices | 512×512×1095 | 0.98 × 0.60 | TCIA Spinal-Multiple-Myeloma-SEG, Myel_001 |
| Head to toe, 1.94 m | 512×512×828 | 0.98 × 2.34 | ENHANCE.PET (UC Davis), case 1674, held out from training |
| Spine, tiny voxels | 512×512×2124 | 0.31 × 0.42 | TCIA Spine-Mets-CT-SEG, 13653 |

## Results: seconds for all 9 models on one scan

| scan | RTX PRO 6000 Max-Q (96 GB) | RTX 4090 (24 GB) | RTX 5080 (16 GB) | RTX 3090 (24 GB) | RTX 4070 (12 GB) |
|---|---|---|---|---|---|
| Paper test scan s0735 | 1.8 | 2.0 | 2.2 | 3.4 | 4.0 |
| Paper test scan s1854 | 7.9 | 9.1 | 10.1 | 15.4 | 16.5 |
| Small abdomen | 2.1 | 2.3 | 2.5 | 3.8 | 4.3 |
| Chest | 5.5 | 6.1 | 6.4 | 9.7 | 10.1 |
| Chest–abdomen–pelvis | 21.7 | 21.7 | 23.1 | 35.6 | 35.2 |
| Abdomen, thin slices | 20.0 | 19.9 | 21.1 | 32.5 | 31.8 |
| Torso, thin slices | 34.1 | 35.4 | 38.1 | 58.3 | 58.4 |
| **Head to toe, 1.94 m** | **49.3** | **55.1** | **60.8** | **92.1** | **100.3** |
| Spine, tiny voxels | 47.7 | 45.6 | 47.8 | 73.7 | 64.8 |

## Results: seconds per model (fastest–slowest of the 9) and peak GPU memory

| scan | RTX PRO 6000 Max-Q | RTX 4090 | RTX 5080 | RTX 3090 | RTX 4070 |
|---|---|---|---|---|---|
| Paper test scan s0735 | 0.2 s, 2.8 GB | 0.2 s, 2.8 GB | 0.2–0.3 s, 2.8 GB | 0.4 s, 2.8 GB | 0.4–0.5 s, 2.8 GB |
| Paper test scan s1854 | 0.8–0.9 s, 3.7 GB | 1.0–1.1 s, 3.7 GB | 1.1–1.2 s, 3.7 GB | 1.6–1.8 s, 3.7 GB | 1.7–1.9 s, 3.7 GB |
| Chest–abdomen–pelvis | 2.3–2.8 s, 4.9 GB | 2.2–2.9 s, 4.9 GB | 2.4–3.2 s, 4.9 GB | 3.7–4.7 s, 4.9 GB | 3.4–4.8 s, 4.9 GB |
| Head to toe, 1.94 m | 5.2–5.9 s, 18.5 GB | 5.8–6.6 s, 18.5 GB | 6.4–7.3 s, 10.9 GB | 9.8–11.0 s, 18.5 GB | 10.5–12.0 s, 9.3 GB |
| Spine, tiny voxels | 4.8–6.9 s, 5.2 GB | 4.5–6.9 s, 5.2 GB | 4.7–7.4 s, 5.2 GB | 7.3–11.4 s, 5.2 GB | 6.0–10.5 s, 5.2 GB |

All rows, every model and the time of each step are in [results.csv](results.csv).

## Notes

- **Region crops vs full scans.** The paper's speed numbers are on test scans cropped to one body region at 1.5 mm.
  Full-resolution scans have up to 30 times more voxels, so they take longer. On the big scans, part of the time is
  reading and unpacking the file on the CPU, which a faster GPU does not shorten: the three fastest cards end up
  within about 10–20% of each other.
- **Block-wise mode for small GPUs (next release).** For a head-to-toe scan, the models with 25–28 structures
  need about 18 GB. On a 16 GB card, FennecSeg 0.4.0 then moves part of the work to the CPU: about 100 s per model
  on the RTX 5080. The next release runs long scans block by block along the body when the GPU is too small, with
  the same masks (at least 99.99% of voxels identical) and memory set by the block size, not the scan length. The
  RTX 5080 and RTX 4070 rows use this mode. On the other three cards it would not switch on.
- The RTX PRO 6000 tested is the Max-Q workstation edition (300 W).

<p align="center">
  <img src="head_to_toe_front.png" alt="Head-to-toe scan, front view with bones, organs and vessels" height="420">
  &nbsp;
  <img src="chest_abdomen_pelvis.png" alt="Chest-abdomen-pelvis scan, coronal slice with all 9 models" height="420">
</p>
<p align="center">Left: the head-to-toe scan from the front (bones, organs and vessels). Right: one coronal slice of
the chest–abdomen–pelvis scan with all 9 models.</p>

## Run it on your GPU

    pip install "fennecseg[hub] @ git+https://github.com/pycadd/FennecSeg"
    python bench_gpus.py --scans <folder of .nii.gz scans> --out out/my_gpu
    # --repeats 3 (default), --save-seg to also write the masks

`bench_gpus.py` writes `timings.csv` (one row per scan and model) and `env.json` (GPU, CUDA, PyTorch and
library versions). `make_chart.py` rebuilds `chart.png` from `results.csv`.
