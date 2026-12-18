"""Rebuild chart.png from results.csv. Benchmark chart: seconds for all 9 FennecSeg models per scan, one dot per GPU (log scale)."""
import csv, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from pathlib import Path

H = Path(__file__).parent
GPUS = [("RTX PRO 6000 Blackwell Max-Q (96 GB)", "RTX PRO 6000 Max-Q · 96 GB", "#257de0"),
        ("RTX 4090 (24 GB)", "RTX 4090 · 24 GB", "#f47230"),
        ("RTX 5080 (16 GB)", "RTX 5080 · 16 GB", "#00b894"),
        ("RTX 3090 (24 GB)", "RTX 3090 · 24 GB", "#f2a600"),
        ("RTX 4070 (12 GB)", "RTX 4070 · 12 GB", "#ee7fac")]
NAMES = {"0a_paper_test_s0735": ("Paper test scan s0735", "region crop · 1.5 mm"),
         "0b_paper_test_s1854": ("Paper test scan s1854", "region crop · 1.5 mm"),
         "1_small_abdomen_5mm": ("Small abdomen", "5 mm slices"),
         "2_chest_2p5mm": ("Chest", "2.5 mm slices"),
         "3_chest_abdomen_pelvis_1mm": ("Chest–abdomen–pelvis", "1 mm slices"),
         "4_abdomen_thin_0p6mm": ("Abdomen, thin slices", "0.6 mm"),
         "5_torso_thin_0p6mm": ("Torso, thin slices", "0.6 mm"),
         "6_whole_body_head_to_toe": ("Head to toe, 1.94 m", "2.3 mm slices"),
         "7_spine_tiny_voxels_0p3mm": ("Spine, tiny voxels", "0.3 mm")}
tot = collections.defaultdict(lambda: collections.defaultdict(float)); geo = {}
for r in csv.DictReader(open(H / "results.csv")):
    tot[r["gpu"]][r["scan"]] += float(r["seconds"]); geo[r["scan"]] = r["shape"].replace("x", "×")
scans = list(NAMES)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 11})
fig, ax = plt.subplots(figsize=(10.8, 9.2), dpi=200)
fig.subplots_adjust(left=0.30, right=0.95, top=0.80, bottom=0.11)
for i, s in enumerate(scans):
    y = len(scans) - 1 - i
    vals = [tot[n][s] for n, _, _ in GPUS]
    ax.plot([min(vals), max(vals)], [y, y], color="#dcdcdc", lw=1.5, zorder=1, solid_capstyle="round")
    for k, ((n, _, c), v) in enumerate(zip(GPUS, vals)):
        ax.scatter(v, y + (2 - k) * 0.1, s=80, color=c, edgecolor="white", linewidth=1.6, zorder=3)
    ax.text(min(vals) / 1.09, y, f"{min(vals):.1f} s", ha="right", va="center", color=INK, fontsize=10)
    ax.text(max(vals) * 1.09, y, f"{max(vals):.0f} s" if max(vals) >= 10 else f"{max(vals):.1f} s",
            ha="left", va="center", color=INK, fontsize=10)
    t, sub = NAMES[s]
    ax.text(-0.02, y + 0.13, t, transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK,
            fontsize=11.5, fontweight="bold" if s.startswith("6_") else "normal")
    ax.text(-0.02, y - 0.22, f"{geo[s]} · {sub}", transform=ax.get_yaxis_transform(), ha="right", va="center",
            color=INK2, fontsize=9)
ax.axhspan(len(scans) - 2.5, len(scans) - 0.5, color="#f4f4f4", zorder=0)
ax.set_xscale("log"); ax.set_xlim(1.1, 160); ax.set_ylim(-0.6, len(scans) - 0.4)
ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100])); ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["1 s", "2 s", "5 s", "10 s", "20 s", "50 s", "100 s"], color=INK2)
ax.set_yticks([]); ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel("Seconds for all 9 models on one scan (log scale)", color=INK2, fontsize=10)
fig.text(0.03, 0.955, "FennecSeg: 9 models, 7 real CT scans + 2 paper test scans, 5 GPUs", fontsize=17, fontweight="bold", color=INK)
fig.text(0.03, 0.918, "Time to run all 9 free models (abdomen, chest, vessels, spine, ribs, skeleton, muscles, organs, limbs)\n"
         "on one scan: read the file, segment, map back to the scan's own grid. Median of 3 runs.", fontsize=10.5, color=INK2, va="top")
handles = [plt.Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=c, markeredgecolor="white", label=lab) for _, lab, c in GPUS]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.025, 0.855), ncol=5, frameon=False, fontsize=9.5,
           handletextpad=0.2, columnspacing=1.1)
fig.text(0.03, 0.035, "Shaded rows: the region-cropped 1.5 mm test scans used for the speed numbers in the paper. Other rows: full-resolution\n"
         "scans from public CC BY collections (TCIA, ENHANCE.PET). RTX 5080 and 4070 run the block-wise mode for large scans (next release).",
         fontsize=8.5, color=INK2, va="bottom")
fig.savefig(H / "chart.png", facecolor="white")
print("saved")
