<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/fennecseg-lockup-dark.svg">
    <img src="docs/brand/fennecseg-lockup-light.svg" alt="FennecSeg" width="410">
  </picture>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2611.38223-b31b1b.svg)](https://arxiv.org/abs/2611.38223)
[![FennecLens paper](https://img.shields.io/badge/FennecLens%20paper-arXiv%202612.31303-b31b1b.svg)](https://arxiv.org/abs/2612.31303)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20models-amine0110%2Ffennecseg-yellow)](https://huggingface.co/amine0110/fennecseg)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Website](https://img.shields.io/badge/website-pycadd.github.io%2FFennecSeg-2A8C82)](https://pycadd.github.io/FennecSeg/)

<p align="center"><img src="docs/hero.png" alt="FennecSeg predictions on a CT scan: 3D render, coronal and sagittal slices" width="100%"></p>

Compact, fast 3D CT segmentation models, one small network per group of structures, and a library to run them
on any CT scan. No TotalSegmentator or nnU-Net installation needed. Project page: [pycadd.github.io/FennecSeg](https://pycadd.github.io/FennecSeg/).

| model | structures | Dice | NSD 2 mm | s/scan | GPU memory |
|---|---|---|---|---|---|
| `abdomen14` 0.3.0 | spleen, kidneys, gallbladder, liver, stomach, pancreas, adrenal glands, esophagus, duodenum, aorta, inferior vena cava, portal and splenic veins | 0.884 | 0.900 | 1.16 | 4.2 GB |
| `spine26` 0.1.0 | vertebrae C1–L6 and sacrum | 0.894 | 0.934 | 1.20 | 6.2 GB |
| `thorax7` 0.1.0 | five lung lobes, trachea, heart | 0.917 | 0.903 | 1.10 | 3.2 GB |
| `ribs26` 0.1.0 | 24 ribs, sternum, costal cartilages | 0.893 | 0.935 | 1.17 | 6.1 GB |
| `skeleton11` 0.1.0 | skull, humeri, scapulae, clavicles, femurs, hip bones | 0.888 | 0.922 | 1.13 | 4.0 GB |
| `muscles10` 0.1.0 | gluteus maximus, medius and minimus, deep back muscles, iliopsoas | 0.946 | 0.962 | 1.05 | 3.9 GB |
| `vessels14` 0.1.0 | pulmonary vein, brachiocephalic trunk, subclavian and common carotid arteries, brachiocephalic veins, left atrial appendage, superior vena cava, iliac arteries and veins | 0.860 | 0.915 | 1.12 | 4.2 GB |
| `organs9` 0.1.0 | brain, spinal cord, thyroid, small bowel, colon, urinary bladder, prostate, kidney cysts | 0.724 | 0.705 | 1.04 | 3.7 GB |
| `limbs28` 0.1.0 | humeri, scapulae, femurs, radii, ulnae, carpals, metacarpals, fingers, patellae, tibiae, fibulae, tarsals, metatarsals, toes | 0.922* | | | |

\* limbs28 is scored on its own test: 74 held-out ENHANCE.PET scans (arms, hands, legs and feet are not in the
TotalSegmentator test split). It was a premium model until December 2026 and is now free like the others.

<p align="center"><img src="docs/models.png" alt="abdomen14, thorax7, vessels14, spine26, ribs26, skeleton11, muscles10 and organs9 predictions with their benchmark scores, and limbs28 on a head-to-toe scan" width="100%"></p>

Benchmark: all 109 scans of the official test split of the TotalSegmentator v3 dataset (never seen in
training), NVIDIA RTX 4070, time from file in to file out. On the same scans and structures, TotalSegmentator
v3.1 (one network for 117 structures) scores Dice 0.881 (abdomen), 0.898 (spine), 0.921 (thorax), 0.912 (ribs), 0.913 (skeleton), 0.948 (muscles), 0.871 (vessels) and 0.787 (organs9 structures, with the same minimum piece rule as organs9; 0.783 without), in 4.3 s
per scan, or 1.76 s per scan on a folder, for all its structures. Details, ablations and limitations are in the
paper: [arXiv:2611.38223](https://arxiv.org/abs/2611.38223); ribs26, skeleton11, muscles10, vessels14 and organs9 were released after the paper, on the same benchmark.

<p align="center"><img src="docs/turntable.gif" alt="Rotating 3D view of all nine models' predictions on one whole-body CT" width="300"></p>

<p align="center">All nine models on one held-out head-to-toe CT (145 structures, ENHANCE.PET, CC BY 4.0):
<a href="docs/fennecseg_showcase.mp4">watch the 42-second video</a>.</p>

## Progress

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/roadmap-dark.svg">
    <img src="docs/brand/roadmap-light.svg" alt="FennecSeg progress: free models abdomen14, thorax7, vessels14, spine26, ribs26, skeleton11, muscles10, organs9 and limbs28 released, a tumour model in training" width="100%">
  </picture>
</p>

| | tier | what | status |
|---|---|---|---|
| ✅ | free | `abdomen14`, `thorax7`, `vessels14`, `spine26`, `ribs26`, `skeleton11`, `muscles10`, `organs9`: abdominal organs, lungs and heart, vessels, spine, ribs, large bones, muscles, brain, spinal cord, thyroid, bowel, bladder, prostate, kidney cysts | released |
| ✅ | free | `limbs28`: arm, hand, leg and foot bones (premium until December 2026, free since) | released |
| ✅ | on request | `dental39`: dental CBCT, jaws, sinuses, mandibular canals, airway and all 32 teeth numbered (FDI) | available from PYCAD, [contact us](#dental-cbct-model-on-request) |
| 🔄 | free | tumour model: one "lesion" class for tumours and enlarged lymph nodes | in development |
| 🗓️ | tool | CPU and Apple GPU support (`--device auto`) | in development |
| ✅ | tool | [3D Slicer extension](https://github.com/pycadd/SlicerFennecSeg) | released; Extensions Manager listing in progress |
| 🗓️ | tool | Orthanc plugin | planned |
| ✅ | tool | [FennecLens body estimates](#fenneclens-body-estimates): age, sex, weight and height from an adult CT (`fennecseg estimate`); 0.3 adds an image model and "unknown" flags | released |
| 🗓️ | tool | FennecLens: more measurements from the segmentations (body composition, organ volumes against norms) | planned |
| 🗓️ | tool | `pip install fennecseg` from PyPI | planned |

## Install

    pip install "fennecseg[hub] @ git+https://github.com/pycadd/FennecSeg"

A CUDA GPU is recommended; the CPU works but is slower.

## Use

    fennecseg predict scan.nii.gz -o seg.nii.gz --model abdomen14            # latest release
    fennecseg predict scan.nii.gz -o seg.nii.gz --model abdomen14@0.3.0      # exact version
    fennecseg predict dicom_folder/ -o out/ --split --model thorax7          # one file per structure
    fennecseg predict scan.nii.gz -o seg.nii.gz --model spine26 --label-ids totalsegmentator
    fennecseg predict scan.nii.gz -o seg.nii.gz --model ribs26
    fennecseg predict scan.nii.gz -o seg.nii.gz --model skeleton11
    fennecseg predict scan.nii.gz -o seg.nii.gz --model muscles10
    fennecseg predict scan.nii.gz -o seg.nii.gz --model vessels14
    fennecseg predict scan.nii.gz -o seg.nii.gz --model organs9
    fennecseg info --model abdomen14
    fennecseg estimate scan.nii.gz -o estimates.csv                          # age, sex, weight, height

```python
import fennecseg
model = fennecseg.load("abdomen14@0.3.0")
seg = fennecseg.predict(model, fennecseg.read_image("scan.nii.gz"))
```

- **Inputs:** NIfTI, a DICOM series folder, NRRD or MHA, at any spacing and orientation. The scan is resampled
  to the model's 1.5 mm grid on the GPU, and the labels are written on the input grid and in its orientation.
- **Models** are downloaded once from the Hugging Face Hub ([amine0110/fennecseg](https://huggingface.co/amine0110/fennecseg))
  and cached. `--model` also accepts a local model folder.
- **Label ids:** each model uses its own ids by default (`fennecseg info`); `--label-ids totalsegmentator`
  writes TotalSegmentator's ids, so existing TotalSegmentator workflows keep working.
- **Post-processing** comes with the model. abdomen14 0.3.0 removes pieces smaller than 337.5 mm³ (about
  0.3 ml), which drops small false detections but also real structures that small. organs9 0.1.0 does the same
  for brain, urinary bladder and prostate only, so small kidney cysts are kept (needs library 0.2.1 or later).
  `--min-mm3 0` turns these steps off.

### In 3D Slicer

No Python needed: the [FennecSeg extension for 3D Slicer](https://github.com/pycadd/SlicerFennecSeg) runs the
same models from Slicer's interface. Load a CT, tick the models, press **Segment**; the structures come back as
one named, coloured segmentation. It installs PyTorch and the library itself on first use, and runs on NVIDIA
GPUs, Apple silicon GPUs (native Slicer builds) or the CPU. Install it from the repository until it is listed
in the Slicer Extensions Manager.

## FennecLens body estimates

<p align="center"><img src="docs/lens.png" alt="FennecLens 0.3 estimates against the real values on 1,991 adult PET/CT scans from hospitals it never saw: age off by 5.3 years on average, weight by 4.4 kg, height by 4.0 cm, sex correct in 99% of scans" width="100%"></p>

`fennecseg estimate` estimates the age, sex, weight and height of the adult in a CT scan. Method and test are in
the paper: [FennecLens: Open Estimation of Age, Sex, Height and Weight from CT](https://arxiv.org/abs/2612.31303)
(arXiv:2612.31303). It combines two parts:

- **Measurements:** six free models (abdomen14, thorax7, spine26, skeleton11, muscles10, limbs28) segment the
  scan, about 400 measurements are taken from their masks (volume, density, extent and length of each structure,
  body volume, fat and width), and small models stored as plain JSON turn them into estimates.
- **Image:** two X-ray-like projections of the CT (front and side) are read by a small image model
  (ConvNeXt-Tiny, 56 MB).

Weight and height are the average of the two parts, age comes from the measurements, and sex from both. Every
estimate comes with a flag: `<estimate>_answered = False` means "unknown", because the scan does not show the
body regions it needs or the confidence is low (the reason is in `<estimate>_why`).

    fennecseg estimate scan.nii.gz other_scan/ -o estimates.csv
    fennecseg estimate scan.nii.gz -o estimates.csv --measurements          # also write every measurement

```python
from fennecseg import estimate, read_image
lens = estimate.load("lens@0.3.0")
print(lens.run(read_image("scan.nii.gz"), device="cuda"))
# {'weight_kg': 78.4, 'height_cm': 171.0, 'age': 61.2, 'sex': 'M', 'p_male': 0.97,
#  'weight_kg_answered': True, 'height_cm_answered': True, 'age_answered': True, 'sex_answered': True}
```

About 12 seconds per scan on a GPU (median, RTX 4070), 2 to 3 minutes on a CPU.

**Tested once on hospitals it never saw.** The final model was scored a single time on 1,991 adult PET/CT scans
of four TCIA collections that were never used for development or training:

| estimate | locked test (1,991 PET/CT scans) | with the "unknown" flag | development, dataset left out |
|---|---|---|---|
| age | **5.3 years** (r 0.88) | 5.1 years on the 94% answered | 7.2 years |
| weight | **4.4 kg** (r 0.93) | 4.4 kg on the 95% answered | 5.9 kg |
| height | **4.0 cm** (r 0.85) | always answered | 5.1 cm |
| sex | **99.2% correct** | 99.7% on the 95% answered | 92.3% |

Age and sex follow the configuration fixed before the test; averaging the two parts for weight and height was
chosen after it. The paper reports the configuration frozen before the test: age 5.2 years, height 4.4 cm,
weight 5.0 kg, sex 99.2% correct. Per-collection numbers and details: `lens/REPORT.md` on the
[model hub](https://huggingface.co/amine0110/fennecseg/blob/main/lens/REPORT.md).

Limits, please read before using the numbers:

- **Adults only (18 and over).**
- **Age is pulled toward the middle:** people under 40 came out about 10 years too old and people over 80 about
  7 years too young. Use the estimate for groups, not to tell one person's age.
- **Heavy people:** weight is about 10 kg too low on average above 100 kg.
- **Partial scans:** trust the flags; a chest-only or abdomen-only scan cannot show the whole body.
- **Research use only:** this is not a medical device, and it is not for diagnosis or for any one patient's care.

Older versions (`lens@0.2.0`, measurements only) still load with this library.

## Speed on real scans and GPUs

<p align="center"><img src="benchmark/gpu_speed/chart.png" alt="Seconds for all 9 models per scan, 9 CT scans, five GPUs" width="85%"></p>

All 9 models on one scan, from file in to masks out on the scan's own grid (December 2026):

- **Paper test scans** (region crops at 1.5 mm): 2–17 s for all 9 models, 0.2–1.9 s per model, under 4 GB.
- **Chest–abdomen–pelvis at 1 mm** (721 slices): 22 s on an RTX 4090, 35 s on an RTX 4070.
- **Head to toe, 1.94 m**: 49 s on an RTX PRO 6000, 55 s on an RTX 4090, 61 s on an RTX 5080, 100 s on an RTX 4070;
  one model on the whole body takes about 5 s (RTX PRO 6000) to 11 s (RTX 4070).

Scans, per-model times, GPU memory, raw numbers and the script to run it on your own GPU:
[benchmark/gpu_speed](benchmark/gpu_speed/README.md). The RTX 5080 and RTX 4070 rows use the block-wise mode for
long scans on small GPUs that comes in the next release.

## Dental CBCT model (on request)

PYCAD also has a FennecSeg model for dental cone-beam CT. It is **not part of the free release** and the weights are
not on the public hub: to use it, [contact the PYCAD team](#contact) and we will discuss your use case.

<p align="center"><img src="docs/dental/dental_3d.png" alt="3D view of the dental model's output on a CBCT: jaws, maxillary sinuses, mandibular canals, airway and the 32 teeth numbered in FDI order" width="100%"></p>

<p align="center"><img src="docs/dental/dental_slices.png" alt="CBCT slices (axial upper teeth, coronal through the molars, axial lower teeth) with the dental model's output on top" width="100%"></p>

<p align="center">Model output on a held-out DentVoxel test scan (CC BY 4.0), not the drawn labels. 3D surfaces are smoothed
for display. Patient's right is on the image left.</p>

What it segments, in one pass (39 structures, 0.4 mm grid):

- maxilla and mandible
- left and right maxillary sinus
- left and right mandibular canal (inferior alveolar nerve canal)
- pharynx (airway)
- each of the 32 permanent teeth, numbered in FDI order (11–18, 21–28, 31–38, 41–48)

On 48 held-out scans from two sources (Dice): all teeth 0.95, numbered teeth 0.94, mandible 0.98, maxilla 0.89–0.92,
maxillary sinuses 0.95–0.96, mandibular canals 0.82–0.88, airway 0.93. 791 of 792 teeth were found. About
10–14 seconds per scan on an RTX 4070.

Trained on DentVoxel (CC BY 4.0, doi:10.6084/m9.figshare.31239889) and PYCAD's own annotated CBCT scans.

## Model packages and versions

A model is a folder with `weights.safetensors` and `model.json` (architecture, label table, input spacing,
intensity normalisation, post-processing and its own benchmark). Each group of structures has its own version
line; a release is an immutable hub tag `<group>-v<x.y.z>`, and a new version is released only if it beats the
current one on the fixed benchmark.

## Reproducing the benchmark

`benchmark/` holds the evaluation code (Dice and normalised surface Dice per structure), the list of the 109
test scans, and the scripts used to run TotalSegmentator v3.1 and TotalSegmentator's networks for comparison.
See [benchmark/README.md](benchmark/README.md).

## Citation

If you use FennecSeg, please cite the paper:

```bibtex
@misc{mokhtari2026fennecseg,
  title         = {FennecSeg: Compact CT Segmentation Models that Match TotalSegmentator at a Fraction of the Compute},
  author        = {Mokhtari, Mohammed El Amine and Mokhtari, Nour Islam},
  year          = {2026},
  eprint        = {2611.38223},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2611.38223},
  url           = {https://arxiv.org/abs/2611.38223}
}
```

If you use the FennecLens body estimates (`fennecseg estimate`), please cite:

```bibtex
@misc{mokhtari2026fenneclens,
  title         = {FennecLens: Open Estimation of Age, Sex, Height and Weight from CT},
  author        = {Mokhtari, Mohammed El Amine and Mokhtari, Nour Islam},
  year          = {2026},
  eprint        = {2612.31303},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2612.31303},
  url           = {https://arxiv.org/abs/2612.31303}
}
```

The models are trained on the TotalSegmentator dataset; please also cite Wasserthal et al. (2023), below.

## Licence and attribution

Code and all model weights: [Apache License 2.0](LICENSE), © 2026 PYCAD.

The models are trained on the TotalSegmentator dataset (CC BY 4.0): Wasserthal J. et al., *TotalSegmentator:
Robust Segmentation of 104 Anatomic Structures in CT Images*, Radiology: Artificial Intelligence, 2023,
doi:10.1148/ryai.230024. FennecSeg is not affiliated with the TotalSegmentator authors.

limbs28 is also trained on ENHANCE.PET 1.6k (CC BY 4.0 sites: Leipzig, Careggi, UC Davis; doi:10.57760/sciencedb.34150),
whose UC Davis scan appears in the limbs28 panel above.

The FennecLens body estimates are also trained on the age, sex, weight and height published with ENHANCE.PET 1.6k
(Leipzig and Careggi sites, CC BY 4.0, doi:10.57760/sciencedb.34150) and these
collections of The Cancer Imaging Archive (TCIA): LIDC-IDRI (doi:10.7937/K9/TCIA.2015.LO9QL9SX, CC BY 3.0),
EAY131 / NCI-MATCH (doi:10.7937/c5ke-yx42), Mediastinal-Lymph-Node-SEG (doi:10.7937/qvaz-ja09),
Colorectal-Liver-Metastases (doi:10.7937/QXK2-QG03), CT Lymph Nodes (doi:10.7937/K9/TCIA.2015.AQIIDCNM, CC BY 3.0),
CPTAC-PDA (doi:10.7937/K9/TCIA.2018.SC20FO18), Spinal-Multiple-Myeloma-SEG (doi:10.7937/k4qv-hh78), Spine-Mets-CT-SEG
(doi:10.7937/kh36-ds04), Adrenal-ACC-Ki67-Seg (doi:10.7937/1fpg-vm46) and HCC-TACE-Seg (doi:10.7937/TCIA.5FNA-0924),
CC BY 4.0 unless stated. Clark K. et al., The Cancer Imaging Archive (TCIA): maintaining and operating a public
information repository, J Digit Imaging 2013, doi:10.1007/s10278-013-9622-7.
Their image model starts from ImageNet-1k pretrained ConvNeXt-Tiny weights (timm `convnext_tiny.fb_in1k`,
Apache-2.0) and is then trained on CT projections.

FennecSeg is a research tool. It is not a medical device and must not be used for diagnosis or treatment
decisions.

## Contact

PYCAD, [pycad.co](https://pycad.co). For custom models and commercial support: mohammed@pycad.co.
