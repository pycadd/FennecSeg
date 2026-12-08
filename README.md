<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/fennecseg-lockup-dark.svg">
    <img src="docs/brand/fennecseg-lockup-light.svg" alt="FennecSeg" width="410">
  </picture>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2611.38223-b31b1b.svg)](https://arxiv.org/abs/2611.38223)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20models-amine0110%2Ffennecseg-yellow)](https://huggingface.co/amine0110/fennecseg)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

<p align="center"><img src="docs/hero.png" alt="FennecSeg predictions on a CT scan: 3D render, coronal and sagittal slices" width="100%"></p>

Compact, fast 3D CT segmentation models, one small network per group of structures, and a library to run them
on any CT scan. No TotalSegmentator or nnU-Net installation needed.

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

<p align="center"><img src="docs/models.png" alt="abdomen14, thorax7, vessels14, spine26, ribs26, skeleton11, muscles10 and organs9 predictions with their benchmark scores, and the premium limbs28 model on a head-to-toe scan" width="100%"></p>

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
    <img src="docs/brand/roadmap-light.svg" alt="FennecSeg progress: free models abdomen14, thorax7, vessels14, spine26, ribs26, skeleton11, muscles10 and organs9 released; premium model limbs28 released, a tumour model in training" width="100%">
  </picture>
</p>

| | tier | what | status |
|---|---|---|---|
| ✅ | free | `abdomen14`, `thorax7`, `vessels14`, `spine26`, `ribs26`, `skeleton11`, `muscles10`, `organs9`: abdominal organs, lungs and heart, vessels, spine, ribs, large bones, muscles, brain, spinal cord, thyroid, bowel, bladder, prostate, kidney cysts | released |
| ✅ | premium | `limbs28`: arm, hand, leg and foot bones ([access](#premium-models)) | released |
| 🔄 | premium | tumour model: one "lesion" class for tumours and enlarged lymph nodes | training now |
| 🗓️ | tool | CPU and Apple GPU support (`--device auto`) | in development |
| ✅ | tool | [3D Slicer extension](https://github.com/pycadd/SlicerFennecSeg) | released; Extensions Manager listing in progress |
| 🗓️ | tool | Orthanc plugin | planned |
| 🗓️ | tool | FennecLens: measurements from the segmentations (volumes, body composition) | planned |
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

## Model packages and versions

A model is a folder with `weights.safetensors` and `model.json` (architecture, label table, input spacing,
intensity normalisation, post-processing and its own benchmark). Each group of structures has its own version
line; a release is an immutable hub tag `<group>-v<x.y.z>`, and a new version is released only if it beats the
current one on the fixed benchmark.

## Premium models

Premium models are trained on additional public data and cover structures TotalSegmentator does not have.
Their weights are in gated Hugging Face repositories and are licensed commercially, by agreement with PYCAD.

| model | structures | Dice | held-out scans |
|---|---|---|---|
| [`limbs28`](https://huggingface.co/amine0110/fennecseg-limbs28) 0.1.0 | humeri, scapulae, femurs, radii, ulnae, carpals, metacarpals, fingers, patellae, tibiae, fibulae, tarsals, metatarsals, toes | 0.922 | 74 |

Request access on the model's page. Once it is approved, log in once with `hf auth login` (or set `HF_TOKEN`)
and use the model like the others: `fennecseg predict scan.nii.gz -o seg.nii.gz --model limbs28`. Without
access, the library says how to request it.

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

The models are trained on the TotalSegmentator dataset; please also cite Wasserthal et al. (2023), below.

## Licence and attribution

Code and the free model weights: [Apache License 2.0](LICENSE), © 2026 PYCAD. Premium model weights: commercial
licence by agreement with PYCAD (see each model's page).

The models are trained on the TotalSegmentator dataset (CC BY 4.0): Wasserthal J. et al., *TotalSegmentator:
Robust Segmentation of 104 Anatomic Structures in CT Images*, Radiology: Artificial Intelligence, 2023,
doi:10.1148/ryai.230024. FennecSeg is not affiliated with the TotalSegmentator authors.

limbs28 is also trained on ENHANCE.PET 1.6k (CC BY 4.0 sites: Leipzig, Careggi, UC Davis; doi:10.57760/sciencedb.34150),
whose UC Davis scan appears in the premium panel above.

FennecSeg is a research tool. It is not a medical device and must not be used for diagnosis or treatment
decisions.

## Contact

PYCAD, [pycad.co](https://pycad.co). For custom models and commercial support: mohammed@pycad.co.
