"""Body estimates (FennecLens): age, sex, weight and height of the person in a CT, from FennecSeg measurements.

  from fennecseg import estimate
  est = estimate.load("lens")                   # or a local package folder / "lens@0.1.0"
  print(est.run(read_image("scan.nii.gz")))     # {"age": 61.2, "sex": "M", "p_male": 0.94, "weight_kg": ..., ...}

How: the CT is put in RAS orientation at 1.5 mm, the free FennecSeg models named in the package segment it, and
~400 measurements are taken (volume, density, extent and length per structure, plus body volume, fat and width).
lens 0.1 / 0.2: gradient-boosted trees, stored as plain JSON arrays (no pickle, no scikit-learn needed), turn them
into estimates. lens 0.3+: measurement models and stackers in fusion.json (lensfusion.py) plus an image model that
reads X-ray-like projections of the CT (lensimage.py), with "unknown" flags per estimate.
Missing structures (partial scans) are allowed: the trees route missing values as in training.

The estimates are statistical, for research and population studies, not for diagnosis or for any one patient's care.
"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

SP = 1.5
LONG_BONES = ("femur", "humerus", "tibia", "fibula", "radius", "ulna", "clavicula")


# ---------------------------------------------------------------- measurements (same code as the training data)

def resample_15(img):
    """RAS orientation, 1.5 mm isotropic, int16 (as the training measurements)."""
    img = nib.as_closest_canonical(img)
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    sp = np.array(img.header.get_zooms()[:3], float)
    if np.allclose(sp, SP, rtol=0.01):
        x = data
    else:
        L = [max(1, int(round(n * s / SP))) for n, s in zip(data.shape, sp)]
        x = F.interpolate(torch.from_numpy(data)[None, None], size=L, mode="trilinear",
                          align_corners=False)[0, 0].numpy()
    aff = np.diag([SP, SP, SP, 1.0])
    aff[:3, 3] = img.affine[:3, 3]
    return nib.Nifti1Image(x.astype(np.int16), aff)


def _main_axis_len(coords):
    if len(coords) < 10:
        return np.nan
    c = coords - coords.mean(0)
    v = np.linalg.svd(c[:: max(1, len(c) // 20000)], full_matrices=False)[2][0]
    p = c @ v
    return float((p.max() - p.min() + 1) * SP)


def measure(ct, lab, names, prefix):
    """Per structure: volume (ml), mean / SD / core HU, extent along the body axis, touches the scan edge,
    main-axis length of long bones."""
    out = {}
    n = len(names) + 1
    cnt = np.bincount(lab.ravel(), minlength=n)
    s1 = np.bincount(lab.ravel(), weights=ct.ravel(), minlength=n)
    s2 = np.bincount(lab.ravel(), weights=ct.ravel().astype(np.float64) ** 2, minlength=n)
    boxes = ndimage.find_objects(lab, max_label=n - 1)
    vml = SP ** 3 / 1000
    for i, name in enumerate(names, 1):
        k = f"{prefix}{name}"
        if cnt[i] == 0 or boxes[i - 1] is None:
            out[f"{k}_ml"] = 0.0
            continue
        sl = boxes[i - 1]
        m = lab[sl] == i
        mean = s1[i] / cnt[i]
        out[f"{k}_ml"] = round(cnt[i] * vml, 2)
        out[f"{k}_hu"] = round(mean, 1)
        out[f"{k}_hu_sd"] = round(float(np.sqrt(max(s2[i] / cnt[i] - mean ** 2, 0))), 1)
        core = ndimage.binary_erosion(m)
        if core.sum() > 20:
            out[f"{k}_hu_core"] = round(float(ct[sl][core].mean()), 1)
        out[f"{k}_z_mm"] = round((sl[2].stop - sl[2].start) * SP, 1)
        out[f"{k}_edge"] = int(any(s.start == 0 or s.stop == lab.shape[d] for d, s in enumerate(sl)))
        if name.rsplit("_", 1)[0] in LONG_BONES:
            out[f"{k}_len_mm"] = round(_main_axis_len(np.argwhere(m) + [s.start for s in sl]), 1)
    return out


def body_measures(ct):
    """Body volume, fat (-190..-30 HU) and soft tissue (-29..150 HU) inside it, scan length, maximum width."""
    body = ct > -500
    lab, n = ndimage.label(body)
    if n == 0:
        return {}
    body = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    body = ndimage.binary_fill_holes(body)
    vml = SP ** 3 / 1000
    widths = body.any(axis=1).sum(axis=0)
    return {"body_ml": round(body.sum() * vml, 1),
            "fat_ml": round((body & (ct >= -190) & (ct <= -30)).sum() * vml, 1),
            "soft_ml": round((body & (ct > -30) & (ct <= 150)).sum() * vml, 1),
            "scan_len_mm": round(ct.shape[2] * SP, 1),
            "body_width_mm": round(float(widths.max()) * SP, 1)}


# ---------------------------------------------------------------- trees

class Trees:
    """Gradient-boosted trees as arrays. Numeric split: x <= threshold goes left; a missing value (NaN) goes where
    the training said (missing_left)."""

    def __init__(self, d):
        self.features = d["features"]
        self.link = d["link"]  # "identity" (regression) or "logit" (probability of the positive class)
        self.baseline = float(d["baseline"])
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in d["trees"]]

    def raw(self, X):
        X = np.asarray(X, np.float64)
        if X.ndim == 1:
            X = X[None]
        out = np.full(len(X), self.baseline)
        rows = np.arange(len(X))
        for t in self.trees:
            node = np.zeros(len(X), np.int64)
            leaf = t["leaf"].astype(bool)
            while True:
                act = ~leaf[node]
                if not act.any():
                    break
                r, nd = rows[act], node[act]
                x = X[r, t["feature"][nd]]
                go_left = np.where(np.isnan(x), t["missing_left"][nd].astype(bool), x <= t["threshold"][nd])
                node[act] = np.where(go_left, t["left"][nd], t["right"][nd])
            out += t["value"][node]
        return out

    def predict(self, X):
        r = self.raw(X)
        return 1.0 / (1.0 + np.exp(-r)) if self.link == "logit" else r


# ---------------------------------------------------------------- package

class Estimator:
    def __init__(self, path):
        from .model import resolve
        self.path = resolve(path)
        self.manifest = json.loads((self.path / "model.json").read_text())
        if self.manifest.get("kind") != "estimator":
            raise ValueError(f"{self.path} is not an estimator package")
        self.lens, self._image, self.targets = None, None, {}
        if (self.path / "fusion.json").exists():  # lens 0.3+: measurement models + image member (lensfusion.py)
            from .lensfusion import Lens
            self.lens = Lens(json.loads((self.path / "fusion.json").read_text()))
        else:  # lens 0.1 / 0.2: one set of trees per target
            trees = json.loads((self.path / "trees.json").read_text())
            self.targets = {t: Trees(d) for t, d in trees.items()}
        self._models = None

    @property
    def segmentation(self):
        """{model family: exact version} the measurements must come from."""
        return self.manifest["segmentation"]

    def models(self, device="cpu", models_dir=None):
        """The segmentation models, from models_dir (folders fennecseg-<family>-v<version>) or the model hub."""
        from .model import load
        if self._models is None:
            self._models = {}
            for fam, ver in self.segmentation.items():
                local = Path(models_dir) / f"fennecseg-{fam}-v{ver}" if models_dir else None
                spec = str(local) if local and local.exists() else f"{fam}@{ver}"
                self._models[fam] = load(spec, device=device)
        return self._models

    def features(self, img, device="cpu", models_dir=None):
        """All measurements of one scan (dict), as in training."""
        from .inference import predict
        img = resample_15(img)
        ct = np.asanyarray(img.dataobj).astype(np.float32)
        feat = body_measures(ct)
        for fam, m in self.models(device, models_dir).items():
            lab = np.asanyarray(predict(m, img).dataobj).astype(np.uint8)
            feat.update(measure(ct, lab, list(m.labels.values()), f"{fam}:"))
        if self.lens is not None:  # image member: projections of the same 1.5 mm CT
            if self._image is None:
                from .lensimage import ImageMember
                self._image = ImageMember(self.path, device=device)
            feat.update({f"image:{k}": v for k, v in self._image.predict(ct).items()})
        return feat

    def from_features(self, feat):
        """Estimates from a measurement dict (missing keys = missing structures)."""
        if self.lens is not None:
            img = {k.split(":", 1)[1]: v for k, v in feat.items() if k.startswith("image:")}
            out, res = self.lens.predict(feat, img), {}
            for t, r in out.items():
                v = r["estimate"]
                if t == "sex":
                    res["sex"], res["p_male"] = ("M" if v >= 0.5 else "F"), round(v, 3)
                elif t == "height_m":
                    res["height_cm"] = round(v, 1)
                else:
                    res[t] = round(v, 1)
            for t, r in out.items():  # "unknown": the estimate is kept, the flag says whether to trust it
                key = {"height_m": "height_cm"}.get(t, t)
                res[f"{key}_answered"] = r["answered"]
                if r["why"]:
                    res[f"{key}_why"] = r["why"]
            return res
        res = {}
        for t, tr in self.targets.items():
            x = np.array([feat.get(c, np.nan) for c in tr.features], np.float64)
            v = float(tr.predict(x)[0])
            if t == "sex":
                res["sex"], res["p_male"] = ("M" if v >= 0.5 else "F"), round(v, 3)
            elif t == "height_m":
                res["height_cm"] = round(v, 1)
            else:
                res[t] = round(v, 1)
        return res

    def run(self, img, device="cpu", models_dir=None):
        return self.from_features(self.features(img, device, models_dir))


def load(path="lens"):
    return Estimator(path)
