"""FennecLens 0.3 package evaluation (fusion.json, format 2): measurement members, stackers, release rule, "unknown".

Same numbers as FennecSeg-dev fenneclens/fusion.py FusionModel, written with numpy only (no pandas, no scikit-learn,
no pickle). Inputs: the measurement dict of one scan (estimate.Estimator.features) and the image member's estimates.

Members: "tree" (gradient-boosted trees), "ridge" (standardised linear / logistic), "phys" (robust linear model of
weight on body cross-section, fat, width, liver and heart), "hybrid" (a linear base plus trees on its residual).
Stackers: "avg" (fixed weights; on logits for sex), "nnls" (non-negative weights plus offset), "logit_lr".
Release rule ("release" in fusion.json): the estimate is the mean of the listed parts ("stack", "image" or a member).
"Unknown" ("rules"): a target is answered only when the scan covers the body region the rule needs and, where set,
its confidence is at least the cut-off fixed on the training scans (cut80 = 80% of the training scans answered).
"""
import math

import numpy as np

from .estimate import Trees

REGIONS = ["chest+abdomen", "chest+abdomen+pelvis"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)  # as in training
    return np.log(p / (1 - p))


def _num(feat, k):
    v = feat.get(k, np.nan)
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def region(feat):
    """Body regions the scan covers (as estimate.region_of in training)."""
    has = lambda ks: any(_num(feat, k) > 1 for k in ks)  # noqa: E731
    chest = has([k for k in feat if k.startswith("thorax7:lung") and k.endswith("_ml")])
    abd = has(["abdomen14:liver_ml", "abdomen14:kidney_left_ml", "abdomen14:kidney_right_ml"])
    pelvis = has(["skeleton11:hip_left_ml", "skeleton11:hip_right_ml"])
    legs = has([k for k in feat if k.startswith("limbs28:") and ("tibia" in k or "fibula" in k) and k.endswith("_ml")])
    head = has(["skeleton11:skull_ml"])
    if head and chest and abd and pelvis and legs:
        return "whole body"
    if chest and abd and pelvis:
        return "chest+abdomen+pelvis"
    if chest and abd:
        return "chest+abdomen"
    if abd and pelvis:
        return "abdomen+pelvis"
    return "chest only" if chest else ("abdomen only" if abd else "other")


def coverage(feat):
    g = lambda k: 0.0 if math.isnan(_num(feat, k)) else _num(feat, k)  # noqa: E731
    return {"pelvis": g("skeleton11:hip_left_ml") >= 150 and g("skeleton11:hip_right_ml") >= 150
                      and g("spine26:sacrum_ml") >= 80,
            "chest": g("thorax7:lung_upper_lobe_left_ml") >= 400 and g("thorax7:lung_upper_lobe_right_ml") >= 400,
            "abdomen": g("abdomen14:liver_ml") >= 500 and (g("abdomen14:kidney_left_ml") > 50
                                                           or g("abdomen14:kidney_right_ml") > 50)}


def _lin_weight(feat):
    """Physical inputs of the weight model (weight_extrap.lin_features in training)."""
    L = max(_num(feat, "scan_len_mm"), 50.0)
    body, fat, soft = _num(feat, "body_ml"), _num(feat, "fat_ml"), _num(feat, "soft_ml")
    f = {"log_area": np.log(body / L), "log_fat_area": np.log1p(fat / L), "log_soft_area": np.log1p(soft / L),
         "log_width": np.log(_num(feat, "body_width_mm")), "fat_frac": fat / body}
    for c in ("abdomen14:liver_ml", "thorax7:heart_ml"):
        e = _num(feat, c.replace("_ml", "_edge"))
        ok = (1.0 if math.isnan(e) else e) == 0
        v = _num(feat, c)
        f["log_" + c.split(":")[1]] = np.log(v) if ok and v > 1 else np.nan
    r = region(feat)
    for k in REGIONS:
        f["reg_" + k] = float(r == k)
    return {k: (np.nan if np.isinf(v) else float(v)) for k, v in f.items()}


class Lens:
    def __init__(self, spec):
        self.spec = spec

    def _tree(self, j, feat):
        x = np.array([_num(feat, c) for c in j["features"]], np.float32).astype(np.float64)  # float32 as in training
        p = float(Trees(j).predict(x)[0])
        return math.exp(p) if j.get("log_target") else p

    def _member(self, j, feat):
        k = j["kind"]
        if k == "tree":
            return self._tree(j, feat)
        if k == "ridge":
            x = np.array([_num(feat, c) for c in j["columns"]])
            med = np.array(j["median"], float)
            flags = np.array([math.isnan(_num(feat, c)) for c in j["flags"]], float)
            m = np.concatenate([np.where(np.isnan(x), med, x), flags])
            z = np.clip((m - np.array(j["mean"])) / np.array(j["sd"]), -5, 5)
            r = float(z @ np.array(j["coef"]) + j["intercept"])
            return float(_sigmoid(r)) if j["clf"] else (math.exp(r) if j["log"] else r)
        if k == "phys":
            f = _lin_weight(feat)
            vals = {c: (j["median"][c] if math.isnan(f.get(c, np.nan)) else f[c]) for c in j["columns"]}
            for c in j["missing_flags"]:
                vals[c + "_missing"] = float(math.isnan(f.get(c, np.nan)))
            s = sum((vals[n] - j["mean"][n]) / j["sd"][n] * j["coef"][n] for n in j["mean"])
            return math.exp(s + j["intercept"])
        if k == "hybrid":
            return self._member(j["base"], feat) + self._tree(j["tree"], feat)
        raise ValueError(k)

    @staticmethod
    def _weighted(x, w, b=0.0):
        a = ~np.isnan(x)
        tot = float((a * w).sum())
        return float(np.nansum(x * w) * (w.sum() / tot)) + b if tot > 0 else float("nan")

    def _stack(self, s, P):
        x = np.array([P.get(c, np.nan) for c in s["members"]], float)
        w = np.array(s["w"], float)
        if s["kind"] == "avg":
            return float(_sigmoid(self._weighted(_logit(x), w))) if s["on_logit"] else self._weighted(x, w)
        if s["kind"] == "nnls":
            return self._weighted(x, w, s["b"])
        if s["kind"] == "logit_lr":
            L = _logit(x)
            L = np.where(np.isnan(L), np.nanmean(L), L)
            return float(_sigmoid(L @ w + s["b"]))
        raise ValueError(s["kind"])

    def predict(self, feat, image):
        """feat: measurement dict; image: {"age", "weight_kg", "height_cm", "p_male"} from the image member.
        Returns {target: {"estimate", "answered", "why", ...}} in years, kg, cm and P(male)."""
        img = {"age": image.get("age"), "weight_kg": image.get("weight_kg"), "height_m": image.get("height_cm"),
               "sex": image.get("p_male")}
        cov, out = coverage(feat), {}
        for t, m in self.spec["targets"].items():
            P = {k: self._member(j, feat) for k, j in m["members"].items()}
            if img.get(t) is not None:
                P["image"] = float(img[t])
            st = self._stack(m["stacker"], P)
            parts = [st if k == "stack" else P["image"] if k == "image" else P[k[2:]]
                     for k in self.spec["release"][t]["mean_of"]]
            est = float(np.mean(parts))
            r = {"estimate": est}
            if "calibration" in m:
                conf = abs(float(_sigmoid(m["calibration"]["a"] * _logit(st) + m["calibration"]["b"])) - 0.5)
            else:
                w = m["interval"]["q"] * self._tree(m["interval"]["difficulty"], feat)
                conf = -2 * w
                r["interval_halfwidth"] = w
            rule = self.spec["rules"].get(t, {})
            why = []
            need = rule.get("coverage")
            if need == "chest_and_abdomen" and not (cov["chest"] and cov["abdomen"]):
                why.append("scan does not cover both chest and abdomen")
            if need == "chest_or_pelvis" and not (cov["chest"] or cov["pelvis"]):
                why.append("scan covers neither chest nor pelvis")
            cut = rule.get("min_conf")
            if cut and m["cuts"].get(cut) is not None and conf < m["cuts"][cut]:
                why.append("low confidence")
            r.update(answered=not why, why="; ".join(why), confidence=conf)
            out[t] = r
        return out
