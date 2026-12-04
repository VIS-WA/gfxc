"""Per-output accuracy criteria of the best-effort check on unlabelled data.

Without labels the best-effort check compares a plan's outputs with the CPU path's outputs on the same calibration
inputs. Before one rule covered the whole graph: top-1 agreement for a single class-score output, else
max |error| <= 1 LSB on every output. That rejected multi-output and regression models (detectors, gaze, keypoint
heatmaps, dense maps) for differences far below what changes their meaning. Here every graph output is a *head* with
a kind and is judged by what the kind means; a plan passes when every head passes.

Kinds and default rules (thresholds: DEFAULTS; sources below; `--out-tol` / compile(out_tol=) change them):

  class       class scores (vector; one element = a binary score): top-1 agreement with the CPU path >= the data
              kind's agreement (random inputs 99 %, real unlabelled inputs 100 - budget), as before.
  seg         per-position class decisions (softmax over channels, sigmoid masks): decision agreement over all
              positions >= the same agreement.
  heatmap     keypoint heatmaps [H, W, K] (or [K, H, W]): per sample and keypoint the plan's peak (argmax) lies within
              `cells` (1) cell of the CPU peak; >= the same agreement of the (sample, keypoint) pairs.
  detection   score + box heads: detections = (candidate, class) pairs scoring >= `score` (0.25); detections added
              or lost <= `flips` % of the CPU's detections (default: the data kind's allowance, as for class: 1 % on
              random inputs, the budget on real ones) and IoU >= `iou` (0.5) between the
              plan's and the CPU's box of every candidate both detect. A candidate whose CPU score is within `band` (1) LSB of the threshold (its decision changes when
              any input of its score moves by that much) is counted separately: the CPU path itself decides it only
              to its own quantisation resolution.
  dense       dense maps (depth, image-to-image, super-resolution): PSNR vs the CPU path >= `psnr` (40 dB), peak =
              the tensor's full 8-bit range (255 LSB).
  regression  small vectors / scalars (gaze, landmarks, gains): max |error| <= `frac` (1 %) of the output's
              dequantised representable range (255 LSB for 8-bit).
  lsb         unknown kind (fallback, the earlier rule): max |error| <= `lsb` (1) LSB.
  gate        (relaxed criteria only) one value thresholded outside the graph (a reduction of a THRESHOLD mask,
              or a name saying gate / trigger / wake / motion): for EVERY threshold t the plan's decision (value >= t)
              agrees with the CPU path's on >= the data kind's agreement of the samples; a stated `lsb` tolerance
              (--out-tol lsb=N@NAME) accepts max |error| <= N instead.

Criteria modes (compile(out_criteria=), CLI --out-criteria, env GFXC_OUT_CRITERIA):
  relaxed (default)  regression outputs also pass on their spread: per output component j, mean squared error vs
              the CPU path <= `var` x the variance of the CPU path's component j over the calibration set (var default
              = the agreement allowance: the budget in points / 100 on real data, 1 % on random inputs), i.e. the
              R^2 of the plan's outputs against the CPU path's stays >= 1 - var; components whose CPU spread is
              <= CONST_SPREAD_LSB keep the range rule. A component passes on either rule, so relaxed never rejects
              what strict accepts for these kinds. One-value gate outputs are inferred (above), and output kinds the
              graph declares (Graph.output_kinds, e.g. the gaze regressor) apply below any --output-kind.
  strict      the v1.4.3 rules unchanged (range rule for regression, no gate kind, declared kinds ignored).

Sources of the defaults (papers in Papers; notes):
  * 99 % agreement / 1 % fraction: MLPerf Inference (Reddi et al., ISCA 2020, arXiv 1911.02549, Sec. III-B / Table I):
    an implementation must reach "within 1% of the FP32 reference model's accuracy" (99 % of reference quality);
    the 1 % is applied to decisions (agreement) and, for regression outputs, to the error relative to the range.
  * IoU 0.5: PASCAL VOC (Everingham et al., IJCV 2010, doi 10.1007/s11263-009-0275-4, p. 314, Sec. 4.2): "To be
    considered a correct detection, the overlap ratio ... must exceed 0.5 (50%)"; duplicates count as false
    detections, hence one-to-one matching per candidate and no added detections.
  * score 0.25: Ultralytics YOLO default prediction confidence (ultralytics/cfg/default.yaml: "conf: ... defaults:
    predict=0.25, val=0.001").
  * heatmap 1 cell: argmax decoding is only "a coarse location" and the standard decoder shifts it by 0.25 cell toward
    the second maximum (DARK, Zhang et al., CVPR 2020, arXiv 1910.06278, pp. 2-3), so the decoded position already
    carries sub-cell error; a peak moved by more than one cell is a different localisation.
  * PSNR 40 dB: int8 super-resolution models lose 0-0.33 dB PSNR against their float versions (MAI 2021 quantized SR
    challenge, Ignatov et al., CVPRW 2021, arXiv 2105.07825, p. 4, Table 1: 0.15 / 0.18 / 0.33 dB; PAMS, Li et al.,
    ECCV 2020, arXiv 2011.04212: 8-bit EDSR 27.565 vs 27.562 dB). A plan error at 40 dB vs the CPU path, independent
    of the model's own error, lowers a 30 dB model's PSNR vs ground truth by 10 log10(1 + 10^-1) = 0.41 dB, the
    order of those quantisation losses (derivation ours).
Kind inference (infer) uses shapes, the op that makes the value (SOFTMAX / LOGISTIC / other) and output-name hints;
what it cannot tell apart (e.g. a 2-value gaze regressor from a 2-class classifier, a one-scale raw YOLO grid) keeps
the earlier rule and is fixed with `--output-kind NAME=KIND` (compile(output_kinds=)).

Everything here is deterministic: numpy on the integer outputs, ties in peaks resolved as sets, no random state.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

KINDS = ("class", "seg", "heatmap", "detection", "dense", "regression", "lsb", "gate")
OUT_CRITERIA = ("relaxed", "strict")      # criteria modes (module notes)
CONST_SPREAD_LSB = 2.0                    # a regression component whose CPU std is <= this keeps the range rule (the
                                          # calibration guard's near-constant spread, pipeline.CALIB_NEAR_CONST_LSB)
REDUCE_OPS = ("MEAN", "SUM", "REDUCE_MAX", "REDUCE_MIN", "REDUCE_PROD")
FAMILIES = ("yolo", "yolox", "yolo_dec", "yolo8", "ssd", "anchor")
DEFAULTS = {
    "class": {"agree": None},                 # None: the data kind's agreement (agree_min)
    "seg": {"agree": None},
    "heatmap": {"agree": None, "cells": 1},
    "detection": {"iou": 0.5, "score": 0.25, "band": 1, "flips": None},   # flips: % of CPU detections; None = 100 - agree_min
    "dense": {"psnr": 40.0},
    "regression": {"frac": 0.01, "var": None},   # var: relaxed spread rule, None = the agreement allowance
    "lsb": {"lsb": 1},
    "gate": {"agree": None, "lsb": None},        # lsb: a stated tolerance (max |error|) that also passes
}
VALUE_PASS = ("QUANTIZE", "DEQUANTIZE", "RESHAPE", "SQUEEZE", "EXPAND_DIMS")


class HeadSpecError(ValueError):
    """A bad --output-kind / --out-tol entry (the pipeline turns it into a one-line CompileError)."""


@dataclass
class Head:
    name: str                       # graph output
    tensor: str                     # the tensor compared (pipeline.score_tensor: the integer tensor behind it)
    index: int                      # position in g.outputs
    kind: str
    source: str                     # "override" | "inferred: <why>" | "fallback: <why>"
    params: dict = field(default_factory=dict)
    act: str | None = None          # "softmax" | "logistic" | None (logits / values)
    group: int | None = None        # detection group id (several outputs can form one detection head)
    role: str | None = None         # detection: "boxes" | "scores" | "packed"
    family: str | None = None       # detection decoder (FAMILIES)
    anchors: int = 1                # yolo raw grids: anchors per cell
    layout: str = "nhwc"            # heatmap: "nhwc" | "nchw"
    mode: str = "strict"            # criteria mode (OUT_CRITERIA): relaxed adds the regression spread rule

    def public(self, agree_min: float = 99.0) -> dict:
        d = {"output": self.name, "kind": self.kind, "source": self.source, "params": dict(self.params),
             "criteria": self.mode, "criterion": rule_text(self, agree_min)}
        if self.tensor != self.name:
            d["compared_tensor"] = self.tensor
        if self.kind == "detection":
            d.update(group=self.group, role=self.role, family=self.family)
            if self.family in ("yolo", "yolox"):
                d["anchors"] = self.anchors
        if self.kind == "heatmap" and self.layout != "nhwc":
            d["layout"] = self.layout
        return d


# ------------------------------------------------------------------ graph helpers
def value_op(g, n: str) -> tuple[str | None, list]:
    """(type of the op that makes the value of tensor n, the ops walked) through quantize / dequantize / shape-only
    ops; None for a graph input."""
    walked, cur = [], n
    for _ in range(16):
        p = next((op for op in g.ops if cur in op.outputs), None)
        if p is None:
            return None, walked
        walked.append(p)
        if p.type in VALUE_PASS and p.inputs:
            cur = p.inputs[0]
            continue
        return p.type, walked
    return None, walked


def _act(g, n: str) -> str | None:
    t, _ = value_op(g, n)
    return {"SOFTMAX": "softmax", "LOGISTIC": "logistic"}.get(t)


def _qparams(g, n: str) -> tuple[float, float, int]:
    """(scale, zero point, number of levels - 1) of an integer tensor; (1, 0, 255) when it has no quantisation."""
    t = g.t(n)
    if t.quant is None or t.dtype.startswith("float"):
        return 1.0, 0.0, 255
    s = float(np.asarray(t.quant.s, np.float64).reshape(-1)[0])
    zp = float(np.asarray(t.quant.zp, np.float64).reshape(-1)[0])
    info = np.iinfo(np.dtype(t.dtype))
    return s, zp, int(info.max) - int(info.min)


def _deq(g, n: str, a) -> np.ndarray:
    s, zp, _ = _qparams(g, n)
    return (np.asarray(a, np.float64) - zp) * s


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


# ------------------------------------------------------------------ specs (CLI / API)
KIND_RE = re.compile(r"^(.*)=(" + "|".join(KINDS) + r")(?::(.*))?$")


def parse_kind_specs(spec) -> dict:
    """--output-kind entries ['NAME=KIND[:opt=v,...]'] or a dict {NAME: 'KIND[:opts]' | {'kind':..,..}}
    -> {target: {'kind': K, opts...}}. NAME = a graph output name, '#i' (output index) or '*' (all outputs).
    Detection options: family (FAMILIES), anchors (int), group (int); heatmap: layout nchw|nhwc; also any
    --out-tol key of the kind (e.g. 'regression:frac=0.05')."""
    if not spec:
        return {}
    items = spec.items() if isinstance(spec, dict) else []
    out = {}
    if not isinstance(spec, dict):
        for s in spec:
            m = KIND_RE.match(str(s).strip())
            if not m or not m.group(1):
                raise HeadSpecError(f"--output-kind {s!r}: expected NAME=KIND[:option=value,...] with KIND one of "
                                    f"{', '.join(KINDS)}")
            items = list(items) + [(m.group(1), m.group(2) + (":" + m.group(3) if m.group(3) else ""))]
    for target, v in items:
        if isinstance(v, dict):
            d = dict(v)
        else:
            kind, _, opts = str(v).partition(":")
            d = {"kind": kind}
            for kv in filter(None, opts.split(",")):
                if "=" in kv:
                    k, _, val = kv.partition("=")
                    d[k.strip()] = val.strip()
                elif kv.strip() in FAMILIES:
                    d["family"] = kv.strip()
                else:
                    raise HeadSpecError(f"--output-kind {target}={v}: option {kv!r} is not key=value or a detection "
                                        f"family ({', '.join(FAMILIES)})")
        if d.get("kind") not in KINDS:
            raise HeadSpecError(f"--output-kind {target}: kind {d.get('kind')!r} not one of {', '.join(KINDS)}")
        if "family" in d and d["family"] not in FAMILIES:
            raise HeadSpecError(f"--output-kind {target}: detection family {d['family']!r} not one of "
                                f"{', '.join(FAMILIES)}")
        out[str(target)] = d
    return out


def parse_tols(spec) -> list[tuple[str | None, str, float]]:
    """--out-tol entries ['KEY=VALUE[@TARGET]'] or a dict ({KEY: v} for every head, {TARGET: {KEY: v}} for one target)
    -> [(target or None, key, value)]. TARGET = an output name, '#i' or a kind name."""
    if not spec:
        return []
    out = []
    if isinstance(spec, dict):
        for k, v in spec.items():
            if isinstance(v, dict):
                out += [(str(k), str(kk), float(vv)) for kk, vv in v.items()]
            else:
                out.append((None, str(k), float(v)))
        return out
    for s in spec:
        body, _, target = str(s).partition("@")
        k, eq, v = body.partition("=")
        try:
            val = float(v)
        except ValueError:
            val = None
        if not eq or val is None or not k.strip():
            raise HeadSpecError(f"--out-tol {s!r}: expected KEY=NUMBER[@TARGET] (keys: "
                                f"{', '.join(sorted({k for d in DEFAULTS.values() for k in d}))})")
        out.append((target.strip() or None, k.strip(), val))
    return out


# ------------------------------------------------------------------ inference
def _shape(g, n):
    return tuple(int(d) for d in g.t(n).shape[1:])


def _nonunit(sh):
    return [d for d in sh if d != 1]


def _box_name(n):
    s = n.lower()
    return ("box" in s or "bbox" in s) and not any(w in s for w in ("score", "class", "conf", "prob"))


def _score_name(n):
    s = n.lower()
    return any(w in s for w in ("score", "class_pred", "conf", "prob"))


def _detection_groups(g, heads: list[Head]) -> None:
    """Mark the detection heads that shapes / names identify reliably (in place)."""
    gid = 0
    free = [h for h in heads if h.kind is None and not g.t(h.tensor).dtype.startswith("float")]
    # (a) paired boxes [N, >=4] + scores [N] / [N, 1] / [N, C] with the same candidate count N (SSD, BlazeFace, palm)
    r3 = [h for h in free if len(_shape(g, h.tensor)) >= 1 and _shape(g, h.tensor)[0] > 1]
    boxes = [h for h in r3 if len(_shape(g, h.tensor)) == 2 and _shape(g, h.tensor)[1] >= 4]
    for b in boxes:
        n = _shape(g, b.tensor)[0]
        cands = [h for h in r3 if h is not b and h.kind is None and _shape(g, h.tensor)[0] == n
                 and (len(_shape(g, h.tensor)) == 1 or len(_shape(g, h.tensor)) == 2)]
        named = [h for h in cands if _score_name(h.name)]
        if _box_name(b.name) and len(named) == 1:
            s = named[0]
        elif len(cands) == 1 and not _score_name(b.name) and (_shape(g, b.tensor)[1] == 4
                                                              or _box_name(b.name)):
            s = cands[0]
        else:
            continue
        if _shape(g, s.tensor)[-1] == 4 and len(_shape(g, s.tensor)) == 2 and not _score_name(s.name):
            continue                                       # two box-like tensors: not a score / box pair
        fam = "ssd" if any(w in (b.name + s.name).lower() for w in ("box_encodings", "class_predictions")) else "anchor"
        why = (f"inferred: {fam} detection, boxes {b.name} + scores {s.name} ({n} candidates"
               f"{', names' if _box_name(b.name) and _score_name(s.name) else ', shapes'})")
        for h, role in ((b, "boxes"), (s, "scores")):
            h.kind, h.group, h.role, h.family, h.source = "detection", gid, role, fam, why
        gid += 1
    # (b) decoded YOLO: [N, 5 + C] channels last (v5 export, objectness) or [4 + C, N] channels first (v8 export)
    for h in free:
        sh = _shape(g, h.tensor)
        if h.kind is not None or len(sh) != 2:
            continue
        a, b = sh
        fam = "yolo_dec" if a >= 2 * b and b >= 6 else "yolo8" if b >= 2 * a and a >= 5 else None
        if fam:
            h.kind, h.group, h.role, h.family = "detection", gid, "packed", fam
            h.source = (f"inferred: decoded YOLO detections {list(sh)} ("
                        + ("candidates x [x, y, w, h, objectness, classes]" if fam == "yolo_dec" else
                           "[x, y, w, h, classes] x candidates") + ")")
            gid += 1
    # (c) raw YOLO grids: >= 2 outputs [H, W, Ch] with the same Ch on a x2 pyramid; 3 anchors (YOLOv3 / v5) when
    #     Ch = 3 (5 + C), else anchor-free 4 + 1 + C (YOLOX)
    grids = [h for h in free if h.kind is None and len(_shape(g, h.tensor)) == 3
             and min(_shape(g, h.tensor)[:2]) > 1 and _act(g, h.tensor) is None]
    by_ch: dict = {}
    for h in grids:
        by_ch.setdefault(_shape(g, h.tensor)[2], []).append(h)
    for ch, hs in by_ch.items():
        hw = sorted({_shape(g, h.tensor)[:2] for h in hs})
        pyramid = len(hs) >= 2 and len(hw) == len(hs) and all(
            hw[i + 1][0] == 2 * hw[i][0] and hw[i + 1][1] == 2 * hw[i][1] for i in range(len(hw) - 1))
        if not pyramid or ch < 6:
            continue
        a, fam = (3, "yolo") if ch % 3 == 0 and ch // 3 >= 6 else (1, "yolox")
        for h in hs:
            h.kind, h.group, h.role, h.family, h.anchors = "detection", gid, "packed", fam, a
            h.source = (f"inferred: raw {'YOLOv5-style' if a == 3 else 'YOLOX-style'} grid {list(_shape(g, h.tensor))}"
                        f" ({a} anchor(s) x (5 + {ch // a - 5}) channels; one of {len(hs)} pyramid levels)")
            gid += 1


def _is_gate(g, h: "Head") -> str | None:
    """why one value is a gate (thresholded outside the graph), or None: a reduction of a THRESHOLD output
    (a share of positions past a threshold), or a name saying gate / trigger / wake / motion."""
    t, walked = value_op(g, h.tensor)
    if t in REDUCE_OPS and walked:
        src = next((op for op in g.ops if walked[-1].inputs and walked[-1].inputs[0] in op.outputs), None)
        if src is not None and src.type == "THRESHOLD":
            return f"a {t} of a THRESHOLD mask (a score compared with a threshold outside the graph)"
    if re.search(r"gate|trigger|wake|motion", h.name.lower()) and h.act is None:
        return "name says gate / trigger / wake / motion"
    return None


def infer(g, out_names: list[str], legacy_classifier: bool, relaxed: bool = False) -> list[Head]:
    """Kind of every graph output (tensor = the compared tensor, out_names[i]). legacy_classifier: the earlier rule
    called the (single) output a classifier. relaxed: one-value gates are a kind of their own."""
    heads = [Head(n, t, i, None, "") for i, (n, t) in enumerate(zip(g.outputs, out_names))]
    for h in heads:
        h.act = _act(g, h.tensor)
        if g.t(h.tensor).dtype.startswith("float"):
            h.kind, h.source = "lsb", "fallback: float output with no integer tensor behind it (bit-exact only)"
    _detection_groups(g, heads)
    single = len(heads) == 1
    for h in heads:
        if h.kind is not None:
            continue
        sh = _shape(g, h.tensor)
        nu = _nonunit(sh)
        low = h.name.lower()
        if len(nu) >= 2 and (re.search(r"heat ?map", low) or re.search(r"(^|[^a-z])hm([^a-z]|$)", low)):
            h.kind, h.source = "heatmap", "inferred: name says heatmap"
            if len(sh) == 3 and value_op(g, h.tensor)[0] == "TRANSPOSE":
                h.layout = "nchw"
        elif len(nu) >= 2 and re.search(r"mask|seg", low):
            h.kind, h.source = "seg", "inferred: name says mask / segmentation"
        elif re.search(r"landmark|keypoint_coord|coords?$", low) and h.act is None:
            h.kind, h.source = "regression", "inferred: name says landmark coordinates"
        elif _box_name(h.name) and h.act is None:
            h.kind, h.source = "regression", "inferred: name says box coordinates (no score tensor paired)"
        elif len(nu) == 0 and relaxed and h.act != "logistic" and _is_gate(g, h):
            h.kind, h.source = "gate", "inferred: " + _is_gate(g, h)
        elif len(nu) == 0:
            h.kind, h.source = (("class", "inferred: one sigmoid score (binary decision at 0.5)") if h.act == "logistic"
                                else ("regression", "inferred: one value"))
        elif len(nu) == 1:
            if h.act == "softmax":
                h.kind, h.source = "class", "inferred: softmax class scores"
            elif single and (legacy_classifier or g.t(h.name).dtype.startswith("float")):
                h.kind, h.source = "class", "inferred: the model's only output is a score vector (classifier)"
            else:
                h.kind, h.source = "regression", ("inferred: a vector of sigmoid values among several outputs"
                                                  if h.act == "logistic" else
                                                  "inferred: a value vector among several outputs")
        elif len(sh) == 3 and min(sh[:2]) >= 1 and max(sh[:2]) > 1:
            c = sh[2]
            if h.act == "softmax":
                h.kind, h.source = "seg", "inferred: per-position softmax"
            elif h.act == "logistic" and c != 3:
                h.kind, h.source = "seg", "inferred: per-position sigmoid decisions"
            elif c <= 3:
                h.kind, h.source = "dense", f"inferred: dense map with {c} channel(s)"
            else:
                h.kind, h.source = "lsb", (f"fallback: {c}-channel map with no activation (raw head or features; "
                                           f"--output-kind tells)")
        elif len(sh) == 2:
            h.kind, h.source = "regression", f"inferred: {sh[0]} rows of {sh[1]} values (coordinates)"
        else:
            h.kind, h.source = "lsb", "fallback: shape not recognised"
    if single and legacy_classifier and heads[0].kind == "lsb" and heads[0].source.startswith("fallback"):
        heads[0].kind = "class"                       # unknown kind: the earlier rule for this output (top-1)
        heads[0].source = "fallback: " + heads[0].source[10:] + "; the earlier classifier rule"
    return heads


def _target_heads(heads, target: str, what: str):
    if target == "*":
        return list(heads)
    if target.startswith("#") and target[1:].isdigit():
        i = int(target[1:])
        if i >= len(heads):
            raise HeadSpecError(f"{what} {target}: the model has {len(heads)} output(s)")
        return [heads[i]]
    hs = [h for h in heads if h.name == target or h.tensor == target]
    if not hs:
        hs = [h for h in heads if h.kind == target] if target in KINDS else []
        if not hs and target not in KINDS:
            raise HeadSpecError(f"{what} {target}: no graph output of that name (outputs: "
                                f"{', '.join(h.name for h in heads)})")
    return hs


def build(g, out_names: list[str], legacy_classifier: bool, kinds=None, tols=None,
          quiet_legacy: bool = True, mode: str = "strict") -> list[Head] | None:
    """The heads of the unlabelled best-effort check, or None when the earlier rule applies unchanged (one output
    whose inferred kind is what that rule assumed, no override, no tolerance): plans stay identical there.
    mode (OUT_CRITERIA): "relaxed" also infers gates and applies the kinds the graph declares (Graph.output_kinds,
    below any --output-kind for the same output); "strict" = the v1.4.3 rules."""
    if mode not in OUT_CRITERIA:
        raise HeadSpecError(f"output criteria {mode!r}: one of {', '.join(OUT_CRITERIA)}")
    kinds = parse_kind_specs(kinds)
    tols = parse_tols(tols)
    declared = parse_kind_specs(getattr(g, "output_kinds", None) or {}) if mode == "relaxed" else {}
    heads = infer(g, out_names, legacy_classifier, relaxed=mode == "relaxed")
    for h in heads:
        h.mode = mode
    gid = max([h.group for h in heads if h.group is not None], default=-1) + 1
    user = set(kinds)
    kinds = {**{t: d for t, d in declared.items() if t not in user}, **kinds}
    for target, d in kinds.items():
        for h in _target_heads(heads, target, "--output-kind"):
            if g.t(h.tensor).dtype.startswith("float"):
                h.source += "; --output-kind ignored (no integer tensor behind this float output to measure in)"
                continue
            h.kind, h.source = d["kind"], ("override" if target in user else
                                           "declared by the graph (Graph.output_kinds)")
            h.group = h.role = h.family = None
            if h.kind == "detection":
                h.family = d.get("family") or ("ssd" if "box_encodings" in h.name else "yolo")
                h.anchors = int(d.get("anchors", d.get("a", 3 if h.family == "yolo" else 1)))
                h.role = d.get("role") or ("packed" if h.family in ("yolo", "yolox", "yolo_dec", "yolo8") else
                                           "boxes" if _box_name(h.name) else "scores")
                h.group = int(d["group"]) + 1000 if "group" in d else gid
                gid += 1
            if h.kind == "heatmap" and d.get("layout"):
                h.layout = d["layout"]
            for k, v in d.items():
                if k in DEFAULTS[h.kind]:
                    h.params[k] = float(v)
    for h in heads:
        h.params = {**DEFAULTS[h.kind], **h.params}
    for target, k, v in tols:
        hs = list(heads) if target is None else _target_heads(heads, target, "--out-tol")
        hit = [h for h in hs if k in DEFAULTS[h.kind]]
        if not hit and target is not None:
            raise HeadSpecError(f"--out-tol {k}={v:g}@{target}: {k!r} is not a tolerance of kind "
                                f"{', '.join(sorted({h.kind for h in hs}))} (keys: "
                                f"{', '.join(sorted({kk for h in hs for kk in DEFAULTS[h.kind]}))})")
        if not hit and not any(k in d for d in DEFAULTS.values()):
            raise HeadSpecError(f"--out-tol {k}: unknown key (keys: "
                                f"{', '.join(sorted({kk for d in DEFAULTS.values() for kk in d}))})")
        for h in hit:
            h.params[k] = v
    _check_groups(g, heads)
    if quiet_legacy and not kinds and not tols and len(heads) == 1 and heads[0].kind != "gate":
        h = heads[0]
        if (legacy_classifier and h.kind == "class") or (not legacy_classifier and h.kind == "lsb"):
            return None
    return heads


def _check_groups(g, heads):
    """A detection group needs a packed head, or boxes + scores; single box / score overrides pair by group id."""
    groups: dict = {}
    for h in heads:
        if h.kind == "detection":
            groups.setdefault(h.group, []).append(h)
    for gid, hs in groups.items():
        roles = sorted(h.role for h in hs)
        if roles == ["packed"] * len(hs) and len(hs) == 1:
            continue
        if roles != ["boxes", "scores"]:
            raise HeadSpecError(f"detection outputs {', '.join(h.name for h in hs)}: a detection head is one packed "
                                f"tensor or one boxes + one scores tensor with the same candidate count (pair them "
                                f"with group=<n>, role=boxes|scores)")
        b, s = (hs[0], hs[1]) if hs[0].role == "boxes" else (hs[1], hs[0])
        if _shape(g, b.tensor)[0] != _shape(g, s.tensor)[0]:
            raise HeadSpecError(f"detection boxes {b.name} and scores {s.name} have different candidate counts")


# ------------------------------------------------------------------ metrics
def _threshold(g, h: Head) -> float:
    """Decision threshold of a one-channel score: 0.5 for a sigmoid output; 0 for a logit (its dequantised range
    spans 0); else the middle of the range (e.g. a 0 / 255 mask)."""
    if h.act == "logistic":
        return 0.5
    s, zp, lv = _qparams(g, h.tensor)
    info = np.iinfo(np.dtype(g.t(h.tensor).dtype)) if not g.t(h.tensor).dtype.startswith("float") else None
    lo, hi = ((info.min - zp) * s, (info.max - zp) * s) if info is not None else (-1.0, 1.0)
    return 0.0 if lo < 0 < hi else (lo + hi) / 2


def _decisions(g, h: Head, a) -> np.ndarray:
    """Per-position class decisions of a class / seg head, [n, positions]."""
    n = len(a)
    sh = _shape(g, h.tensor)
    if h.kind == "class":
        v = a.reshape(n, -1)
        if v.shape[1] > 1:
            return v.argmax(1)[:, None]
        return _deq(g, h.tensor, v) >= _threshold(g, h)
    c = sh[-1] if len(sh) else 1
    if c > 1 and h.act != "logistic":
        return a.reshape(n, -1, c).argmax(2)
    return (_deq(g, h.tensor, a) >= _threshold(g, h)).reshape(n, -1)


def _peak_ok(g, h: Head, y, r) -> np.ndarray:
    """[n, K] bool: the plan's peak lies within `cells` of a CPU peak (both as sets: ties kept)."""
    n = len(y)
    sh = _shape(g, h.tensor)
    y = np.asarray(y).reshape((n,) + sh).astype(np.int64)
    r = np.asarray(r).reshape((n,) + sh).astype(np.int64)
    if h.layout == "nchw":
        y, r = y.transpose(0, 2, 3, 1), r.transpose(0, 2, 3, 1)
    if y.ndim == 3:                                   # [n, H, W]: one map
        y, r = y[..., None], r[..., None]
    pc = r == r.max(axis=(1, 2), keepdims=True)
    pp = y == y.max(axis=(1, 2), keepdims=True)
    c = int(h.params.get("cells", 1))
    H, W = pc.shape[1:3]
    pad = np.pad(pc, ((0, 0), (c, c), (c, c), (0, 0)))
    dil = np.zeros_like(pc)
    for dy in range(2 * c + 1):
        for dx in range(2 * c + 1):
            dil |= pad[:, dy:dy + H, dx:dx + W, :]
    return (dil & pp).any(axis=(1, 2))


def _det_arrays(g, hs: list[Head], ys: dict, delta: int = 0):
    """(scores [n, cand, cls], boxes xywh [n, cand, 4]) of one detection group; delta shifts every integer input of
    the scores by that many LSB (guard band; scores rise with their inputs)."""
    def dq(h, a, d=0):
        return _deq(g, h.tensor, np.asarray(a, np.float64) + d)
    p = next((h for h in hs if h.role == "packed"), None)
    if p is not None:
        a = np.asarray(ys[p.name])
        n = len(a)
        sh = _shape(g, p.tensor)
        if p.family in ("yolo", "yolox"):
            na = p.anchors
            v = a.reshape(n, sh[0] * sh[1], na, sh[2] // na).reshape(n, -1, sh[2] // na)
            raw, vs = dq(p, v), dq(p, v, delta)
            obj, cls = _sig(vs[..., 4:5]), _sig(vs[..., 5:])
            score = obj * cls
            if p.family == "yolo":                     # YOLOv5 decode, anchor = one cell (grid offset cancels)
                xy = 2 * _sig(raw[..., 0:2]) - 0.5
                wh = (2 * _sig(raw[..., 2:4])) ** 2
            else:                                      # YOLOX decode, stride 1 (cancels)
                xy, wh = raw[..., 0:2], np.exp(np.clip(raw[..., 2:4], -30, 30))
            return score, np.concatenate([xy, wh], -1)
        v = a.reshape(n, *sh)
        if p.family == "yolo8":
            v = v.transpose(0, 2, 1)
        raw, vs = dq(p, v), dq(p, v, delta)
        score = vs[..., 4:5] * vs[..., 5:] if p.family == "yolo_dec" else vs[..., 4:]
        return score, raw[..., :4]
    b = next(h for h in hs if h.role == "boxes")
    s = next(h for h in hs if h.role == "scores")
    sa = np.asarray(ys[s.name])
    n = len(sa)
    sv = dq(s, sa.reshape(n, _shape(g, s.tensor)[0], -1), delta)
    if s.act is None:
        sv = _sig(sv)
    if b.family == "ssd" and sv.shape[2] > 1:
        sv = sv[..., 1:]                               # class 0 = background (TF Object Detection API SSD)
    bv = dq(b, np.asarray(ys[b.name]).reshape(n, _shape(g, b.tensor)[0], -1)[..., :4])
    if b.family == "ssd":                              # (ty, tx, th, tw) / (10, 10, 5, 5), anchor-relative
        bv = np.stack([bv[..., 1] / 10, bv[..., 0] / 10, np.exp(np.clip(bv[..., 3] / 5, -30, 30)),
                       np.exp(np.clip(bv[..., 2] / 5, -30, 30))], -1)
    return sv, bv


def _iou_xywh(a, b) -> np.ndarray:
    """IoU of matched boxes (cx, cy, w, h), sizes as magnitudes; two equal zero-area boxes have IoU 1."""
    aw, ah, bw, bh = np.abs(a[..., 2]), np.abs(a[..., 3]), np.abs(b[..., 2]), np.abs(b[..., 3])
    ix = np.clip(np.minimum(a[..., 0] + aw / 2, b[..., 0] + bw / 2) - np.maximum(a[..., 0] - aw / 2, b[..., 0] - bw / 2),
                 0, None)
    iy = np.clip(np.minimum(a[..., 1] + ah / 2, b[..., 1] + bh / 2) - np.maximum(a[..., 1] - ah / 2, b[..., 1] - bh / 2),
                 0, None)
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    same = np.all(a == b, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
    return np.where(same, 1.0, iou)


def _detection(g, hs: list[Head], y: dict, r: dict) -> dict:
    p = hs[0].params
    thr, band = p["score"], int(p.get("band", 0))
    sc, bc = _det_arrays(g, hs, r)
    sp, bp = _det_arrays(g, hs, y)
    dc, dp = sc >= thr, sp >= thr
    if band > 0:
        hi, _ = _det_arrays(g, hs, r, band)
        lo, _ = _det_arrays(g, hs, r, -band)
        undecided = (hi >= thr) != (lo >= thr)
    else:
        undecided = np.zeros_like(dc)
    lost, added = dc & ~dp, dp & ~dc
    both = (dc & dp).any(-1)                            # candidates both detect (any class)
    iou = _iou_xywh(bc, bp)[both]
    return {"n_det_cpu": int(dc.sum()), "n_det_plan": int(dp.sum()), "lost": int((lost & ~undecided).sum()),
            "added": int((added & ~undecided).sum()), "flips_in_band": int(((lost | added) & undecided).sum()),
            "n_matched": int(both.sum()), "min_iou": float(iou.min()) if iou.size else None,
            "mean_iou": float(iou.mean()) if iou.size else None, "score_thr": thr}


def _det_sample_stats(g, hs: list[Head], y: dict, r: dict) -> dict:
    """_detection per sample: counts [n] and the matched IoU values of each sample (object array)."""
    p = hs[0].params
    thr, band = p["score"], int(p.get("band", 0))
    sc, bc = _det_arrays(g, hs, r)
    sp, bp = _det_arrays(g, hs, y)
    n = len(sc)
    dc, dp = sc >= thr, sp >= thr
    if band > 0:
        hi, _ = _det_arrays(g, hs, r, band)
        lo, _ = _det_arrays(g, hs, r, -band)
        undecided = (hi >= thr) != (lo >= thr)
    else:
        undecided = np.zeros_like(dc)
    lost, added = dc & ~dp, dp & ~dc
    both = (dc & dp).any(-1)                            # candidates both detect (any class)
    iou = _iou_xywh(bc, bp)
    per = lambda a: a.reshape(n, -1).sum(1).astype(np.int64)      # noqa: E731
    ious = np.empty(n, object)
    for i in range(n):
        ious[i] = iou[i][both[i]]
    return {"n_det_cpu": per(dc), "n_det_plan": per(dp), "lost": per(lost & ~undecided),
            "added": per(added & ~undecided), "flips_in_band": per((lost | added) & undecided),
            "n_matched": per(both), "iou": ious}


def sample_stats(g, heads: list[Head], y, r) -> dict:
    """Per-sample statistics of every head (streaming oracle): {"<head>|<stat>": array [n]} with
    sum_abs / max_abs / size (integer |error| in LSB), sse (dense), n_ok / n_pos (class, seg, heatmap decisions that
    agree / positions), eq (bit-exact, float outputs), and per detection group (keys of its first head) n_det_cpu,
    n_det_plan, lost, added, flips_in_band, n_matched, iou (matched IoU values per sample). evaluate_stats turns the
    stats of any set of samples into evaluate()'s dict, exactly (integer sums; IoU values kept in sample order)."""
    ys = list(y) if isinstance(y, (list, tuple)) else [y]
    rs = list(r) if isinstance(r, (list, tuple)) else [r]
    yd = {h.name: np.asarray(a) for h, a in zip(heads, ys)}
    rd = {h.name: np.asarray(a) for h, a in zip(heads, rs)}
    st, done = {}, set()
    for h in heads:
        if h.name in done:
            continue
        a, b = yd[h.name], rd[h.name]
        n = len(a)
        k = h.name + "|"
        if a.dtype.kind != "f":
            d = np.abs(a.astype(np.int64) - b.astype(np.int64)).reshape(n, -1)
            st[k + "size"] = np.full(n, d.shape[1], np.int64)
            st[k + "sum_abs"] = d.sum(1)
            st[k + "max_abs"] = d.max(1) if d.shape[1] else np.zeros(n, np.int64)
            if h.kind == "dense":
                st[k + "sse"] = np.einsum("ij,ij->i", d, d)
            if h.kind == "regression" and h.mode == "relaxed":   # spread rule: per-component errors and
                st[k + "cerr"] = d                               # CPU values (variance over any set of samples)
                st[k + "cref"] = b.astype(np.int64).reshape(n, -1)
            if h.kind == "gate":                                 # decisions differ for thresholds in (lo, hi]
                a2, b2 = a.astype(np.int64).reshape(n, -1), b.astype(np.int64).reshape(n, -1)
                st[k + "lo"] = np.minimum(a2, b2).min(1)
                st[k + "hi"] = np.maximum(a2, b2).max(1)
        if h.kind in ("class", "seg", "heatmap"):
            ok = _peak_ok(g, h, a, b) if h.kind == "heatmap" else (_decisions(g, h, a) == _decisions(g, h, b))
            ok = np.asarray(ok).reshape(n, -1)
            st[k + "n_ok"] = ok.sum(1).astype(np.int64)
            st[k + "n_pos"] = np.full(n, ok.shape[1], np.int64)
        elif h.kind == "detection":
            hs = [q for q in heads if q.kind == "detection" and q.group == h.group]
            for key, v in _det_sample_stats(g, hs, yd, rd).items():
                st[k + key] = v
            done.update(q.name for q in hs)
            continue
        elif a.dtype.kind == "f" and h.kind not in ("dense", "regression"):
            st[k + "eq"] = (a.view(np.uint8).reshape(n, -1) == b.view(np.uint8).reshape(n, -1)).all(1)
        done.add(h.name)
    return st


def _sum(v) -> int:
    return int(np.asarray(v, np.int64).sum())


def det_cpu_counts(g, heads: list[Head], r) -> dict:
    """CPU detections (score >= the group's threshold) per detection group in reference outputs r (heads order),
    keyed by the group's first head (certain_fail's whole-set count)."""
    rs = list(r) if isinstance(r, (list, tuple)) else [r]
    rd = {h.name: np.asarray(a) for h, a in zip(heads, rs)}
    out = {}
    for h in heads:
        if h.kind == "detection" and not any(q.name in out for q in heads if q.group == h.group and q.kind == "detection"):
            hs = [q for q in heads if q.kind == "detection" and q.group == h.group]
            sc, _ = _det_arrays(g, hs, rd)
            out[hs[0].name] = int((sc >= hs[0].params["score"]).sum())
    return out


def evaluate_stats(g, heads: list[Head], st: dict, agree_min: float) -> dict:
    """evaluate() from sample_stats of any set of samples (rows of st), the same dict exactly."""
    out, done = {}, set()
    for h in heads:
        if h.name in done:
            continue
        k = h.name + "|"
        m = {"kind": h.kind}
        if k + "sum_abs" in st:
            size = _sum(st[k + "size"])
            m["max_abs_lsb"] = int(np.max(st[k + "max_abs"])) if size else 0
            m["mean_abs_lsb"] = float(_sum(st[k + "sum_abs"])) / size if size else 0.0
        if h.kind in ("class", "seg", "heatmap"):
            need = agree_min if h.params.get("agree") is None else float(h.params["agree"])
            nok, npos = _sum(st[k + "n_ok"]), _sum(st[k + "n_pos"])
            m.update(agree_pct=float(nok) / npos * 100 if npos else 100.0, n_decisions=npos,
                     n_disagree=npos - nok, need_pct=need)
            m["pass"] = m["agree_pct"] >= need - 1e-9
        elif h.kind == "detection":
            hs = [q for q in heads if q.kind == "detection" and q.group == h.group]
            ious = [v for v in st[k + "iou"] if len(v)]
            iou = np.concatenate(ious) if ious else np.zeros(0)
            m.update({"n_det_cpu": _sum(st[k + "n_det_cpu"]), "n_det_plan": _sum(st[k + "n_det_plan"]),
                      "lost": _sum(st[k + "lost"]), "added": _sum(st[k + "added"]),
                      "flips_in_band": _sum(st[k + "flips_in_band"]), "n_matched": _sum(st[k + "n_matched"]),
                      "min_iou": float(iou.min()) if iou.size else None,
                      "mean_iou": float(iou.mean()) if iou.size else None, "score_thr": h.params["score"]})
            fp = (100.0 - agree_min) if h.params.get("flips") is None else float(h.params["flips"])
            m["flip_pct"] = 100.0 * (m["lost"] + m["added"]) / m["n_det_cpu"] if m["n_det_cpu"] else (
                0.0 if m["lost"] + m["added"] == 0 else float("inf"))
            m["need_flip_pct"], m["iou_need"] = fp, h.params["iou"]
            m["pass"] = (m["lost"] + m["added"] <= fp / 100.0 * m["n_det_cpu"] + 1e-9
                         and (m["min_iou"] is None or m["min_iou"] >= h.params["iou"] - 1e-12))
            m["group"] = [q.name for q in hs]
            for q in hs:
                out[q.name] = dict(m, role=q.role, family=q.family)
                done.add(q.name)
            continue
        elif h.kind == "dense":
            _, _, lv = _qparams(g, h.tensor)
            size = _sum(st[k + "size"])
            mse = float(_sum(st[k + "sse"])) / size if size else float("nan")
            m["psnr_db"] = float("inf") if mse == 0 else float(10 * np.log10(lv ** 2 / mse))
            m["pass"] = m["psnr_db"] >= h.params["psnr"] - 1e-9
        elif h.kind == "regression":
            _, _, lv = _qparams(g, h.tensor)
            m["frac_of_range"] = m["max_abs_lsb"] / lv
            m["pass"] = m["frac_of_range"] <= h.params["frac"] + 1e-12
            m["passed_by"] = "range" if m["pass"] else None
            if h.mode == "relaxed" and k + "cerr" in st and len(st[k + "cerr"]):
                m.update(_spread(st[k + "cerr"], st[k + "cref"], h.params["frac"] * lv, _var_frac(h, agree_min)))
                if not m["pass"] and m["spread_pass"]:
                    m["pass"], m["passed_by"] = True, "spread"
        elif h.kind == "gate":
            need = agree_min if h.params.get("agree") is None else float(h.params["agree"])
            nflip, t_worst = _gate_flips(st[k + "lo"], st[k + "hi"])
            n_ = len(st[k + "lo"])
            m.update(worst_agree_pct=100.0 * (1 - nflip / n_) if n_ else 100.0, n_flip_max=nflip,
                     worst_threshold_lsb=t_worst, need_pct=need, n_samples=n_)
            m["pass"] = m["worst_agree_pct"] >= need - 1e-9
            m["lsb_tol"] = h.params.get("lsb")
            m["passed_by"] = "decisions" if m["pass"] else None
            if not m["pass"] and h.params.get("lsb") is not None and m.get("max_abs_lsb", 0) <= h.params["lsb"]:
                m["pass"], m["passed_by"] = True, "stated tolerance"
        elif k + "eq" in st:                             # untraced float output: bit-exact only
            m["pass"] = bool(np.all(st[k + "eq"]))
        else:
            m["pass"] = m["max_abs_lsb"] <= h.params["lsb"]
        m["criteria"], m["criterion"] = h.mode, rule_text(h, agree_min)
        out[h.name] = m
        done.add(h.name)
    return {"pass": all(v["pass"] for v in out.values()), "outputs": out}


def _var_frac(h: Head, agree_min: float) -> float:
    """Relaxed regression: the share of the output's calibration variance the plan's squared error may reach (the
    agreement allowance 100 - agree_min, in % / 100, unless --out-tol var= states it)."""
    v = h.params.get("var")
    return float(v) if v is not None else (100.0 - float(agree_min)) / 100.0


def _spread(cerr, cref, range_lsb: float, vfrac: float) -> dict:
    """spread rule over a set of samples: per component j, MSE_j <= vfrac x Var_j (Var of the CPU path's
    component over the samples), components with std <= CONST_SPREAD_LSB need max |error| <= range_lsb instead."""
    e = np.asarray(cerr, np.float64)
    r = np.asarray(cref, np.float64)
    mse = (e ** 2).mean(0)
    var = r.var(0)
    sd = np.sqrt(var)
    spread = sd > CONST_SPREAD_LSB
    ok = np.where(spread, mse <= vfrac * var + 1e-12, e.max(0) <= range_lsb + 1e-12)
    share = np.where(spread, mse / np.where(var > 0, var, 1.0), np.nan)
    return {"spread_pass": bool(ok.all()), "err_var_pct": float(np.nanmax(share) * 100) if spread.any() else None,
            "need_var_pct": vfrac * 100, "min_std_lsb": float(sd.min()), "rmse_lsb": float(np.sqrt(mse.max())),
            "n_components": int(e.shape[1]), "n_const_components": int((~spread).sum())}


def _gate_flips(lo, hi) -> tuple[int, int | None]:
    """Most samples whose decisions (value >= t) differ at one threshold t, and that t: a sample flips for
    t in (lo, hi] (lo = min, hi = max of the plan's and the CPU's value)."""
    lo, hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
    d = hi > lo
    if not d.any():
        return 0, None
    base = int(lo[d].min()) + 1
    cnt = np.zeros(int(hi[d].max()) - base + 2, np.int64)
    np.add.at(cnt, lo[d] + 1 - base, 1)
    np.add.at(cnt, hi[d] + 1 - base, -1)
    c = np.cumsum(cnt)
    i = int(c.argmax())
    return int(c[i]), base + i


def evaluate(g, heads: list[Head], y, r, agree_min: float) -> dict:
    """Per-output metrics and verdicts. y, r: plan / CPU outputs (one array or a list in heads order, integer score
    tensors). agree_min: the data kind's agreement in % for decision kinds without their own `agree`.
    -> {"pass": bool, "outputs": {name: {kind, pass, metrics...}}}. Computed as evaluate_stats(sample_stats(...)), so
    the streaming oracle and this whole-set call give the same dict."""
    return evaluate_stats(g, heads, sample_stats(g, heads, y, r), agree_min)


def certain_fail(ev: dict, n_done: int, n_total: int, det_cpu: dict | None = None) -> bool:
    """Can no outcome of the remaining samples make every head pass? ev = evaluate() on the first n_done samples.
    Max-type rules (regression, lsb, detection IoU) fail for good once broken; agreement rules once the disagreements so
    far exceed what the whole set allows; PSNR (a mean) never decides early. det_cpu: the whole set's CPU
    detection count per detection group (det_cpu_counts, keyed by the group's first head): added + lost only grow, so
    they fail for good once above the share of that count the rule allows."""
    for m in ev["outputs"].values():
        if m["pass"] or m["kind"] == "dense":
            continue
        if m["kind"] == "detection":                  # flips are a share of the whole set's CPU detections:
            if m["min_iou"] is not None and m["min_iou"] < m.get("iou_need", 0.5) - 1e-12:
                return True
            tot = (det_cpu or {}).get(m["group"][0])
            if tot is not None and m["lost"] + m["added"] > m["need_flip_pct"] / 100.0 * tot + 1e-9:
                return True
            continue
        if m["kind"] in ("class", "seg", "heatmap"):
            per = m["n_decisions"] / max(n_done, 1)
            if m["n_disagree"] > (100.0 - m["need_pct"]) / 100.0 * per * n_total + 1e-9:
                return True
            continue
        if m["kind"] == "regression" and m.get("criteria") == "relaxed":
            continue                                  # the spread rule is a mean: never decided early
        if m["kind"] == "gate":                       # flips at one threshold only grow; a stated tolerance is a max
            lsb = m.get("lsb_tol")
            if m["n_flip_max"] > (100.0 - m["need_pct"]) / 100.0 * n_total + 1e-9 and (
                    lsb is None or m.get("max_abs_lsb", 0) > lsb):
                return True
            continue
        return True
    return False


def rule_text(h: Head, agree_min: float) -> str:
    """The rule one output is judged by (agree_min: the data kind's agreement in %)."""
    p = h.params
    ag = p.get("agree") if p.get("agree") is not None else agree_min
    if h.kind == "regression":
        t = f"max |error| <= {p.get('frac', 0) * 100:g} % of the output range"
        if h.mode == "relaxed":
            v = _var_frac(h, agree_min) * 100
            t += (f", or (relaxed) per component mean squared error <= {v:g} % of the CPU path's variance on the "
                  f"calibration set (R^2 vs the CPU path >= {1 - v / 100:g}; components with std <= "
                  f"{CONST_SPREAD_LSB:g} LSB: the range rule)")
        return t
    if h.kind == "gate":
        t = f"decision (value >= t) agreement >= {ag:g} % at every threshold t"
        return t + (f", or max |error| <= {p['lsb']:g} LSB (stated)" if p.get("lsb") is not None else "")
    return _one(h, agree_min)


def _one(h: Head, agree_min: float) -> str:
    p = h.params
    ag = agree_min if p.get("agree") is None else p["agree"]
    return {"class": f"top-1 agreement >= {ag:g} %",
                "seg": f"per-position decision agreement >= {ag:g} %",
                "heatmap": f"peak within {p.get('cells', 1):g} cell of the CPU peak for >= {ag:g} % of keypoints",
                "detection": f"detections (score >= {p.get('score', 0):g}) added + lost <= "
                             f"{(100 - agree_min) if p.get('flips') is None else p['flips']:g} % of the CPU's"
                             f" (CPU scores within {p.get('band', 0):g} LSB of the threshold aside), matched IoU >= "
                             f"{p.get('iou', 0):g}",
            "dense": f"PSNR >= {p.get('psnr', 0):g} dB",
            "lsb": f"max |error| <= {p.get('lsb', 1):g} LSB"}[h.kind]


def text(heads: list[Head], agree_min: float) -> str:
    """Criterion text: one clause per output (the criteria mode first)."""
    one = lambda h: rule_text(h, agree_min)
    seen, parts = set(), []
    for h in heads:
        if h.kind == "detection":
            if h.group in seen:
                continue
            seen.add(h.group)
            names = "+".join(k.name for k in heads if k.kind == "detection" and k.group == h.group)
            parts.append(f"{names} [detection/{h.family}]: {one(h)}")
        else:
            parts.append(f"{h.name} [{h.kind}]: {one(h)}")
    mode = heads[0].mode if heads else "strict"
    return f"per output vs the CPU path ({mode} output criteria), every output must pass: " + "; ".join(parts)


def metric_text(m: dict) -> str:
    """One output's metric for the CLI / warnings, e.g. 'class: agreement 98.5 % (< 99 %)'."""
    k, ok = m["kind"], m["pass"]
    if k in ("class", "seg", "heatmap"):
        t = f"agreement {m['agree_pct']:.2f} %" + ("" if ok else f" (< {m['need_pct']:g} %)")
    elif k == "detection":
        iou = "-" if m["min_iou"] is None else f"{m['min_iou']:.3f}"
        t = (f"{m['n_det_cpu']} detections, lost {m['lost']}, added {m['added']} (+{m['flips_in_band']} at the "
             f"threshold), min IoU {iou}")
    elif k == "dense":
        t = f"PSNR {m['psnr_db']:.1f} dB"
    elif k == "regression":
        t = f"max {m['max_abs_lsb']} LSB = {m['frac_of_range'] * 100:.2f} % of range"
        if m.get("err_var_pct") is not None:
            t += f", squared error {m['err_var_pct']:.2f} % of the variance (<= {m['need_var_pct']:g} %)"
        if m.get("passed_by"):
            t += f" [passed by the {m['passed_by']} rule]"
    elif k == "gate":
        t = (f"worst-threshold agreement {m['worst_agree_pct']:.2f} % (need {m['need_pct']:g} %), max "
             f"{m.get('max_abs_lsb', 0)} LSB" + (f" [passed by the {m['passed_by']}]" if m.get("passed_by") else ""))
    else:
        t = f"max {m.get('max_abs_lsb', '?')} LSB"
    return f"{k}: {t}{'' if ok else ' FAIL'}"


def vacuous_warnings(ev: dict | None) -> list[str]:
    """Heads whose check cannot see a change on these inputs (random inputs often give no detection and flat
    heatmaps): a detection head without any CPU detection only bars added detections."""
    out, seen = [], set()
    for n, m in ((ev or {}).get("outputs") or {}).items():
        if m["kind"] == "detection" and m["n_det_cpu"] == 0 and tuple(m["group"]) not in seen:
            seen.add(tuple(m["group"]))
            out.append(f"detection output {'+'.join(m['group'])}: no candidate scores >= {m['score_thr']:g} on the "
                       f"calibration inputs, so its check only bars added detections (boxes are not compared); give "
                       f"real inputs with --calib, or lower --out-tol score")
    return out
