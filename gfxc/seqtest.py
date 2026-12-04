"""Sequential best-effort acceptance test (behind --accept / GFXC_ACCEPT, default off = v1.4).

v1.4 judges a candidate plan by one comparison of its calibration-split metric with the budget (pipeline.accept), on
the whole split, with a deterministic early rejection (Oracle._certain_reject). Here a candidate is simulated on the
calibration samples in a fixed, stratified order, in looks of growing size (first, 2 first, 4 first, ..., the whole
split), and after each look:

  * interim reject: "lcb" (default) when a lower confidence bound of a criterion statistic exceeds its limit (the
    plan's population loss is above the budget with error <= alpha_reject, spent over the interim looks with the
    power spending function alpha_r * t^rho, Kim & DeMets 1987); "point" when the point estimate on the samples seen so
    far (at least `subset` of them) exceeds it (the 'search on a subset' variant); a max-type rule (regression, LSB,
    IoU, bit-exact) that is already broken rejects at once (as v1.4).
  * acceptance only on the whole split (the confirmation): "point" = the v1.4 rule (pipeline.accept on the whole
    split, identical verdict); "bound" = the v1.4 rule AND every criterion statistic's upper confidence bound at
    level 1 - alpha is within its limit (the plan's population loss is within the budget with error <= alpha).

Criterion statistics (the sample is the unit; exact for counts, asymptotic for means):
  labelled top-1    paired loss d_i = [CPU right, plan wrong] - [CPU wrong, plan right], limit budget / 100.
                    Upper bound: Clopper-Pearson upper bound of the loss rate [CPU right, plan wrong] alone, so
                    calibration wins are not credited (v1.4 plans whose calibration wins offset their losses lost on
                    the held-out split, e.g. person_detect -2.0 pt calibration, +1.5 pt held-out); lower bound:
                    Clopper-Pearson bounds of the two discordant rates at alpha / 2 each (Bonferroni difference).
                    Agreement floor: Clopper-Pearson on the disagreement rate, limit 1 - floor.
  agreement / class head (one decision per sample)   Clopper-Pearson on the disagreement rate.
  seg / heatmap     per-sample disagreeing share of decisions / keypoints in [0, 1]: empirical Bernstein bounds.
  detection         per-sample z_i = (added + lost)_i - flips * (CPU detections)_i, limit 0 (Student-t: asymptotic
                    only, and zero sample variance gives a zero-width bound); min IoU is max-type.
  dense             per-sample MSE in LSB^2, limit peak^2 / 10^(PSNR/10) (Student-t, asymptotic as for detection).
  regression, lsb, untraced float outputs, fidelity: max-type (no statistic); relaxed regression spread
  rule and gates are judged as max-type rules too (verdict on the samples seen, no confidence bound).
  AUC (clip groups): no sequential test (whole split, as v1.4).
Random-input checks (no real data) never use the final bound (a 1 % disagreement bound needs >= 300 agreeing samples;
the random check is a weak check by construction): their final verdict is the point rule.

Deterministic: the order is a fixed function of the labels and `seed`; bounds are closed-form (scipy.stats)."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace

import numpy as np

RULES = ("point", "bound")
INTERIM = ("lcb", "point", "none")


@dataclass(frozen=True)
class SeqConfig:
    rule: str = "point"          # final verdict on the whole split: point (v1.4) | bound (+ UCB <= limit)
    alpha: float = 0.05          # one-sided error of the final upper bound (rule bound)
    interim: str = "lcb"         # interim rejection: lcb | point (subset point estimate) | none
    alpha_reject: float = 0.05   # one-sided error spent on interim lcb rejections over all interim looks
    first: int = 64              # samples of the first look; later looks double; the last is the whole split
    subset: int = 256            # interim point: reject on the point estimate once this many samples are seen
    rho: float = 2.0             # spending function exponent (alpha_r * t^rho)
    screen: int = 0              # > 0: screen variants inexact by class on this many samples of the order (search)
    search: int = 0              # > 0: judge candidates on this many samples of the order; confirm emitted plans on
                                 # the whole split (a failure is a cut and the compile plans again)
    loss: str = "gross"          # labelled top-1 upper bound: gross (losses only) | net (losses - wins, Bonferroni)
    check: str = "seq"           # seq: candidates judged by this test | v14: the v1.4 check (screen / certificates only)
    seed: int = 0

    def text(self) -> str:
        s = f"sequential acceptance: final {self.rule}"
        if self.rule == "bound":
            s += f" (upper {100 * (1 - self.alpha):g} % bound within the budget)"
        if self.interim == "lcb":
            s += f", interim rejection when a lower bound exceeds the budget (alpha {self.alpha_reject:g} spent " \
                 f"t^{self.rho:g})"
        elif self.interim == "point":
            s += f", interim rejection on the point estimate after {self.subset} samples"
        if self.screen:
            s += f", inexact variants screened on {self.screen} samples"
        if self.search:
            s += f", candidates judged on {self.search} samples and emitted plans confirmed on the whole split"
        return s + f", looks from {self.first} samples doubling"


# Named acceptance modes (v1.4.1): `--accept MODE` / GFXC_ACCEPT=MODE. v14 = the v1.4 point check (default);
# fast = reject a candidate once its point estimate on the first 256 samples of the stratified order breaks the budget,
# accept only on the whole split with the v1.4 rule, screen inexact variants on 256 samples (arm SP: 0.70x
# compile time on the evaluation zoo, gains -0.16 pt mean / -4.1 pt worst, held-out gap unchanged); safe = also require
# the upper 95 % confidence bound of every criterion statistic within the budget (arm B05: held-out > 1 pt plans
# 40 -> 3, gains -3.4 pt mean / -46 pt worst). A mode may take extra items: 'fast:subset=128'.
MODES = {"v14": None, "fast": "seq:interim=point,subset=256,screen=256", "safe": "seq:rule=bound"}


def parse(spec: str | None) -> SeqConfig | None:
    """'v14' / 'off' / None / '' -> None (v1.4); 'fast' / 'safe' (MODES, optionally ':key=value,...' more);
    'seq[:key=value,...]' -> SeqConfig. Keys: rule, alpha, interim, alpha_reject, first, subset, rho, screen, search,
    loss, check, seed."""
    spec = (spec if spec is not None else os.environ.get("GFXC_ACCEPT", "")).strip()
    if spec in ("", "off", "v14", "point-v14"):
        return None
    head, _, rest = spec.partition(":")
    if head in MODES and MODES[head] is not None:
        spec = MODES[head] + ("," + rest if rest else "")
        head, _, rest = spec.partition(":")
    if head != "seq":
        raise ValueError(f"accept spec {spec!r}: expected v14, fast, safe or 'seq[:key=value,...]'")
    kw = {}
    types = {f: type(getattr(SeqConfig(), f)) for f in SeqConfig.__dataclass_fields__}
    for part in filter(None, (p.strip() for p in rest.split(","))):
        k, eq, v = part.partition("=")
        if not eq or k not in types:
            raise ValueError(f"accept spec {spec!r}: unknown or malformed item {part!r} (keys {', '.join(types)})")
        kw[k] = types[k](v)
    c = replace(SeqConfig(), **kw)
    if c.rule not in RULES or c.interim not in INTERIM or c.loss not in ("gross", "net") \
            or c.check not in ("seq", "v14"):
        raise ValueError(f"accept spec {spec!r}: rule in {RULES}, interim in {INTERIM}")
    if not (0 < c.alpha < 1 and 0 < c.alpha_reject < 1 and c.first >= 1 and c.subset >= 1 and c.rho > 0
            and c.screen >= 0 and c.search >= 0):
        raise ValueError(f"accept spec {spec!r}: alpha, alpha_reject in (0, 1); first, subset >= 1; rho > 0; "
                         f"screen >= 0")
    return c


# ------------------------------------------------------------------ order and looks
def order(n: int, labels=None, seed: int = 0) -> np.ndarray:
    """Fixed evaluation order of the n calibration samples: a seeded permutation; with labels, stratified (every
    prefix holds each class in proportion: the j-th of class c's n_c permuted members gets key (j + 0.5) / n_c)."""
    rng = np.random.default_rng(seed)
    if labels is None:
        return rng.permutation(n)
    lab = np.asarray(labels).reshape(-1)
    key = np.empty(n)
    for c in np.unique(lab):
        idx = np.flatnonzero(lab == c)
        idx = idx[rng.permutation(len(idx))]
        key[idx] = (np.arange(len(idx)) + 0.5) / len(idx)
    return np.lexsort((lab, key))


def looks(n: int, first: int, subset: int | None = None) -> list[int]:
    """Sample counts after each look: first, 2 first, 4 first, ... (plus `subset` when given), ending at n."""
    out, k = set(), max(1, first)
    while k < n:
        out.add(k)
        k *= 2
    if subset and subset < n:
        out.add(subset)
    out.add(n)
    return sorted(out)


def spend(alpha: float, ts: list[float], rho: float) -> list[float]:
    """Per-look error of the power spending function alpha * t^rho over looks at information fractions ts, rescaled
    so that the last of these looks has t = 1 (the whole alpha is spent over the given looks)."""
    out, prev = [], 0.0
    top = ts[-1] if ts else 1.0
    for t in (x / top for x in ts):
        out.append(alpha * (t ** rho - prev ** rho))
        prev = t
    return out


# ------------------------------------------------------------------ bounds
def cp_upper(k: int, n: int, a: float) -> float:
    from scipy.stats import beta
    if n <= 0:
        return 1.0
    return 1.0 if k >= n else float(beta.ppf(1 - a, k + 1, n - k))


def cp_lower(k: int, n: int, a: float) -> float:
    from scipy.stats import beta
    if n <= 0 or k <= 0:
        return 0.0
    return float(beta.ppf(a, k, n - k + 1))


def t_bounds(v: np.ndarray, a: float) -> tuple[float, float]:
    from scipy.stats import t as T
    n = len(v)
    if n < 2:
        return -math.inf, math.inf
    m, s = float(v.mean()), float(v.std(ddof=1))
    w = float(T.ppf(1 - a, n - 1)) * s / math.sqrt(n)
    return m - w, m + w


def eb_bounds(v: np.ndarray, a: float, rng: float) -> tuple[float, float]:
    """Empirical Bernstein bounds (Maurer & Pontil 2009, Thm 4) on the mean of i.i.d. terms in [0, rng]: finite-sample
    valid, and wider than rng * 7 ln(2/a) / (3 (n - 1)), so zero sample variance certifies nothing at small n."""
    n = len(v)
    if n < 2:
        return -math.inf, math.inf
    m, var = float(v.mean()), float(v.var(ddof=1))
    w = math.sqrt(2 * var * math.log(2 / a) / n) + 7 * rng * math.log(2 / a) / (3 * (n - 1))
    return m - w, m + w


@dataclass
class Comp:
    """One criterion statistic. kind: paired (b, c counts), binom (k of n), mean (per-sample values), max (rule kept
    so far). limit: the criterion holds when the statistic <= limit."""
    name: str
    kind: str
    limit: float
    n: int = 0
    b: int = 0
    c: int = 0
    vals: list = field(default_factory=list)
    ok: bool = True
    net: bool = False               # paired: net upper bound (wins credited) instead of losses only
    rng: float | None = None        # mean: known range [0, rng] of the per-sample terms (empirical Bernstein bound)

    def add(self, m: int, b: int = 0, c: int = 0, vals=None, ok: bool = True):
        self.n += m
        self.b += int(b)
        self.c += int(c)
        if vals is not None:
            self.vals.append(np.asarray(vals, np.float64).reshape(-1))
        self.ok = self.ok and bool(ok)

    def point(self) -> float:
        if self.kind == "paired":
            return (self.b - self.c) / max(self.n, 1)
        if self.kind == "binom":
            return self.b / max(self.n, 1)
        if self.kind == "mean":
            v = np.concatenate(self.vals) if self.vals else np.zeros(0)
            return float(v.mean()) if v.size else 0.0
        return 0.0 if self.ok else math.inf

    def bounds(self, a: float) -> tuple[float, float]:
        """(lower, upper) one-sided bounds, each with error <= a."""
        if self.kind == "paired":       # upper: losses only (wins are not credited) or the Bonferroni difference;
            lo = cp_lower(self.b, self.n, a / 2) - cp_upper(self.c, self.n, a / 2)          # lower: the difference
            if self.net:
                return lo, cp_upper(self.b, self.n, a / 2) - cp_lower(self.c, self.n, a / 2)
            return lo, cp_upper(self.b, self.n, a)
        if self.kind == "binom":
            return cp_lower(self.b, self.n, a), cp_upper(self.b, self.n, a)
        if self.kind == "mean":
            v = np.concatenate(self.vals) if self.vals else np.zeros(0)
            if self.rng is not None:           # terms in [0, rng]: empirical Bernstein (Maurer & Pontil 2009)
                return eb_bounds(v, a, self.rng)
            return t_bounds(v, a)
        p = self.point()
        return p, p

    def statistical(self) -> bool:
        return self.kind != "max"

    def public(self, a: float | None = None) -> dict:
        d = {"name": self.name, "kind": self.kind, "limit": self.limit, "n": self.n, "point": self.point()}
        if a is not None and self.statistical():
            lo, hi = self.bounds(a)
            d.update(lower=lo, upper=hi, alpha=a)
        return d


class SeqState:
    """Running statistics of one candidate check: components are created on the first batch (comps_of)."""

    def __init__(self, net: bool = False):
        self.comps: dict[str, Comp] = {}
        self.net = net

    def update(self, terms: list[tuple]):
        """terms: [(name, kind, limit, m, dict(b=, c=, vals=, ok=))] for one batch of m samples."""
        for name, kind, limit, m, kw in terms:
            c = self.comps.get(name)
            if c is None:
                c = self.comps[name] = Comp(name, kind, limit, net=self.net, rng=kw.pop("rng", None))
            else:
                kw.pop("rng", None)
            c.add(m, **kw)

    def interim_reject(self, cfg: SeqConfig, a_k: float, n_seen: int) -> str | None:
        """Reason to reject at an interim look, or None."""
        for c in self.comps.values():
            if not c.statistical():
                if not c.ok:
                    return f"{c.name}: max-type rule broken"
                continue
            if cfg.interim == "lcb" and a_k > 0:
                lo, _ = c.bounds(a_k)
                if lo > c.limit + 1e-12:
                    return f"{c.name}: lower bound {lo:.4g} > {c.limit:.4g}"
            elif cfg.interim == "point" and n_seen >= cfg.subset and c.point() > c.limit + 1e-12:
                return f"{c.name}: point {c.point():.4g} > {c.limit:.4g} on {n_seen} samples"
        return None

    def final_bound_ok(self, a: float) -> tuple[bool, str]:
        for c in self.comps.values():
            if c.statistical():
                _, hi = c.bounds(a)
                if hi > c.limit + 1e-12:
                    return False, f"{c.name}: upper bound {hi:.4g} > {c.limit:.4g}"
        return True, ""


# ------------------------------------------------------------------ per-sample criterion terms
def terms(oracle, st: dict) -> list[tuple]:
    """Criterion terms of one batch from its per-sample statistics (pipeline.sample_stats, as Oracle.stream
    yields them). Mirrors pipeline.accept / heads.evaluate_stats per sample. [] for AUC (no statistic)."""
    from . import heads as H
    from .pipeline import FIDELITY_MAX_LSB, agree_budget, agree_floor
    info, g = oracle.info, oracle.g
    kind = info.get("kind")
    m = len(st["size"])
    out = []
    if kind == "auc":
        return out
    if oracle.untraced:
        ok = bool(np.all(st["eq"])) if "eq" in st else bool(np.all(np.asarray(st["max_abs"]) == 0))
        return [("bit_exact", "max", 0.0, m, dict(ok=ok))]
    if oracle.heads:
        agree_min, seen = info["_agree_min"], set()
        for h in oracle.heads:
            if h.name in seen:
                continue
            k = "h:" + h.name + "|"
            if h.kind in ("class", "seg", "heatmap"):
                need = agree_min if h.params.get("agree") is None else float(h.params["agree"])
                bad = np.asarray(st[k + "n_pos"], np.int64) - np.asarray(st[k + "n_ok"], np.int64)
                pos = np.asarray(st[k + "n_pos"], np.int64)
                lim = (100.0 - need) / 100.0
                if np.all(pos == 1):
                    out.append((h.name, "binom", lim, m, dict(b=int(bad.sum()))))
                else:
                    out.append((h.name, "mean", lim, m, dict(vals=bad / np.maximum(pos, 1), rng=1.0)))
            elif h.kind == "detection":
                grp = [q for q in oracle.heads if q.kind == "detection" and q.group == h.group]
                fp = (100.0 - agree_min) if h.params.get("flips") is None else float(h.params["flips"])
                z = (np.asarray(st[k + "lost"], np.float64) + np.asarray(st[k + "added"], np.float64)
                     - fp / 100.0 * np.asarray(st[k + "n_det_cpu"], np.float64))
                ious = [v for v in st[k + "iou"] if len(v)]
                ok = not ious or float(np.concatenate(ious).min()) >= h.params["iou"] - 1e-12
                nm = "+".join(q.name for q in grp)
                out.append((nm + ":flips", "mean", 0.0, m, dict(vals=z)))
                out.append((nm + ":iou", "max", 0.0, m, dict(ok=ok)))
                seen.update(q.name for q in grp)
                continue
            elif h.kind == "dense":
                _, _, lv = H._qparams(g, h.tensor)
                mse = np.asarray(st[k + "sse"], np.float64) / np.maximum(np.asarray(st[k + "size"], np.float64), 1)
                out.append((h.name, "mean", lv ** 2 / 10 ** (h.params["psnr"] / 10), m, dict(vals=mse)))
            elif h.kind == "regression":
                _, _, lv = H._qparams(g, h.tensor)
                mx = int(np.max(st[k + "max_abs"])) if k + "max_abs" in st and m else 0
                ok = mx / lv <= h.params["frac"] + 1e-12
                if not ok and h.mode == "relaxed" and k + "cerr" in st and m:   # spread rule (no bound:
                    ok = H._spread(st[k + "cerr"], st[k + "cref"], h.params["frac"] * lv,   # judged as a max rule)
                                   H._var_frac(h, agree_min))["spread_pass"]
                out.append((h.name, "max", 0.0, m, dict(ok=ok)))
            elif h.kind == "gate":                        # worst-threshold decisions (judged as a max rule)
                need = agree_min if h.params.get("agree") is None else float(h.params["agree"])
                nf, _ = H._gate_flips(st[k + "lo"], st[k + "hi"]) if m else (0, None)
                ok = nf <= (100.0 - need) / 100.0 * m + 1e-9
                if not ok and h.params.get("lsb") is not None:
                    ok = (int(np.max(st[k + "max_abs"])) if m else 0) <= h.params["lsb"]
                out.append((h.name, "max", 0.0, m, dict(ok=ok)))
            elif k + "eq" in st:
                out.append((h.name, "max", 0.0, m, dict(ok=bool(np.all(st[k + "eq"])))))
            else:
                mx = int(np.max(st[k + "max_abs"])) if m else 0
                out.append((h.name, "max", 0.0, m, dict(ok=mx <= h.params["lsb"])))
            seen.add(h.name)
        return out
    if "pred_y" in st and oracle.simple:
        py, pr = np.asarray(st["pred_y"]), np.asarray(st["pred_r"])
        if kind in ("top1", "labelled") and "label" in st:
            lb = np.asarray(st["label"])
            b = int(((pr == lb) & (py != lb)).sum())
            c = int(((pr != lb) & (py == lb)).sum())
            out.append(("loss", "paired", oracle.budget / 100.0, m, dict(b=b, c=c)))
            f = agree_floor(info)
            if f > 0:
                out.append(("agree_floor", "binom", (100.0 - f) / 100.0, m, dict(b=int((py != pr).sum()))))
            return out
        out.append(("agree", "binom", agree_budget(info, oracle.budget) / 100.0, m, dict(b=int((py != pr).sum()))))
        return out
    if not oracle.simple:
        return out                                        # several outputs without heads: max rules (accept) only
    lim = FIDELITY_MAX_LSB if kind == "fidelity" else 1
    mx = int(np.max(st["max_abs"])) if m else 0
    out.append(("max_abs_lsb", "max", 0.0, m, dict(ok=mx <= lim)))
    return out
