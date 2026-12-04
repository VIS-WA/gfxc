"""Seeded test data: random tensors, random single-op TFLite models and random op chains.

Everything is a pure function of a numpy Generator, so a sweep case is reproducible from (kind, seed).
Models are built with gfxc.frontend.tflite_write so the same bytes go to the gfxc importer and to the LiteRT oracle.
"""
from __future__ import annotations

import numpy as np

from .frontend.tflite_write import Graph as TG

OP_KINDS = ("CONV_2D", "CONV_2D_PT", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "FULLY_CONNECTED_PT", "ADD", "MUL",
            "AVERAGE_POOL_2D", "MAX_POOL_2D", "LOGISTIC", "RELU", "RELU6", "RESIZE_BILINEAR",
            "RESIZE_NEAREST_NEIGHBOR", "RESHAPE", "SUB", "ABS", "PAD", "QUANTIZE", "DEQUANTIZE", "LEAKY_RELU", "HARD_SWISH",
            "CONCATENATION", "TANH")


def rand_int8(rng, shape):
    return rng.integers(-128, 128, size=shape).astype(np.int8)


def rand_uint8(rng, shape):
    return rng.integers(0, 256, size=shape).astype(np.uint8)


def rand_scale(rng, lo=1e-3, hi=0.2):
    return float(np.float32(np.exp(rng.uniform(np.log(lo), np.log(hi)))))


def rand_zp(rng):
    return int(rng.integers(-128, 128))


def _act(rng):
    return str(rng.choice(["NONE", "NONE", "RELU", "RELU6"]))


def single_op_case(kind: str, rng: np.random.Generator, batch: int = 4):
    """-> (tflite bytes, [input arrays [batch, ...]], description dict)."""
    g = TG()
    h = int(rng.integers(3, 17))
    w = int(rng.integers(3, 17))
    c = int(rng.integers(1, 9))
    s_in, z_in = rand_scale(rng, 0.005, 0.1), rand_zp(rng)
    x = g.tensor("x", [1, h, w, c], "int8", s_in, z_in)
    desc = dict(kind=kind, h=h, w=w, c=c)
    feeds = [rand_int8(rng, (batch, h, w, c))]
    if kind in ("CONV_2D", "CONV_2D_PT", "DEPTHWISE_CONV_2D"):
        k = int(rng.choice([1, 3, 5])) if kind != "DEPTHWISE_CONV_2D" else int(rng.choice([3, 5]))
        st = int(rng.choice([1, 2]))
        dil = int(rng.choice([1, 1, 2])) if st == 1 and kind == "CONV_2D" else 1
        pad = str(rng.choice(["SAME", "VALID"]))
        if pad == "VALID" and (h < (k - 1) * dil + 1 or w < (k - 1) * dil + 1):
            pad = "SAME"
        if kind == "DEPTHWISE_CONV_2D":
            mult = int(rng.choice([1, 2]))
            co = c * mult
            wq = rng.integers(-127, 128, size=(1, k, k, co))
            qdim = 3
        else:
            co = int(rng.integers(1, 9))
            wq = rng.integers(-127, 128, size=(co, k, k, c))
            qdim = 0
        ws = np.array([rand_scale(rng, 1e-3, 2e-2) for _ in range(co)], np.float32)
        if kind == "CONV_2D_PT":
            ws = ws[:1]
        wt = g.const("w", wq, "int8", ws, 0, qdim)
        bs = (np.float64(np.float32(s_in)) * ws.astype(np.float64)).astype(np.float32)
        bt = g.const("b", rng.integers(-2000, 2000, size=co), "int32", np.broadcast_to(bs, (co,)) if bs.size > 1 else bs, 0, 0)
        eff = (k - 1) * dil + 1
        ho = (h + st - 1) // st if pad == "SAME" else (h - eff + st) // st
        wo = (w + st - 1) // st if pad == "SAME" else (w - eff + st) // st
        y = g.tensor("y", [1, ho, wo, co], "int8", rand_scale(rng, 0.01, 0.3), rand_zp(rng))
        act = _act(rng)
        opts = dict(padding=pad, stride=st, act=act)
        if kind == "DEPTHWISE_CONV_2D":
            g.op("DEPTHWISE_CONV_2D", [x, wt, bt], [y], depth_multiplier=mult, **opts)
        else:
            g.op("CONV_2D", [x, wt, bt], [y], dilation=dil, **opts)
        desc.update(k=k, stride=st, dilation=dil, padding=pad, co=co, act=act)
    elif kind in ("FULLY_CONNECTED", "FULLY_CONNECTED_PT"):
        d = h * w * c
        co = int(rng.integers(1, 17))
        ws = np.array([rand_scale(rng, 1e-3, 2e-2) for _ in range(co)], np.float32)
        if kind == "FULLY_CONNECTED_PT":
            ws = ws[:1]
        wt = g.const("w", rng.integers(-127, 128, size=(co, d)), "int8", ws, 0, 0)
        bs = (np.float64(np.float32(s_in)) * ws.astype(np.float64)).astype(np.float32)
        bt = g.const("b", rng.integers(-5000, 5000, size=co), "int32", np.broadcast_to(bs, (co,)) if bs.size > 1 else bs, 0, 0)
        y = g.tensor("y", [1, co], "int8", rand_scale(rng, 0.05, 1.0), rand_zp(rng))
        act = _act(rng)
        g.op("FULLY_CONNECTED", [x, wt, bt], [y], act=act)
        desc.update(co=co, act=act)
    elif kind in ("ADD", "MUL", "SUB"):
        bcast = bool(rng.random() < 0.3)
        shp2 = [1, 1, 1, c] if bcast else [1, h, w, c]
        x2 = g.tensor("x2", shp2, "int8", rand_scale(rng, 0.005, 0.1), rand_zp(rng))
        feeds.append(rand_int8(rng, (batch,) + tuple(shp2[1:])))
        so = rand_scale(rng, 0.005, 0.2) if kind in ("ADD", "SUB") else rand_scale(rng, 1e-4, 1e-2)
        y = g.tensor("y", [1, h, w, c], "int8", so, rand_zp(rng))
        act = _act(rng)
        g.op(kind, [x, x2], [y], act=act)
        desc.update(broadcast=bcast, act=act)
    elif kind in ("AVERAGE_POOL_2D", "MAX_POOL_2D"):
        f = int(rng.choice([2, 3]))
        st = int(rng.choice([1, 2]))
        pad = str(rng.choice(["SAME", "VALID"]))
        if pad == "VALID" and (h < f or w < f):
            pad = "SAME"
        ho = (h + st - 1) // st if pad == "SAME" else (h - f + st) // st
        wo = (w + st - 1) // st if pad == "SAME" else (w - f + st) // st
        y = g.tensor("y", [1, ho, wo, c], "int8", s_in, z_in)
        g.op(kind, [x], [y], filter=f, stride=st, padding=pad)
        desc.update(filter=f, stride=st, padding=pad)
    elif kind == "LOGISTIC":
        y = g.tensor("y", [1, h, w, c], "int8", 1.0 / 256, -128)
        g.op("LOGISTIC", [x], [y])
    elif kind == "TANH":
        y = g.tensor("y", [1, h, w, c], "int8", 1.0 / 128, 0)
        g.op("TANH", [x], [y])
    elif kind in ("RELU", "RELU6"):
        y = g.tensor("y", [1, h, w, c], "int8", rand_scale(rng, 0.005, 0.1), rand_zp(rng))
        g.op(kind, [x], [y])
    elif kind in ("RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR"):
        ho, wo = int(rng.integers(2, 33)), int(rng.integers(2, 33))
        mode = int(rng.integers(0, 3))                                   # 0 plain, 1 align_corners, 2 half_pixel
        sz = g.const("size", np.array([ho, wo]), "int32")
        y = g.tensor("y", [1, ho, wo, c], "int8", s_in, z_in)
        g.op(kind, [x, sz], [y], align_corners=mode == 1, half_pixel_centers=mode == 2)
        desc.update(ho=ho, wo=wo, mode=mode)
    elif kind == "LEAKY_RELU":
        alpha = float(np.float32(rng.choice([0.1, 0.2, 0.3, rng.uniform(0.0, 1.0)])))
        y = g.tensor("y", [1, h, w, c], "int8", rand_scale(rng, 0.005, 0.1), rand_zp(rng))
        g.op("LEAKY_RELU", [x], [y], alpha=alpha)
        desc.update(alpha=alpha)
    elif kind == "CONCATENATION":                 # 2-3 inputs along a random non-batch axis, equal quantisation
        n_in = int(rng.integers(2, 4))
        ax = int(rng.integers(1, 4))
        shapes = [[1, h, w, c]]
        for k in range(1, n_in):
            sh = [1, h, w, c]
            sh[ax] = int(rng.integers(1, 6))
            shapes.append(sh)
        for k in range(1, n_in):
            g.tensor(f"x{k + 1}", shapes[k], "int8", s_in, z_in)
            feeds.append(rand_int8(rng, (batch,) + tuple(shapes[k][1:])))
        yshape = [1, h, w, c]
        yshape[ax] = sum(sh[ax] for sh in shapes)
        y = g.tensor("y", yshape, "int8", s_in, z_in)
        xs = [x] + [i for i, t in enumerate(g.tensors) if t["name"] in ("x2", "x3")]
        g.op("CONCATENATION", xs, [y], axis=ax - 4 if rng.random() < 0.3 else ax)      # negative axis too
        desc.update(n_in=n_in, axis=ax, shapes=shapes)
    elif kind == "HARD_SWISH":                    # output scale >= s_in / 128 (TFLite Prepare: exponent <= 0)
        y = g.tensor("y", [1, h, w, c], "int8", rand_scale(rng, 0.005, 0.1), rand_zp(rng))
        g.op("HARD_SWISH", [x], [y])
    elif kind == "ABS":
        y = g.tensor("y", [1, h, w, c], "int8", rand_scale(rng, 0.005, 0.1), rand_zp(rng))
        g.op("ABS", [x], [y])
    elif kind == "PAD":
        pads = rng.integers(0, 3, size=(3, 2))
        pp = g.const("pads", np.vstack([[0, 0], pads]), "int32")
        y = g.tensor("y", [1, h + int(pads[0].sum()), w + int(pads[1].sum()), c + int(pads[2].sum())], "int8", s_in, z_in)
        g.op("PAD", [x, pp], [y])
    elif kind == "QUANTIZE":
        g = TG()
        x = g.tensor("x", [1, h, w, c], "float32")
        feeds = [rng.normal(0, 2.0, size=(batch, h, w, c)).astype(np.float32)]
        y = g.tensor("y", [1, h, w, c], "int8", rand_scale(rng, 0.005, 0.1), rand_zp(rng))
        g.op("QUANTIZE", [x], [y])
    elif kind == "DEQUANTIZE":
        y = g.tensor("y", [1, h, w, c], "float32")
        g.op("DEQUANTIZE", [x], [y])
    elif kind == "RESHAPE":
        shp = g.const("shape", np.array([1, h * w, c]), "int32")
        y = g.tensor("y", [1, h * w, c], "int8", s_in, z_in)
        g.op("RESHAPE", [x, shp], [y])
    else:
        raise ValueError(kind)
    ins = [i for i, t in enumerate(g.tensors) if t["name"] in ("x", "x2", "x3")]
    out = [i for i, t in enumerate(g.tensors) if t["name"] == "y"]
    return g.finish(ins, out), feeds, desc


def random_chain_case(rng: np.random.Generator, n_ops: int = 4, batch: int = 2):
    """A random chain of shape-preserving or downsampling 8-bit ops as one TFLite model -> (bytes, feeds, desc)."""
    g = TG()
    h = w = int(rng.integers(8, 25))
    c = int(rng.integers(1, 5))
    s, z = rand_scale(rng, 0.01, 0.1), rand_zp(rng)
    x = g.tensor("x", [1, h, w, c], "int8", s, z)
    cur, kinds = x, []
    for i in range(n_ops):
        k = str(rng.choice(["CONV_2D", "DEPTHWISE_CONV_2D", "LOGISTIC", "RELU", "AVERAGE_POOL_2D", "MAX_POOL_2D"]))
        if k in ("AVERAGE_POOL_2D", "MAX_POOL_2D") and h < 4:
            k = "RELU"
        if k == "CONV_2D":
            co = int(rng.integers(1, 9))
            ws = np.array([rand_scale(rng, 2e-3, 2e-2) for _ in range(co)], np.float32)
            wt = g.const(f"w{i}", rng.integers(-127, 128, size=(co, 3, 3, c)), "int8", ws, 0, 0)
            bt = g.const(f"b{i}", rng.integers(-500, 500, size=co), "int32",
                         (np.float64(np.float32(s)) * ws.astype(np.float64)).astype(np.float32), 0, 0)
            s, z = rand_scale(rng, 0.02, 0.2), rand_zp(rng)
            y = g.tensor(f"t{i}", [1, h, w, co], "int8", s, z)
            g.op("CONV_2D", [cur, wt, bt], [y], padding="SAME", stride=1)
            c = co
        elif k == "DEPTHWISE_CONV_2D":
            ws = np.array([rand_scale(rng, 2e-3, 2e-2) for _ in range(c)], np.float32)
            wt = g.const(f"w{i}", rng.integers(-127, 128, size=(1, 3, 3, c)), "int8", ws, 0, 3)
            bt = g.const(f"b{i}", rng.integers(-500, 500, size=c), "int32",
                         (np.float64(np.float32(s)) * ws.astype(np.float64)).astype(np.float32), 0, 0)
            s, z = rand_scale(rng, 0.02, 0.2), rand_zp(rng)
            y = g.tensor(f"t{i}", [1, h, w, c], "int8", s, z)
            g.op("DEPTHWISE_CONV_2D", [cur, wt, bt], [y], padding="SAME", stride=1, depth_multiplier=1)
        elif k == "LOGISTIC":
            s, z = 1.0 / 256, -128
            y = g.tensor(f"t{i}", [1, h, w, c], "int8", s, z)
            g.op("LOGISTIC", [cur], [y])
        elif k == "RELU":
            s, z = rand_scale(rng, 0.01, 0.1), rand_zp(rng)
            y = g.tensor(f"t{i}", [1, h, w, c], "int8", s, z)
            g.op("RELU", [cur], [y])
        else:
            h, w = h // 2, w // 2
            y = g.tensor(f"t{i}", [1, h, w, c], "int8", s, z)
            g.op(k, [cur], [y], filter=2, stride=2, padding="VALID")
        kinds.append(k)
        cur = y
    feeds = [rand_int8(rng, (batch,) + tuple(g.tensors[x]["shape"][1:]))]
    return g.finish([x], [cur]), feeds, dict(kinds=kinds)


# ================================================================ every importer op x dtype, odd geometry
# The generators above keep their draw order (sweep cases stay reproducible); these are separate. Activations are
# int8 or uint8; uint8 models use TFLite's legacy asymmetric uint8 weights (per-tensor scale, zero point near 128).
DTYPES = ("int8", "uint8")
SYNTH_KINDS = ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "ADD", "SUB", "MUL", "AVERAGE_POOL_2D",
               "MAX_POOL_2D", "LOGISTIC", "RELU", "RELU6", "SOFTMAX", "ABS", "PAD", "RESHAPE", "RESIZE_BILINEAR",
               "RESIZE_NEAREST_NEIGHBOR", "QUANTIZE", "REQUANTIZE", "DEQUANTIZE")   # REQUANTIZE = QUANTIZE 8 -> 8 bit
ODD_CHANNELS = (1, 2, 3, 5, 7, 13, 17)


def rand_act(rng, dtype, shape):
    return rand_uint8(rng, shape) if dtype == "uint8" else rand_int8(rng, shape)


def rand_zp_dt(rng, dtype):
    return int(rng.integers(0, 256)) if dtype == "uint8" else rand_zp(rng)


def _odd_hw(rng, lo=1, hi=13):
    return int(rng.integers(lo, hi + 1)), int(rng.integers(lo, hi + 1))


def _weights(g, rng, name, shape, dtype, n_ch, qdim, s_in, per_channel=True):
    """int8: symmetric, per channel (or per tensor); uint8: asymmetric per tensor (TFLite uint8 conv / FC)."""
    if dtype == "uint8":
        ws = np.array([rand_scale(rng, 1e-3, 2e-2)], np.float32)
        wt = g.const(name, rng.integers(0, 256, size=shape), "uint8", ws, int(rng.integers(80, 177)), 0)
    else:
        ws = np.array([rand_scale(rng, 1e-3, 2e-2) for _ in range(n_ch if per_channel else 1)], np.float32)
        wt = g.const(name, rng.integers(-127, 128, size=shape), "int8", ws, 0, qdim)
    bs = (np.float64(np.float32(s_in)) * ws.astype(np.float64)).astype(np.float32)
    bias = g.const(name + "_b", rng.integers(-3000, 3000, size=n_ch), "int32",
                   np.broadcast_to(bs, (n_ch,)) if bs.size > 1 else bs, 0, 0)
    return wt, bias


def _out_size(n, k, s, d, pad):
    eff = (k - 1) * d + 1
    return (n + s - 1) // s if pad == "SAME" else (n - eff + s) // s


def _conv_geometry(rng, h, w, square_ok=True):
    """Odd kernel / stride / dilation / padding that leaves an output of at least 1x1."""
    while True:
        kh, kw = int(rng.choice([1, 2, 3, 5])), int(rng.choice([1, 2, 3, 5]))
        sh, sw = int(rng.choice([1, 2, 3])), int(rng.choice([1, 2, 3]))
        dh, dw = (int(rng.choice([1, 1, 2, 3])), int(rng.choice([1, 1, 2]))) if rng.random() < 0.4 else (1, 1)
        pad = str(rng.choice(["SAME", "VALID"]))
        ho, wo = _out_size(h, kh, sh, dh, pad), _out_size(w, kw, sw, dw, pad)
        if ho >= 1 and wo >= 1:
            return dict(k=(kh, kw), stride=(sh, sw), dilation=(dh, dw), padding=pad, ho=ho, wo=wo)


def _add_op(g, rng, kind, dtype, cur, shape, s, z, i):
    """Append one op of `kind` reading tensor `cur` [1, h, w, c] (scale s, zero point z); returns
    (out tensor, out shape, out scale, out zp, extra graph inputs [(tensor, shape)], desc) or None when the kind
    does not apply to this shape. Output stays 8-bit except DEQUANTIZE (float32)."""
    _, h, w, c = shape
    t = lambda nm, shp, sc, zp, dt=dtype: g.tensor(f"{nm}{i}", shp, dt, sc, zp)
    zo = lambda: rand_zp_dt(rng, dtype)
    act = _act(rng)
    if kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        geo = _conv_geometry(rng, h, w)
        if kind == "CONV_2D":
            co = int(rng.choice(ODD_CHANNELS))
            wt, bt = _weights(g, rng, f"w{i}", (co,) + geo["k"] + (c,), dtype, co, 0, s)
        else:
            mult = int(rng.choice([1, 1, 2, 3]))
            co = c * mult
            wt, bt = _weights(g, rng, f"w{i}", (1,) + geo["k"] + (co,), dtype, co, 3, s)
        so, zz = rand_scale(rng, 0.02, 0.3), zo()
        y = t("t", [1, geo["ho"], geo["wo"], co], so, zz)
        opts = dict(padding=geo["padding"], stride=geo["stride"], dilation=geo["dilation"], act=act)
        if kind == "DEPTHWISE_CONV_2D":
            opts["depth_multiplier"] = mult
        g.op(kind, [cur, wt, bt], [y], **opts)
        return y, [1, geo["ho"], geo["wo"], co], so, zz, [], dict(kind=kind, act=act, co=co, **{
            k: v for k, v in geo.items() if k not in ("ho", "wo")})
    if kind == "FULLY_CONNECTED":
        co = int(rng.choice(ODD_CHANNELS + (10, 33)))
        wt, bt = _weights(g, rng, f"w{i}", (co, h * w * c), dtype, co, 0, s)
        so, zz = rand_scale(rng, 0.05, 1.0), zo()
        y = t("t", [1, co], so, zz)
        g.op("FULLY_CONNECTED", [cur, wt, bt], [y], act=act)
        return y, [1, co], so, zz, [], dict(kind=kind, act=act, co=co)
    if kind in ("ADD", "SUB", "MUL"):
        shp2 = [1, h, w, c]
        s2, z2 = rand_scale(rng, 0.005, 0.1), zo()
        x2 = t("x2_", shp2, s2, z2)
        so = rand_scale(rng, 0.005, 0.2) if kind != "MUL" else rand_scale(rng, 1e-4, 1e-2)
        zz = zo()
        y = t("t", [1, h, w, c], so, zz)
        g.op(kind, [cur, x2], [y], act=act)
        return y, [1, h, w, c], so, zz, [(x2, shp2)], dict(kind=kind, act=act)
    if kind in ("AVERAGE_POOL_2D", "MAX_POOL_2D"):
        for _ in range(50):
            fh, fw = int(rng.integers(1, 5)), int(rng.integers(1, 5))
            sh, sw = int(rng.integers(1, 4)), int(rng.integers(1, 4))
            pad = str(rng.choice(["SAME", "VALID"]))
            ho, wo = _out_size(h, fh, sh, 1, pad), _out_size(w, fw, sw, 1, pad)
            if ho >= 1 and wo >= 1:
                break
        else:
            return None
        y = t("t", [1, ho, wo, c], s, z)
        g.op(kind, [cur], [y], filter=(fh, fw), stride=(sh, sw), padding=pad, act=act)
        return y, [1, ho, wo, c], s, z, [], dict(kind=kind, filter=(fh, fw), stride=(sh, sw), padding=pad, act=act)
    if kind in ("LOGISTIC", "SOFTMAX"):
        so, zz = 1.0 / 256, (0 if dtype == "uint8" else -128)
        y = t("t", [1, h, w, c], so, zz)
        beta = float(np.float32(rng.choice([1.0, 0.5, 2.0]))) if kind == "SOFTMAX" else None
        g.op(kind, [cur], [y], **({"beta": beta} if beta is not None else {}))
        return y, [1, h, w, c], so, zz, [], dict(kind=kind, beta=beta)
    if kind in ("RELU", "RELU6", "ABS"):
        so, zz = rand_scale(rng, 0.005, 0.1), zo()
        y = t("t", [1, h, w, c], so, zz)
        g.op(kind, [cur], [y])
        return y, [1, h, w, c], so, zz, [], dict(kind=kind)
    if kind == "PAD":
        pads = rng.integers(0, 3, size=(3, 2))
        pp = g.const(f"pads{i}", np.vstack([[0, 0], pads]), "int32")
        shp = [1, h + int(pads[0].sum()), w + int(pads[1].sum()), c + int(pads[2].sum())]
        y = t("t", shp, s, z)
        g.op("PAD", [cur, pp], [y])
        return y, shp, s, z, [], dict(kind=kind, pads=pads.tolist())
    if kind == "RESHAPE":
        shp = [1, w, h, c] if rng.random() < 0.5 else [1, h * w, 1, c]
        sh_ = g.const(f"shape{i}", np.array(shp), "int32")
        y = t("t", shp, s, z)
        g.op("RESHAPE", [cur, sh_], [y])
        return y, shp, s, z, [], dict(kind=kind, shape=shp)
    if kind in ("RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR"):
        ho, wo = _odd_hw(rng, 1, 17)
        mode = int(rng.integers(0, 3))                                   # 0 plain, 1 align_corners, 2 half_pixel
        if mode == 1 and (ho == 1 or wo == 1):
            mode = 0
        sz = g.const(f"size{i}", np.array([ho, wo]), "int32")
        y = t("t", [1, ho, wo, c], s, z)
        g.op(kind, [cur, sz], [y], align_corners=mode == 1, half_pixel_centers=mode == 2)
        return y, [1, ho, wo, c], s, z, [], dict(kind=kind, ho=ho, wo=wo, mode=mode)
    if kind == "REQUANTIZE":
        odt = str(rng.choice(DTYPES))
        so, zz = rand_scale(rng, 0.005, 0.1), rand_zp_dt(rng, odt)
        y = t("t", [1, h, w, c], so, zz, odt)
        g.op("QUANTIZE", [cur], [y])
        return y, [1, h, w, c], so, zz, [], dict(kind=kind, out_dtype=odt)
    if kind == "DEQUANTIZE":
        y = g.tensor(f"t{i}", [1, h, w, c], "float32")
        g.op("DEQUANTIZE", [cur], [y])
        return y, [1, h, w, c], None, None, [], dict(kind=kind)
    raise ValueError(kind)


def synth_op_case(kind: str, dtype: str, rng: np.random.Generator, batch: int = 3):
    """One op of every importer kind on `dtype` activations with odd geometry: non-square kernels, strides,
    dilations and pool windows, SAME / VALID, 1-pixel and odd sizes, odd channel counts (1..17).
    -> (tflite bytes, [input arrays [batch, ...]], description dict)."""
    g = TG()
    h, w = _odd_hw(rng)
    c = int(rng.choice(ODD_CHANNELS))
    desc = dict(kind=kind, dtype=dtype, h=h, w=w, c=c)
    if kind == "QUANTIZE":
        x = g.tensor("x", [1, h, w, c], "float32")
        feeds = [(rng.normal(0, 2.0, size=(batch, h, w, c)) * rng.choice([1, 50])).astype(np.float32)]
        y = g.tensor("y", [1, h, w, c], dtype, rand_scale(rng, 0.005, 0.1), rand_zp_dt(rng, dtype))
        g.op("QUANTIZE", [x], [y])
        return g.finish([x], [y]), feeds, desc
    s, z = rand_scale(rng, 0.005, 0.1), rand_zp_dt(rng, dtype)
    x = g.tensor("x", [1, h, w, c], dtype, s, z)
    r = _add_op(g, rng, kind, dtype, x, [1, h, w, c], s, z, 0)
    y, _, _, _, extra, d = r
    desc.update(d)
    feeds = [rand_act(rng, dtype, (batch, h, w, c))] + [rand_act(rng, dtype, (batch,) + tuple(shp[1:]))
                                                         for _, shp in extra]
    return g.finish([x] + [e for e, _ in extra], [y]), feeds, desc


GRAPH_KINDS = ("CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "SUB", "MUL", "AVERAGE_POOL_2D", "MAX_POOL_2D", "LOGISTIC",
               "RELU", "RELU6", "ABS", "PAD", "RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR", "REQUANTIZE")


def synth_graph_case(rng: np.random.Generator, dtype: str, n_ops: int = 5, batch: int = 2, kinds=GRAPH_KINDS,
                     tail: bool = True):
    """A seeded multi-op model on `dtype` activations: a chain of odd-geometry ops where two-input ops take a second
    branch computed from an earlier tensor of the chain (a DAG, not only a chain); optional RESHAPE + FC + SOFTMAX
    tail. Activations are kept small (<= 4096 elements per tensor). -> (tflite bytes, feeds, desc)."""
    g = TG()
    h, w = _odd_hw(rng, 4, 14)
    c = int(rng.choice((1, 2, 3, 5)))
    s, z = rand_scale(rng, 0.01, 0.1), rand_zp_dt(rng, dtype)
    x = g.tensor("x", [1, h, w, c], dtype, s, z)
    cur, shape, cdt = x, [1, h, w, c], dtype
    seen = [(x, [1, h, w, c], s, z, dtype)]
    ops, i = [], 0
    while len(ops) < n_ops and i < 10 * n_ops:
        i += 1
        k = str(rng.choice(kinds))
        if len(shape) != 4:
            break
        if k in ("ADD", "SUB", "MUL"):
            same = [e for e in seen[:-1] if e[1] == shape and e[4] == cdt]
            if not same:
                continue
            src = same[int(rng.integers(0, len(same)))]
            r = _add_op(g, rng, k, cdt, cur, shape, s, z, i)
            if r is None:
                continue
            y, shp, so, zz, extra, d = r
            # rewire the op's second input from a new graph input to the earlier chain tensor
            name, ins, outs, opts = g.ops[-1]
            g.ops[-1] = (name, [ins[0], src[0]], outs, opts)
            q = g.tensors[src[0]]
            g.tensors[extra[0][0]].update(scale=q["scale"], zp=q["zp"])     # unused tensor; keep it consistent
            d["second"] = g.tensors[src[0]]["name"]
        else:
            r = _add_op(g, rng, k, cdt, cur, shape, s, z, i)
            if r is None:
                continue
            y, shp, so, zz, extra, d = r
        if int(np.prod(shp)) > 4096:
            g.ops.pop()
            continue
        if k == "REQUANTIZE":
            cdt = d["out_dtype"]
        cur, shape, s, z = y, shp, so, zz
        seen.append((y, shp, s, z, cdt))
        ops.append(d)
    if tail and len(shape) == 4:
        r = _add_op(g, rng, "FULLY_CONNECTED", cdt, cur, shape, s, z, i + 1)
        cur, shape, s, z, _, d = r
        ops.append(d)
        so, zz = 1.0 / 256, (0 if cdt == "uint8" else -128)
        y = g.tensor(f"t{i + 2}", shape, cdt, so, zz)
        g.op("SOFTMAX", [cur], [y], beta=1.0)
        ops.append(dict(kind="SOFTMAX"))
        cur = y
    feeds = [rand_act(rng, dtype, (batch, h, w, c))]
    return g.finish([x], [cur]), feeds, dict(dtype=dtype, h=h, w=w, c=c, ops=ops)
