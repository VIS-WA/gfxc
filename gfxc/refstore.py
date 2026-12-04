"""the CPU reference of one calibration split, computed in sample batches with bounded memory.

The accuracy check (gfxc.pipeline.Oracle) reads the CPU reference value of every tensor for every calibration sample
(reference reuse: a CPU step whose inputs equal the reference produces the reference). Held whole, that is the
per-sample activation bytes times the set size (QuickSRNet-small: 9.5 MB per sample, 17 GB for its 1774-sample set),
and the reference run itself needs int64 temporaries of the whole set. RefStore runs the reference in batches of
`batch` samples (sample_chunk: at most SIM_CHUNK_ELEMS elements of the graph's largest per-sample tensor), keeps
batches in RAM up to `ram_mb` and spills the others to .npy files in a temporary directory (GFXC_SPILL_DIR, else the
system temp dir; removed with the store). Reads copy only the rows asked for, so resident memory stays within
ram_mb plus one batch whatever the set size. Values are those of reference.run(keep=True) on the whole set: every
reference op computes each sample independently.

Env: GFXC_REF_RAM_MB (default 512) RAM budget per store; GFXC_SIM_CHUNK_ELEMS (default 2^23) batch size bound;
GFXC_SPILL_DIR spill directory.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import weakref
from collections.abc import Mapping

import numpy as np

from .ir import NP_DTYPE, Graph
from .reference import run as ref_run

SIM_CHUNK_ELEMS = int(os.environ.get("GFXC_SIM_CHUNK_ELEMS", 1 << 23))
REF_RAM_MB = float(os.environ.get("GFXC_REF_RAM_MB", 512))


def n_samples(x) -> int:
    return len(x[0]) if isinstance(x, (list, tuple)) else len(x)


def samples(x, sl):
    return [a[sl] for a in x] if isinstance(x, (list, tuple)) else x[sl]


def act_tensors(g: Graph) -> list:
    """Non-constant tensors with a known per-sample shape."""
    return [t for t in g.tensors.values() if not t.is_const and t.shape is not None and len(t.shape) >= 1
            and all(int(d) > 0 for d in t.shape[1:])]


def sample_elems(g: Graph) -> int:
    """Elements per sample of the graph's largest tensor."""
    return max((int(np.prod(t.shape[1:], dtype=np.int64)) for t in act_tensors(g)), default=1)


def sample_bytes(g: Graph) -> int:
    """Bytes per sample of a keep=True reference run (every non-constant tensor)."""
    return sum(int(np.prod(t.shape[1:], dtype=np.int64)) * np.dtype(NP_DTYPE.get(t.dtype, np.int64)).itemsize
               for t in act_tensors(g))


def sample_chunk(g: Graph, n: int, elems: int | None = None) -> int:
    """Samples simulated / reference-run at once: all n while n x the largest per-sample tensor stays within
    `elems` (default SIM_CHUNK_ELEMS) elements, else as many as fit (at least 1)."""
    elems = SIM_CHUNK_ELEMS if elems is None else elems
    per = sample_elems(g)
    return n if per * n <= elems else max(1, elems // per)


class RefStore(Mapping):
    """CPU reference values of a calibration split, batch by batch (module doc). As a Mapping (name -> the whole
    split's array) it materialises a tensor on access: for small sets and tests only; the bounded reads are rows(),
    batch() and view()."""

    def __init__(self, g: Graph, x, batch: int | None = None, ram_mb: float | None = None,
                 spill_dir: str | None = None, on_batch=None, vals: dict | None = None):
        """x: the split's inputs (array, or list in g.inputs order). on_batch(vals, a, b): called with the
        activations of samples a..b as they are computed (e.g. conv input histograms). vals: an existing whole-set
        reference (keep=True) to wrap as one resident batch (no copy)."""
        self.g = g
        self.n = n_samples(x) if x is not None else len(vals[g.inputs[0]])
        self.consts = {nm: t.data for nm, t in g.tensors.items() if t.is_const}
        self._res: dict[int, dict] = {}
        self._files: dict[int, dict] = {}
        self.dir = None
        self.resident_bytes = 0
        if vals is not None:
            self.batch = max(self.n, 1)
            self.bounds = [(0, self.n)]
            act = {k: v for k, v in vals.items() if k in g.tensors and not g.t(k).is_const}
            self._res[0] = act
            self.meta = {k: (np.asarray(v).shape[1:], np.asarray(v).dtype) for k, v in act.items()}
            self.resident_bytes = sum(np.asarray(v).nbytes for v in act.values())
            return
        self.batch = batch or sample_chunk(g, self.n)
        self.bounds = [(a, min(self.n, a + self.batch)) for a in range(0, self.n, self.batch)]
        ram = (REF_RAM_MB if ram_mb is None else ram_mb) * 2 ** 20
        feed = (lambda a: a) if len(g.inputs) > 1 else (lambda a: [a])
        self.meta = {}
        for j, (a, b) in enumerate(self.bounds):
            v = ref_run(g, feed(samples(x, slice(a, b))), keep=True)
            act = {k: v[k] for k in v if k in g.tensors and not g.t(k).is_const}
            for k, arr in act.items():
                if np.ndim(arr) == 0 or len(arr) != b - a:
                    raise ValueError(f"reference value {k} has no sample axis: {np.shape(arr)}")
                self.meta.setdefault(k, (arr.shape[1:], arr.dtype))
            if on_batch is not None:
                on_batch(act, a, b)
            nb = sum(arr.nbytes for arr in act.values())
            if j == 0 or self.resident_bytes + nb <= ram:
                self._res[j] = act
                self.resident_bytes += nb
            else:
                self._spill(j, act, spill_dir)

    # ------------------------------------------------------------------ storage
    def _spill(self, j: int, act: dict, spill_dir: str | None):
        if self.dir is None:
            base = spill_dir or os.environ.get("GFXC_SPILL_DIR") or None
            if base:
                os.makedirs(base, exist_ok=True)
            self.dir = tempfile.mkdtemp(prefix="gfxc_ref_", dir=base)
            weakref.finalize(self, shutil.rmtree, self.dir, True)
            self._ids = {k: i for i, k in enumerate(self.meta)}
        files = {}
        for k, arr in act.items():
            p = os.path.join(self.dir, f"b{j}_t{self._ids.setdefault(k, len(self._ids))}.npy")
            np.save(p, np.ascontiguousarray(arr))
            files[k] = p
        self._files[j] = files

    @property
    def spilled(self) -> int:
        """Number of batches on disk."""
        return len(self._files)

    def batch_of(self, i: int) -> int:
        return i // self.batch

    def _batch_rows(self, name: str, j: int, rows):
        """Rows (slice or index array, batch-relative) of tensor `name` in batch j, as a new / view array."""
        if j in self._res:
            return self._res[j][name][rows]
        a = np.load(self._files[j][name], mmap_mode="r")
        out = np.array(a[rows])
        del a
        return out

    def rows(self, name: str, sel):
        """Tensor `name` on the samples sel (slice with step 1, or an index array in any order); constants whole."""
        if name in self.consts:
            return self.consts[name]
        if isinstance(sel, slice):
            a, b, st = sel.indices(self.n)
            if st == 1:
                j0, j1 = self.batch_of(a), self.batch_of(max(a, b - 1))
                if j0 == j1:
                    o = self.bounds[j0][0]
                    return self._batch_rows(name, j0, slice(a - o, b - o))
            sel = np.arange(self.n)[sel]
        idx = np.asarray(sel, np.int64)
        shape, dtype = self.meta[name]
        out = np.empty((len(idx),) + tuple(shape), dtype)
        bid = idx // self.batch
        for j in np.unique(bid):
            m = bid == j
            out[m] = self._batch_rows(name, int(j), idx[m] - self.bounds[j][0])
        return out

    def batch_vals(self, j: int) -> dict:
        """Every activation of batch j (loaded from disk when spilled) plus the constants."""
        if j in self._res:
            act = self._res[j]
        else:
            act = {k: np.load(p) for k, p in self._files[j].items()}
        return {**self.consts, **act}

    def view(self, sel) -> "RefView":
        """Lazy mapping name -> rows(name, sel) (e.g. view(slice(0, 32)) for the first 32 samples)."""
        return RefView(self, sel)

    # ------------------------------------------------------------------ Mapping (whole split, materialised)
    def __getitem__(self, name):
        if name in self.consts:
            return self.consts[name]
        if name not in self.meta:
            raise KeyError(name)
        return self.rows(name, slice(0, self.n))

    def __contains__(self, name) -> bool:
        return name in self.meta or name in self.consts

    def __iter__(self):
        return iter(list(self.consts) + list(self.meta))

    def __len__(self) -> int:
        return len(self.consts) + len(self.meta)


class RefView(Mapping):
    """Lazy mapping over some samples of a RefStore (constants whole)."""

    def __init__(self, store: RefStore, sel):
        self.store, self.sel = store, sel

    def __getitem__(self, name):
        if name not in self.store:
            raise KeyError(name)
        return self.store.rows(name, self.sel)

    def __contains__(self, name) -> bool:
        return name in self.store

    def __iter__(self):
        return iter(self.store)

    def __len__(self) -> int:
        return len(self.store)
