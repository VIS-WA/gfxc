"""Graphs that `gfxc compile` and `gfxc inspect` accept by name instead of a .tflite file.

The end-to-end pipelines of the example set (sensor pre-processing + model as one graph), built by
zoo/pipelines/e2e.py in the repository folder:

  e2e_vww_rgb_qvga      colour QVGA camera frame -> crop, resize, normalise -> MLPerf Tiny VWW MobileNetV1-0.25
  e2e_pd_rgb2grey_qvga  colour QVGA camera frame -> crop, resize, grey, normalise -> TFLM person_detect
  e2e_gaze_grey_qqvga   grey QQVGA camera frame -> crop, resize, normalise -> TinyTrackerS-shaped stand-in (random
                        weights: timing and plan structure only)
"""
from __future__ import annotations

import sys
from pathlib import Path

from .ir import Graph

ZOO_DIR = Path(__file__).resolve().parents[1] / "zoo"


def _e2e(builder: str):
    def build() -> Graph:
        if str(ZOO_DIR) not in sys.path:
            sys.path.insert(0, str(ZOO_DIR))
        from pipelines import e2e
        return getattr(e2e, builder)()
    build.__name__ = builder
    return build


ZOO = {"e2e_vww_rgb_qvga": _e2e("build_vww_rgb"),
       "e2e_pd_rgb2grey_qvga": _e2e("build_pd_rgb2grey"),
       "e2e_gaze_grey_qqvga": _e2e("build_gaze")}
