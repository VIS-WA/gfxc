"""Runtime dependency checks.

SciPy: the planner solves its MILPs with HiGHS through scipy.optimize.milp. SciPy 1.14.1 returned non-optimal plans
with status "optimal" on problems the test suite contains (tests/test_plan_planner.py
::test_screening_orders_but_never_prunes_cancelling_errors, tests/test_plan_invariants.py
::test_dp_equals_milp_equals_enumeration_chain); 1.18.1 solves them correctly. Older SciPy is refused, because the
wrong answer is silent. GFXC_ALLOW_OLD_SCIPY=1 downgrades the refusal to a warning (at your own risk).
"""
from __future__ import annotations

import os
import re
import warnings

from .errors import DependencyError

SCIPY_MIN = (1, 18)
_checked: str | None = None


def _ver(s: str) -> tuple[int, ...]:
    m = re.match(r"(\d+)\.(\d+)", s)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def check_scipy(version: str | None = None) -> str:
    """Raise DependencyError if SciPy is missing or older than SCIPY_MIN (warn instead with GFXC_ALLOW_OLD_SCIPY=1).
    Returns the version string. `version` overrides the installed one (tests)."""
    global _checked
    if version is None:
        if _checked is not None:
            return _checked
        try:
            import scipy
        except ImportError as e:
            raise DependencyError("SciPy is not installed; the planner needs scipy>=%d.%d (pip install 'scipy>=%d.%d')"
                                  % (SCIPY_MIN * 2)) from e
        version = scipy.__version__
        _checked = version
    if _ver(version) < SCIPY_MIN:
        msg = (f"SciPy {version} is too old: the planner's MILP solver (HiGHS) in SciPy < {SCIPY_MIN[0]}.{SCIPY_MIN[1]} "
               f"can return a non-optimal plan reported as optimal. Upgrade: pip install 'scipy>={SCIPY_MIN[0]}."
               f"{SCIPY_MIN[1]}'")
        if os.environ.get("GFXC_ALLOW_OLD_SCIPY", "") not in ("", "0"):
            warnings.warn(msg + " (continuing: GFXC_ALLOW_OLD_SCIPY is set)", RuntimeWarning, stacklevel=2)
        else:
            if _checked == version:
                _checked = None              # re-check (and fail again) on the next call
            raise DependencyError(msg + " (or set GFXC_ALLOW_OLD_SCIPY=1 to run anyway)")
    return version
