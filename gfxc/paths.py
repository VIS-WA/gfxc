"""Where gfxc finds the files it does not generate. Every location is a setting (environment variable); the defaults
need no particular folder names, so a worktree or an exported copy of the compiler builds without symlinks.

  runtime   GFXC_RUNTIME      the C runtime shipped with the package: <package root>/runtime, i.e. the folder that
                              holds gfxc/ (found relative to this file, whatever that folder is called)
  project   GFXC_PROJECT      the project tree holding the board programs (boards/apollo4p/,
                              boards/renesas_ra8p1/): the nearest folder above the package root that has a
                              boards/ folder with one of them, else the package root's parent
  ambiq     GFXC_AMBIQSUITE   AmbiqSuite R4.3.0 (Apollo4 Plus SDK; its CMSIS-NN builds the host library):
                              default <package root>/third_party/AmbiqSuite_R4.3.0 (not shipped; tests that need it skip)

The runtime's Makefiles (runtime/nema, runtime/dave, gfxc/profile/host_*) ask this file for their defaults, so they
follow the same settings:  python3 gfxc/paths.py rel apollo4p|ra8p1|project|runtime|ambiq  prints the
location relative to the current directory (make cannot handle the space in an absolute project path).
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]           # the folder holding gfxc/, runtime/, zoo/, tests/
BOARD_PROGRAMS = {"apollo4p": Path("boards") / "apollo4p" / "board_program", "ra8p1": Path("boards") / "renesas_ra8p1" / "board_program"}
# boards with a board program that is not used to locate the project root (project_root keeps looking for the two above)
EXTRA_PROGRAMS = {"stm32n6": Path("boards") / "stm32n6" / "board_program"}
AMBIQSUITE_DEFAULT = PACKAGE_ROOT / "third_party" / "AmbiqSuite_R4.3.0"
# STM32N6: ST's public trees (CMSIS core + device header, HAL) and ST's binary NemaGFX for the N6 (licence:
# used only on ST parts, referenced by path, never copied into the repository or repro bundles, never disassembled)
STM32N6_REF_DEFAULT = PACKAGE_ROOT / "third_party" / "stm32n6_ref"


def _env(name: str) -> Path | None:
    v = os.environ.get(name)
    return Path(v).expanduser() if v else None


def runtime_dir() -> Path:
    return _env("GFXC_RUNTIME") or PACKAGE_ROOT / "runtime"


def project_root() -> Path:
    env = _env("GFXC_PROJECT")
    if env is not None:
        return env
    for d in PACKAGE_ROOT.parents:
        if any((d / p).is_dir() for p in BOARD_PROGRAMS.values()):
            return d
    return PACKAGE_ROOT.parent


def board_program(board: str) -> Path:
    """The board program a cross build of `board` links (startup, linker script, SDK glue)."""
    return project_root() / {**BOARD_PROGRAMS, **EXTRA_PROGRAMS}[board]


def stm32n6_ref_dir() -> Path:
    """GFXC_STM32N6_REF: folder with STM32CubeN6 (CMSIS core), cmsis-device-n6, stm32n6xx-hal-driver."""
    return _env("GFXC_STM32N6_REF") or STM32N6_REF_DEFAULT


def nemagfx_n6_dir() -> Path:
    """GFXC_NEMAGFX_N6: ST's NemaGFX for the STM32N6 (include/, lib/core/cortex_m55/gcc); default <ref>/nemagfx."""
    return _env("GFXC_NEMAGFX_N6") or stm32n6_ref_dir() / "nemagfx"


def ambiqsuite_dir() -> Path:
    return _env("GFXC_AMBIQSUITE") or AMBIQSUITE_DEFAULT


def _main(argv: list[str]) -> int:
    where = {"apollo4p": lambda: board_program("apollo4p"), "ra8p1": lambda: board_program("ra8p1"),
             "project": project_root, "runtime": runtime_dir, "ambiq": ambiqsuite_dir}
    if len(argv) != 2 or argv[0] not in ("rel", "abs") or argv[1] not in where:
        print("usage: paths.py rel|abs " + "|".join(where), file=__import__("sys").stderr)
        return 2
    p = where[argv[1]]()
    print(os.path.relpath(p) if argv[0] == "rel" else p)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv[1:]))
