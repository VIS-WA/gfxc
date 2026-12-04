"""gfxc.profile - turn a board profiler log into the measured cost table of a board descriptor.

Firmware: boards/apollo4p/ / and boards/renesas_ra8p1/ /. Entry point: `python3 -m gfxc.profile LOG -o costs.yaml` (or `python3 -m gfxc.profile.parse ...`).
Names are imported lazily so that running the parse submodule as __main__ does not trigger a runpy warning.
"""
__all__ = ["SCHEMA", "ParseError", "build_table", "parse_log"]


def __getattr__(name):
    if name in __all__:
        from . import parse
        return getattr(parse, name)
    raise AttributeError(name)
