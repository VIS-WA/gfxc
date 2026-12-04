"""User-facing error types. Everything the `gfxc` command line reports as a one-line message (exit code 1) derives
from GfxcError; anything else is an internal error."""
from __future__ import annotations


class GfxcError(Exception):
    """A problem with the user's input or environment that gfxc can explain in one line."""


class DependencyError(GfxcError, RuntimeError):
    """An installed dependency is missing or too old."""


class ModelError(GfxcError, ValueError):
    """The input model cannot be compiled (unsupported operator, data type, structure, unreadable file)."""


class UnsupportedModelError(ModelError, NotImplementedError):
    """The model uses a feature gfxc does not support (operator, data type, structure)."""
