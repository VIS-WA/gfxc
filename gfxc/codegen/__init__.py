"""gfxc code generator (track CODEGEN): lowering to per-step variants, cost model, simulation executor of a
plan, and the plain-C emitter. Entry point: gfxc.pipeline.compile."""
from .lower import CompileError, StepInfo, VariantSpec, lower

__all__ = ["CompileError", "StepInfo", "VariantSpec", "lower"]
