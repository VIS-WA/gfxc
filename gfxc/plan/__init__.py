"""gfxc planner core: exact DP over the ordered layer chain (staged hybrid, search core).

Input/output contract:. Independent of the IR.
"""
from .model import (BoardModel, Conversion, Problem, Step, Variant, board_from_dict, problem_from_dict,
                    steps_from_lists)
from .objectives import KNOWN_OBJECTIVES, OBJECTIVES
from .planner import PlanReport, explain, gating_break_even_s, plan, plan_to_dict
from .timeline import Metrics, Plan, evaluate
from .dp import search
from .brute import enumerate_plans

__all__ = ["BoardModel", "Conversion", "Problem", "Step", "Variant", "board_from_dict", "problem_from_dict",
           "steps_from_lists", "OBJECTIVES", "KNOWN_OBJECTIVES", "PlanReport", "explain", "gating_break_even_s",
           "plan", "plan_to_dict", "Metrics", "Plan", "evaluate", "search", "enumerate_plans"]
