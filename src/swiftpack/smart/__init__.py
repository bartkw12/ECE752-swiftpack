"""Our additions to swiftpack (ECE 752 GEMVER project). Upstream files are not modified.

- nest:             OnNest (run an upstream pass on one top-level nest) and nest helpers
- deps:             array-aware dependence analysis (interchange, parallel loops, fusion)
- loop_fusion:      LoopFusion of two adjacent nests
- loop_unroll_safe: UnrollWithRemainder (unrolling with a remainder loop)
- compile:          smart_compile (pipeline + njit flags chosen after scheduling)
- scheduler:        SmartScheduler (reads the nests, then picks order, fusion, prange)
"""
from swiftpack.smart.nest import OnNest, function_def, top_level_nests, loop_chain, loop_vars
from swiftpack.smart.deps import (Verdict, analyze, can_fuse, can_interchange, carried_by,
                                  carried_loops, dependences, stage_graph, swap_sequence)
from swiftpack.smart.loop_fusion import LoopFusion, fusion_verdict
from swiftpack.smart.loop_unroll_safe import UnrollWithRemainder
from swiftpack.smart.compile import FixedScheduler, Compiled, smart_compile, transform, compile_tree
from swiftpack.smart.scheduler import SmartScheduler, plan_text

__all__ = [
    "OnNest", "function_def", "top_level_nests", "loop_chain", "loop_vars",
    "Verdict", "analyze", "can_fuse", "can_interchange", "carried_by", "carried_loops",
    "dependences", "stage_graph", "swap_sequence",
    "LoopFusion", "fusion_verdict", "UnrollWithRemainder",
    "FixedScheduler", "Compiled", "smart_compile", "transform", "compile_tree",
    "SmartScheduler", "plan_text",
]
