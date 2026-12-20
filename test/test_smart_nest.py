"""OnNest: upstream passes applied to one top-level nest (swiftpack.smart.nest)."""
import ast

import pytest

from swiftpack import LoopExchange, LoopParallelism
from swiftpack.smart import OnNest

from smart_common import compile_gemver, gemver_correct, gemver_tree, orders


def test_exchange_one_nest_only():
    # - Upstream LoopExchange (i, j) on the whole function flips all three 2-D nests;
    #   through OnNest only S2 changes: ij ij i ij -> ij ji i ij
    tree = OnNest().apply(gemver_tree(), pass_cls=LoopExchange, nest=1, target_loops=("i", "j"))
    assert orders(tree) == ["ij", "ji", "i", "ij"]


@pytest.mark.parametrize("pass_cls, kwargs, legal", [
    (LoopExchange, {"nest": 0, "target_loops": ("i", "j")}, True),
    (LoopExchange, {"nest": 2, "target_loops": ("i", "j")}, False),     # S3 is 1-D
    (LoopParallelism, {"nest": 1, "loop_var": "i"}, True),
    (LoopParallelism, {"nest": 1, "loop_var": "j"}, False),            # x[i] sum over j
    (LoopParallelism, {"nest": 0, "loop_var": "j"}, True),             # S1: every A[i, j] once
    (LoopParallelism, {"nest": 3, "loop_var": "j"}, False),            # w[i] sum over j
    (LoopParallelism, {"nest": 7, "loop_var": "i"}, False),            # no such nest
])
def test_legality_per_nest(pass_cls, kwargs, legal):
    assert OnNest().check_legality(gemver_tree(), pass_cls=pass_cls, **kwargs) is legal


def test_check_legality_does_not_change_the_tree():
    tree = gemver_tree()
    before = ast.dump(tree)
    OnNest().check_legality(tree, pass_cls=LoopExchange, nest=1, target_loops=("i", "j"))
    assert ast.dump(tree) == before


@pytest.mark.parametrize("n", [37, 129])
def test_pipeline_exchange_and_parallel_s4(n):
    # - Inside upstream's TransformationPipeline; bounds checking on
    c = compile_gemver([
        (OnNest, {"pass_cls": LoopExchange, "nest": 1, "target_loops": ("i", "j")}),
        (OnNest, {"pass_cls": LoopParallelism, "nest": 3, "loop_var": "i"}),
    ])
    assert c.all_applied, c.log
    assert c.parallel and c.source.count("prange") == 1
    assert gemver_correct(c.fn, n)
