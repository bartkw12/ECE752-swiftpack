"""UnrollWithRemainder (swiftpack.smart.loop_unroll_safe)."""
import ast
import textwrap

import pytest

from swiftpack import LoopParallelism, LoopUnrolling
from swiftpack.smart import FixedScheduler, OnNest, UnrollWithRemainder, transform

from smart_common import compile_gemver, gemver_correct, gemver_tree, orders


@pytest.mark.parametrize("n", [129, 130])
def test_inner_loop_of_s4(n):
    c = compile_gemver([(UnrollWithRemainder, {"nest": 3, "loop_var": "j", "factor": 4})])
    assert c.all_applied, c.log
    assert gemver_correct(c.fn, n)


@pytest.mark.parametrize("n", [37, 130])
def test_outer_loop_of_s1_adds_a_nest(n):
    # - The remainder of a top-level loop is a new top-level nest: later nest numbers shift
    c = compile_gemver([(UnrollWithRemainder, {"nest": 0, "loop_var": "i", "factor": 4})])
    assert c.all_applied, c.log
    assert orders(c.tree) == ["i", "ij", "ij", "i", "ij"]
    assert gemver_correct(c.fn, n)


def test_upstream_unrolling_writes_out_of_bounds():
    # - Root cause 2: upstream LoopUnrolling has no remainder. With bounds checking the
    #   bad access raises instead of corrupting the heap.
    c = compile_gemver([(LoopUnrolling, {"loop_var": "i", "factor": 4})])
    with pytest.raises(IndexError):
        gemver_correct(c.fn, 130)


COUNT = '''
def count(a, start, stop):
    for i in range(start, stop):
        a[0] = a[0] + 1
'''


@pytest.mark.parametrize("start, stop", [(0, 7), (3, 4), (0, 0), (5, 2), (-3, 9)])
def test_iteration_count(start, stop):
    # - Pure Python run of the transformed code: same number of iterations, also for an
    #   empty range (stop < start: Python's % alone would leave a remainder that runs)
    tree, log = transform(COUNT, FixedScheduler([(UnrollWithRemainder, {"nest": 0, "loop_var": "i", "factor": 4})]))
    assert "APPLIED" in log[0]
    scope = {}
    exec(compile(tree, "<t>", "exec"), scope)
    a = [0]
    scope["count"](a, start, stop)
    assert a[0] == max(stop - start, 0)


@pytest.mark.parametrize("plan_kwargs, why", [
    ({"nest": 3, "loop_var": "j", "factor": 1}, "factor below 2"),
    ({"nest": 9, "loop_var": "j", "factor": 4}, "no such nest"),
    ({"nest": 2, "loop_var": "j", "factor": 4}, "no j loop in S3"),
])
def test_refused(plan_kwargs, why):
    assert not UnrollWithRemainder().check_legality(gemver_tree(), **plan_kwargs), why


def test_refuses_prange_and_steps():
    tree = OnNest().apply(gemver_tree(), pass_cls=LoopParallelism, nest=3, loop_var="i")
    assert not UnrollWithRemainder().check_legality(tree, nest=3, loop_var="i", factor=4)
    stepped = ast.parse(textwrap.dedent('''
    def f(a, n):
        for i in range(0, n, 2):
            a[i] = 0.0
    '''))
    assert not UnrollWithRemainder().check_legality(stepped, nest=0, loop_var="i", factor=4)
