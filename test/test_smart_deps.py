"""Array-aware dependence analysis (swiftpack.smart.deps)."""
import itertools

import pytest

from swiftpack.smart import (can_interchange, carried_by, carried_loops, function_def, stage_graph,
                             swap_sequence)

from smart_common import MATMUL_SRC, gemver_tree, nests_of


def one_nest(body, loops="ij", n="n"):
    # - A single nest "for i in range(n): for j in range(n): <body>" as a For node
    head = "".join(f"{'    ' * k}for {v} in range({n}):\n" for k, v in enumerate(loops))
    pad = "    " * len(loops)
    src = "def f(A, B, s, x, n):\n" + "".join("    " + line + "\n" for line in head.splitlines())
    src += "".join(f"    {pad}{line}\n" for line in body.strip().splitlines())
    return nests_of(src)[0]


def test_gemver_carried_loops():
    # - S2 and S4 carry their sums on j; S1 and S3 carry nothing
    s1, s2, s3, s4 = nests_of(gemver_tree())
    assert [carried_loops(n) for n in (s1, s2, s3, s4)] == [set(), {"j"}, set(), {"j"}]
    assert carried_by(s2) == {"j": ["x"]}


def test_gemver_interchange():
    for nest in (nests_of(gemver_tree())[k] for k in (0, 1, 3)):
        assert can_interchange(nest, ("j", "i"))


def test_matmul_every_order_is_legal():
    # - C[i, j] += ... : only k carries the sum, so all 6 orders are legal (C stays a sum over k
    #   in the same order for each element)
    nest = nests_of(MATMUL_SRC)[0]
    assert carried_loops(nest) == {"k"}
    for order in itertools.permutations("ijk"):
        assert can_interchange(nest, order), order


def test_scalar_like_sum_blocks_interchange():
    # - s[0] is summed over i AND j: the vectors include (<, >), so i <-> j is illegal
    nest = one_nest("s[0] = s[0] + A[i, j]")
    assert carried_loops(nest) == {"i", "j"}
    assert not can_interchange(nest, ("j", "i"))


@pytest.mark.parametrize("body, legal", [
    ("A[i, j] = A[i - 1, j] + 1.0", True),          # distance (1, 0) -> (0, 1)
    ("A[i, j] = A[i - 1, j + 1] + 1.0", False),     # distance (1, -1) -> (-1, 1)
    ("A[i, j] = A[i, j - 1] + 1.0", True),          # distance (0, 1) -> (1, 0)
])
def test_interchange_with_distances(body, legal):
    assert bool(can_interchange(one_nest(body), ("j", "i"))) is legal


def test_interchange_refuses_different_ranges():
    # - Upstream LoopExchange swaps the names, not the ranges: refuse
    src = ("def f(A, B):\n    for i in range(A.shape[0]):\n        for j in range(B.shape[1]):\n"
           "            A[i, j] = B[i, j]\n")
    verdict = can_interchange(nests_of(src)[0], ("j", "i"))
    assert not verdict and "ranges" in verdict.reason


def test_scalar_written_in_nest_is_carried_everywhere():
    nest = one_nest("t = A[i, j]\nB[i, j] = t")
    assert carried_loops(nest) == {"i", "j"}


def test_unknown_subscript_is_conservative():
    nest = one_nest("A[i, j] = A[B[i, j], j]")
    assert carried_loops(nest) == {"i", "j"}


def test_chained_subscripts_are_parsed():
    nest = one_nest("A[i][j] = A[i][j] + 1.0")
    assert carried_loops(nest) == set()


def test_swap_sequence():
    assert swap_sequence("ijk", "ikj") == [("j", "k")]
    assert swap_sequence("ijk", "kij") == [("j", "k"), ("i", "k")]
    assert swap_sequence("ij", "ij") == []


def test_gemver_stage_graph():
    edges = stage_graph(function_def(gemver_tree()))
    cross = {(e["src"], e["dst"], e["array"]): e["relation"] for e in edges if "relation" in e}
    assert cross == {(0, 1, "A"): "transposed",       # ddg.py misses this one
                     (1, 2, "x"): "elementwise",
                     (2, 3, "x"): "needs all",        # ...and this one
                     (0, 3, "A"): "elementwise"}
    loops = {(e["src"], e["array"]): e["carried_by"] for e in edges if "carried_by" in e}
    assert loops == {(1, "x"): "j", (3, "w"): "j"}
