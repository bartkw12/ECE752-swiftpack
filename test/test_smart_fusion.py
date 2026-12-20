"""LoopFusion and its legality rule (swiftpack.smart.loop_fusion, deps.can_fuse)."""
import ast

import pytest

from swiftpack import LoopExchange
from swiftpack.smart import LoopFusion, OnNest, can_fuse, function_def, top_level_nests

from smart_common import compile_gemver, gemver_correct, gemver_tree, nests_of, orders

EXCHANGE_S2 = (OnNest, {"pass_cls": LoopExchange, "nest": 1, "target_loops": ("i", "j")})
FUSE_S1_S2 = (LoopFusion, {"nests": (0, 1), "depth": 2})


def exchanged():
    # - GEMVER with S2 exchanged to ji (nests: S1 ij, S2 ji, S3 i, S4 ij)
    return OnNest().apply(gemver_tree(), pass_cls=LoopExchange, nest=1, target_loops=("i", "j"))


def test_s1_s2_after_exchange_is_legal_and_gives_baseline_11():
    tree = exchanged()
    s1, s2, _, _ = nests_of(tree)
    assert can_fuse(s1, s2, 2)
    LoopFusion().apply(tree, nests=(0, 1), depth=2)
    assert orders(tree) == ["ij", "i", "ij"]
    body = [ast.unparse(s) for s in top_level_nests(function_def(tree))[0].body[0].body]
    # - S2's {j: i, i: j} renaming done at once (one by one would give A[j, j])
    assert body == ["A[i, j] = A[i, j] + u1[i] * v1[j] + u2[i] * v2[j]",
                    "x[j] = x[j] + beta * A[i, j] * y[i]"]


def test_s1_s2_before_exchange_is_illegal():
    s1, s2, _, _ = nests_of(gemver_tree())
    verdict = can_fuse(s1, s2, 2)
    assert not verdict and "different loop variables" in verdict.reason


@pytest.mark.parametrize("pair, depth", [((2, 3), 1), ((1, 3), 1), ((1, 3), 2)])
def test_into_s4_is_illegal(pair, depth):
    # - S4 row i reads every x[j]
    nests = nests_of(exchanged())
    assert not can_fuse(nests[pair[0]], nests[pair[1]], depth)


def test_s2_ji_s4_depth2_star_level():
    # - Both touch x[C]; level R is in neither subscript -> "*" -> illegal.
    #   (Treating the missing level as distance 0 would wrongly call this legal.)
    nests = nests_of(exchanged())
    verdict = can_fuse(nests[1], nests[3], 2)
    assert not verdict and "'*'" in verdict.reason


def test_s2_ji_s3_depth1_is_illegal():
    # - S3 reads x[r] while S2 keeps adding to it in later rows (strict test; a
    #   reduction-aware test could allow it)
    nests = nests_of(exchanged())
    assert not can_fuse(nests[1], nests[2], 1)


def test_s2_ij_s3_depth1_is_legal():
    # - In the original order S2 finishes x[i] in outer iteration i, then S3 adds z[i]
    nests = nests_of(gemver_tree())
    assert can_fuse(nests[1], nests[2], 1)


ROW_SUM = '''
def f(A, B, x, y, n):
    for r in range(n):
        for c in range(n):
            x[r] = x[r] + A[r, c]
    for r in range(n):
        for c in range(n):
            y[c] = y[c] + x[r] * B[r, c]
'''


def test_row_sum_then_reader():
    a, b = nests_of(ROW_SUM)
    assert not can_fuse(a, b, 2)        # directions ("=", "*")
    assert can_fuse(a, b, 1)            # ("=",): row r of x is complete before b's row r


def test_refuses_non_adjacent_nests():
    assert not LoopFusion().check_legality(exchanged(), nests=(0, 2), depth=1)


def test_refuses_captured_name():
    src = ('def f(A, x, n, j):\n    for i in range(n):\n        A[i, 0] = 1.0\n'
           '    for r in range(n):\n        x[r] = x[r] + j\n')
    a, b = nests_of(src)
    verdict = can_fuse(a, b, 1)
    assert verdict  # j is not a loop variable of a here: fine
    src2 = src.replace("for i in range(n):\n        A[i, 0]", "for j in range(n):\n        A[j, 0]")
    a, b = nests_of(src2)
    assert not can_fuse(a, b, 1)        # b's free j would be captured by a's loop variable


@pytest.mark.parametrize("n", [37, 129, 130])
def test_fused_gemver_correct(n):
    c = compile_gemver([EXCHANGE_S2, FUSE_S1_S2])
    assert c.all_applied, c.log
    assert gemver_correct(c.fn, n)


@pytest.mark.parametrize("n", [37, 129])
def test_depth1_fusion_s2_s3_correct(n):
    c = compile_gemver([(LoopFusion, {"nests": (1, 2), "depth": 1})])
    assert c.all_applied, c.log
    assert orders(c.tree) == ["ij", "i", "ij"]       # S2+S3: "for i: (for j: ...); x[i] += z[i]"
    assert gemver_correct(c.fn, n)


def gemver_plain(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
    # - Module-level kernel for the @swiftpack decorator (it reads the source with inspect)
    n = A.shape[0]
    for i in range(n):
        for j in range(n):
            A[i, j] = A[i, j] + u1[i] * v1[j] + u2[i] * v2[j]
    for i in range(n):
        for j in range(n):
            x[i] = x[i] + beta * A[j, i] * y[j]
    for i in range(n):
        x[i] = x[i] + z[i]
    for i in range(n):
        for j in range(n):
            w[i] = w[i] + alpha * A[i, j] * x[j]


def test_through_the_swiftpack_decorator(capsys):
    # - The same plan through upstream's @swiftpack (it fixes the njit flags itself)
    from swiftpack import swiftpack
    from swiftpack.smart import FixedScheduler
    fn = swiftpack(gemver_plain, scheduler=FixedScheduler([EXCHANGE_S2, FUSE_S1_S2]),
                   parallel=False, fastmath=True)
    log = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[Pipeline]")]
    assert len(log) == 2 and all("APPLIED" in l for l in log)
    assert gemver_correct(fn, 129)
