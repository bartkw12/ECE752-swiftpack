"""SmartScheduler (swiftpack.smart.scheduler): the plan it picks, and that the result is correct.

- Correctness runs use boundscheck=True: an out-of-bounds access raises instead of passing.
- Every plan must go through upstream's TransformationPipeline with every step APPLIED
  (the plan's nest numbers are only right if nothing is skipped).
"""
import numpy as np
import pytest

from swiftpack.smart import SmartScheduler, plan_text, smart_compile

from smart_common import GEMVER_SRC, MATMUL_SRC, gemver_correct, orders


def run(src, n_check=None, **kw):
    sched = SmartScheduler(verbose=False, **kw)
    compiled = smart_compile(src, sched, boundscheck=True)
    assert compiled.all_applied, compiled.log
    assert len(compiled.log) == len(sched.plan)
    return sched, compiled


def logged(sched, *words):
    return any(all(w in line for w in words) for line in sched.decisions)


# ---------- GEMVER ----------

def test_gemver_plan():
    # - Exchange S2, fuse S1 + S2, prange on S4, LVN: Baseline 11 plus a parallel S4
    sched, c = run(GEMVER_SRC)
    assert plan_text(sched.plan) == [
        "LoopExchange on nest 1 (i, j)",
        "LoopFusion of nests 0 + 1 at depth 2",
        "LoopParallelism on nest 2 (i)",
        "LocalValueNumbering",
    ]
    assert orders(c.tree) == ["ij", "i", "ij"]
    assert c.parallel and c.source.count("prange(") == 1
    assert "for i in prange(n):" in c.source.split("x[i] = ")[-1]     # the prange is on S4


def test_gemver_reasons():
    sched, _ = run(GEMVER_SRC)
    assert logged(sched, "nest 1", "A[j, i] has i in the last dimension", "ji")
    assert logged(sched, "fuse at depth 2", "A")
    assert logged(sched, "no fusion", "x")                     # S3 + S4: S4 needs all of x
    assert logged(sched, "serial, outer loop i carries x")      # the fused S1 + S2
    assert logged(sched, "serial, only vectors")                # S3
    assert logged(sched, "prange over i")                       # S4
    assert not logged(sched, "reuse")                           # GEMVER: nothing to tile


@pytest.mark.parametrize("n", [37, 64, 129])
def test_gemver_correct(n):
    _, c = run(GEMVER_SRC)
    assert gemver_correct(c.fn, n)


def test_pipeline_matches_plan():
    # - The pipeline's result is the tree the scheduler planned on
    sched, c = run(GEMVER_SRC)
    import ast
    assert ast.unparse(c.tree) == ast.unparse(sched.planned)


def test_without_lvn():
    sched, c = run(GEMVER_SRC, lvn=False)
    assert "LocalValueNumbering" not in plan_text(sched.plan)
    assert gemver_correct(c.fn, 37)


# - Module-level kernel for upstream's @swiftpack (it reads the source with inspect)
def gemver_plain(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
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


def test_through_swiftpack_decorator(capsys):
    # - The same scheduler through @swiftpack (its default flags: parallel=True, fastmath=True)
    from swiftpack import swiftpack
    fn = swiftpack(gemver_plain, scheduler=SmartScheduler(verbose=False))
    log = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[Pipeline]")]
    assert len(log) == 4 and all("APPLIED" in l for l in log)
    assert gemver_correct(fn, 37)


# ---------- matmul (the professor's kernel, with B_in) ----------

def matmul_case(n, seed=1):
    r = np.random.default_rng(seed)
    A, B, C = r.random((n, n)), r.random((n, n)), r.random((n, n))
    return A, B, C, C + A @ B


def test_matmul_plan():
    # - ikj (C and B stride-1), prange over i, reuse logged but not tiled
    sched, c = run(MATMUL_SRC)
    assert plan_text(sched.plan) == [
        "LoopExchange on nest 0 (j, k)",
        "LoopParallelism on nest 0 (i)",
        "LocalValueNumbering",
    ]
    assert orders(c.tree) == ["ikj"]
    assert logged(sched, "A_in[i, k] across j", "LoopTiling only strip-mines")


@pytest.mark.parametrize("n", [37, 64])
def test_matmul_correct(n):
    _, c = run(MATMUL_SRC)
    A, B, C, want = matmul_case(n)
    c.fn(A, B, C)
    assert np.allclose(C, want, rtol=1e-5, atol=1e-5)


# ---------- other kernels: the scheduler must not be GEMVER-specific ----------

RECURRENCE_SRC = '''
def recurrence(A, B):
    n = A.shape[0]
    m = A.shape[1]
    for i in range(1, n):
        for j in range(m):
            A[i, j] = A[i - 1, j] + B[i, j]
'''


def test_recurrence_stays_serial():
    # - Row i needs row i - 1: the outer loop carries A, so no prange; j stays inner (stride-1)
    sched, c = run(RECURRENCE_SRC)
    assert plan_text(sched.plan) == ["LocalValueNumbering"]
    assert logged(sched, "serial, outer loop i carries A")
    r = np.random.default_rng(2)
    A, B = r.random((37, 29)), r.random((37, 29))
    want = A.copy()
    for i in range(1, 37):
        want[i] = want[i - 1] + B[i]
    c.fn(A, B)
    assert np.allclose(A, want)


COLUMNS_SRC = '''
def scale_columns(A, B):
    n = A.shape[1]
    m = A.shape[0]
    for i in range(n):
        for j in range(m):
            B[j, i] = 2.0 * A[j, i]
'''


def test_interchange_refused_when_ranges_differ():
    # - ji would be stride-1, but LoopExchange swaps only the names: with range(n) / range(m)
    #   that would be wrong code, so the order stays ij (and i is still parallel)
    sched, c = run(COLUMNS_SRC)
    assert plan_text(sched.plan) == ["LoopParallelism on nest 0 (i)", "LocalValueNumbering"]
    assert logged(sched, "keep ij", "different ranges")
    r = np.random.default_rng(3)
    A, B = r.random((29, 37)), np.zeros((29, 37))
    c.fn(A, B)
    assert np.allclose(B, 2.0 * A)


MVT_SRC = '''
def mvt(A, x1, x2, y1, y2):
    n = A.shape[0]
    for i in range(n):
        for j in range(n):
            x1[i] = x1[i] + A[i, j] * y1[j]
    for i in range(n):
        for j in range(n):
            x2[i] = x2[i] + A[j, i] * y2[j]
'''


@pytest.mark.parametrize("n", [37, 64])
def test_mvt_correct(n):
    # - PolyBench mvt: the second nest is exchanged and fused with the first (A read once)
    sched, c = run(MVT_SRC)
    assert plan_text(sched.plan)[:2] == ["LoopExchange on nest 1 (i, j)", "LoopFusion of nests 0 + 1 at depth 2"]
    r = np.random.default_rng(4)
    A, x1, x2, y1, y2 = r.random((n, n)), *[r.random(n) for _ in range(4)]
    w1, w2 = x1 + A @ y1, x2 + A.T @ y2
    c.fn(A, x1, x2, y1, y2)
    assert np.allclose(x1, w1) and np.allclose(x2, w2)
