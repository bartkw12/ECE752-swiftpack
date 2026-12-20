"""Shared kernels and checks for the test_smart_*.py tests (swiftpack.smart)."""
import ast
import textwrap

import numpy as np

from swiftpack.smart import FixedScheduler, function_def, loop_chain, loop_vars, smart_compile, top_level_nests

# PolyBench GEMVER, loop order ij ij ij (same loops as Baseline 1)
GEMVER_SRC = '''
def gemver(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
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
'''

# The professor's matmul kernel, with B_in (his test reads an undefined global B)
MATMUL_SRC = '''
def matmul(A_in, B_in, C_out):
    n = A_in.shape[0]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C_out[i, j] += A_in[i, k] * B_in[k, j]
'''


def gemver_tree():
    return ast.parse(textwrap.dedent(GEMVER_SRC))


def nests_of(src_or_tree):
    tree = ast.parse(textwrap.dedent(src_or_tree)) if isinstance(src_or_tree, str) else src_or_tree
    return top_level_nests(function_def(tree))


def orders(tree):
    # - Loop order of every top-level nest, e.g. ["ij", "ji", "i", "ij"]
    return ["".join(loop_vars(loop_chain(n))) for n in nests_of(tree)]


def gemver_inputs(n, seed=0):
    r = np.random.default_rng(seed)
    return (1.5, 1.2, r.random((n, n)), *[r.random(n) for _ in range(8)])


def gemver_reference(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
    A += np.outer(u1, v1) + np.outer(u2, v2)
    x += beta * A.T @ y
    x += z
    w += alpha * A @ x


def gemver_correct(fn, n):
    # - fn updates A, x, w in place; compare with NumPy (rtol = atol = 1e-5)
    got = gemver_inputs(n)
    want = tuple(np.copy(a) if isinstance(a, np.ndarray) else a for a in got)
    fn(*got)
    gemver_reference(*want)
    return all(np.allclose(g, e, rtol=1e-5, atol=1e-5) for g, e in zip(got[2:], want[2:]))


def compile_gemver(plan, boundscheck=True):
    return smart_compile(GEMVER_SRC, FixedScheduler(plan), boundscheck=boundscheck)
