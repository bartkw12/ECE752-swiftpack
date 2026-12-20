"""Compile a kernel through upstream's TransformationPipeline, choosing the njit flags after.

- @swiftpack fixes its njit flags when the decorator runs, BEFORE the scheduler is asked for
  a plan, so a scheduler cannot decide them. smart_compile runs the same pipeline, then sets
  parallel=True only if the result contains a prange (fastmath=True always).
- boundscheck=True: an out-of-bounds access raises (IndexError in serial code, SystemError
  inside a prange) instead of silently corrupting memory. Never time with it on.
"""
import ast
import contextlib
import copy
import inspect
import io
import textwrap
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from swiftpack.compiler import TransformationPipeline
from swiftpack.scheduler import Scheduler
from swiftpack.smart.nest import function_def


class FixedScheduler(Scheduler):
    """A scheduler that returns a given plan: [(TransformationClass, kwargs), ...]."""

    def __init__(self, plan):
        self.plan = list(plan)

    def schedule(self, tree):
        return self.plan


@dataclass
class Compiled:
    fn: object          # the njit function
    tree: ast.Module    # the transformed AST
    source: str         # ast.unparse(tree)
    log: list           # the pipeline's "[Pipeline] Step ..." lines
    parallel: bool      # compiled with parallel=True (the code has a prange)

    @property
    def all_applied(self):
        return all("APPLIED" in line for line in self.log)


def parse_kernel(kernel):
    # - Source text, a Python function (defined in a .py file), or an AST (copied).
    if isinstance(kernel, str):
        return ast.parse(textwrap.dedent(kernel))
    if isinstance(kernel, ast.AST):
        return copy.deepcopy(kernel)
    tree = ast.parse(textwrap.dedent(inspect.getsource(kernel)))
    function_def(tree).decorator_list = []
    return tree


def has_prange(tree):
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "prange"
               for n in ast.walk(tree))


def transform(kernel, scheduler):
    """Run upstream's pipeline; returns (tree, pipeline log lines). Its prints are captured."""
    tree = parse_kernel(kernel)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tree = TransformationPipeline(scheduler).execute(tree)
    ast.fix_missing_locations(tree)
    return tree, [line for line in buf.getvalue().splitlines() if line.startswith("[Pipeline]")]


def compile_tree(tree, boundscheck=False, parallel=None, extra_globals=None):
    """Turn a (transformed) kernel AST into an njit function."""
    if parallel is None:
        parallel = has_prange(tree)
    scope = {"np": np, "prange": prange, **(extra_globals or {})}
    local = {}
    exec(compile(tree, "<swiftpack.smart>", "exec"), scope, local)
    py_fn = local[function_def(tree).name]
    return njit(fastmath=True, parallel=parallel, boundscheck=boundscheck)(py_fn), parallel


def smart_compile(kernel, scheduler, boundscheck=False, extra_globals=None):
    """Pipeline + njit(fastmath=True, parallel=<has a prange>, boundscheck=...)."""
    tree, log = transform(kernel, scheduler)
    fn, parallel = compile_tree(tree, boundscheck, extra_globals=extra_globals)
    return Compiled(fn, tree, ast.unparse(tree), log, parallel)
