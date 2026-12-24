# GEMVER automation with swiftpack
# Bart Kowal - 400089782
#
# Part 2 of the GEMVER report: what the swiftpack compiler does with GEMVER.
# - Input: the plain PolyBench loop nest (same loops as Baseline 1), written once below.
# - Modes (same CLI style as gemver_numba_bench.py: N, then a mode word):
#     passes  each provided pass alone + the default scheduler: legality, correctness, time
#     search  every combination of the provided passes (252 schedules), best correct one
#     graphs  report figures: upstream DDG, our stage-level dependence graph, CFG
#     ir      LLVM IR vs assembly for the S4 loop, with and without fastmath
#     smart   the SmartScheduler (src/swiftpack/smart/scheduler.py) on GEMVER: plan, reasons,
#             code, correctness, time; compared with upstream's scheduler and Baselines 11/12
#     matmul  the SmartScheduler and upstream's default scheduler on the professor's matmul
#     eval    the report's summary table: best manual baseline (computed), @swiftpack default
#             scheduler, best provided-pass schedule (from `search`), SmartScheduler, libraries
# - Not named *_bench.py: demos/run_roofline.py runs every benchmarks/*_bench.py.
#
# How a schedule is run
# - The parent does all AST work. Steps run in the same loop as upstream's
#   TransformationPipeline.execute (and the result is cross-checked against it), plus an
#   ast.dump comparison: a step that changed nothing is logged "APPLIED (no change)".
# - Programs with the same source text are run once.
# - A child process gets only the source text and the njit flags:
#     1. correctness with NUMBA_BOUNDSCHECK=1 at N = 129, 512 and the timing N
#        (an out-of-bounds access raises instead of corrupting the heap);
#     2. a second child, without bounds checking, times PASS programs with
#        check_and_time_warm (warm timing, same as the main table). Timing runs one at a time.
# - Outcomes: PASS, WRONG (NumPy check fails), OOB (exception under bounds checking:
#   IndexError in serial code, SystemError inside a prange), CRASH (killed by a signal),
#   COMPILE-ERROR (e.g. a prange with step 4), TIMEOUT.
# - Timings on other machines are only indicative; report numbers come from the 5900X.

import os
import sys

# - Agg before anything imports pyplot (swiftpack.ddg and the bench file both do)
import matplotlib
matplotlib.use("Agg")

# - The bench file must load BEFORE numpy/scipy: it pins the BLAS libraries to 1 thread
#   through environment variables that are only read when NumPy loads.
import gemver_numba_bench as bench

import ast
import contextlib
import csv
import io
import itertools
import json
import platform
import re
import subprocess
import textwrap
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit, prange

from swiftpack import LocalValueNumbering, LoopExchange, LoopParallelism, LoopTiling, LoopUnrolling
from swiftpack.scheduler import AutoTileAndParallelizeScheduler
from swiftpack.smart import FixedScheduler, OnNest, SmartScheduler, plan_text, transform
from swiftpack.smart.compile import has_prange

ALPHA, BETA = bench.ALPHA, bench.BETA
CHECK_NS = (129, 512)                               # odd N exercises remainders
UPSTREAM_FLAGS = {"parallel": True, "fastmath": True}   # @swiftpack's default njit flags
RESULTS_DIR = "results"
NOISY_RATIO = 2.0       # median > 2 x fastest call: threads were interrupted (busy machine)
TIME_ATTEMPTS = 3       # re-time a noisy run up to this many times
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(REPO_DIR, "doc", "benchmarks", "gemver_images")

# PolyBench GEMVER, loop order ij ij ij (Baseline 1's loops). The automation starts from this.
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

# The professor's matmul kernel (test/test_matmul_transformer.py), with B_in: his test reads an
# undefined global B, so every schedule raises a TypingError that the test swallows.
MATMUL_SRC = '''
def matmul(A_in, B_in, C_out):
    n = A_in.shape[0]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C_out[i, j] += A_in[i, k] * B_in[k, j]
'''

STAGES = ("S1: A = A + u1 v1^T + u2 v2^T", "S2: x = x + beta A^T y", "S3: x = x + z",
          "S4: w = w + alpha A x")


def cpu_name():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    # - Windows: platform.processor() only gives "AMD64 Family 25 ..."; the registry has the name
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        pass
    return platform.processor() or platform.machine()


def cpu_note():
    # - Report numbers come from the 5900X; flag runs on any other machine
    name = cpu_name()
    return name if "5900X" in name else f"{name} (timings only indicative: report numbers come from the 5900X)"


# ---------------------------------------------------------
# Running a schedule (parent side: AST only)
# ---------------------------------------------------------
def _fmt_args(kwargs):
    parts = []
    for key, value in kwargs.items():
        if key == "directive":
            continue
        parts.append(",".join(map(str, value)) if isinstance(value, tuple) else str(value))
    return ", ".join(parts)


def step_label(cls, kwargs):
    # - e.g. "LoopExchange(i,j)", "LoopTiling(i, 32)", "LoopExchange[nest 1](i,j)"
    if cls is OnNest:
        rest = {k: v for k, v in kwargs.items() if k not in ("pass_cls", "nest")}
        return f"{kwargs['pass_cls'].__name__}[nest {kwargs['nest']}]({_fmt_args(rest)})"
    return f"{cls.__name__}({_fmt_args(kwargs)})"


def run_plan(plan, src=GEMVER_SRC):
    # - Upstream's pipeline loop, one step at a time: (tree, [(label, status), ...])
    tree = ast.parse(textwrap.dedent(src))
    steps = []
    with contextlib.redirect_stdout(io.StringIO()):       # LoopParallelism prints every DDG edge
        for cls, kwargs in plan:
            t = cls()
            if not t.check_legality(tree, **kwargs):
                steps.append((step_label(cls, kwargs), "ILLEGAL"))
                continue
            before = ast.dump(tree)
            tree = t.apply(tree, **kwargs)
            steps.append((step_label(cls, kwargs), "APPLIED" if ast.dump(tree) != before
                          else "APPLIED (no change)"))
    ast.fix_missing_locations(tree)
    # - Same result as upstream's TransformationPipeline (guards against drifting from it)
    ref_tree, _ = transform(src, FixedScheduler(plan))
    assert ast.unparse(ref_tree) == ast.unparse(tree), "step loop differs from TransformationPipeline"
    return tree, steps


def _loop_text(loop):
    # - "ij" for a perfect nest; "i[4xj]" when an unrolled body holds 4 copies of the j loop
    par = isinstance(loop.iter, ast.Call) and getattr(loop.iter.func, "id", "") == "prange"
    text = loop.target.id + ("*" if par else "")
    inner = [s for s in loop.body if isinstance(s, ast.For)]
    if len(loop.body) == 1 and inner:
        return text + _loop_text(inner[0])
    if len(inner) > 1:
        parts = [_loop_text(s) for s in inner]
        same = all(p == parts[0] for p in parts)
        return text + (f"[{len(parts)}x{parts[0]}]" if same else "[" + ",".join(parts) + "]")
    return text


def loop_orders(tree):
    # - e.g. "ij ji i ij"; a prange loop is marked with "*" (i* = parallel i)
    from swiftpack.smart import function_def, top_level_nests
    return " ".join(_loop_text(nest) for nest in top_level_nests(function_def(tree)))


def steps_text(steps):
    short = {"APPLIED": "ok", "APPLIED (no change)": "no change", "ILLEGAL": "ILLEGAL"}
    return "; ".join(f"{label} {short[status]}" for label, status in steps) or "(none)"


# ---------------------------------------------------------
# Child processes: correctness (bounds checked) and timing
# ---------------------------------------------------------
def run_child(job, boundscheck, threads=None, timeout=900):
    # - Returns {"checks": {n: (status, detail)}, "time_s": ..., "status": ...}
    env = dict(os.environ)
    env.pop("NUMBA_BOUNDSCHECK", None)
    if boundscheck:
        env["NUMBA_BOUNDSCHECK"] = "1"
    if threads:
        env["NUMBA_NUM_THREADS"] = str(threads)
    cmd = [sys.executable, os.path.abspath(__file__), "--child"]   # list: the path has spaces
    try:
        p = subprocess.run(cmd, input=json.dumps(job), capture_output=True, text=True, env=env,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"checks": {}, "status": "TIMEOUT", "detail": f"over {timeout} s"}
    out = {"checks": {}, "status": None, "detail": ""}
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            msg = json.loads(line)
            if "n" in msg:
                out["checks"][msg["n"]] = (msg["status"], msg.get("detail", ""))
            else:
                out.update(msg)
    if p.returncode != 0:
        err = (p.stderr.strip().splitlines() or [""])[-1]
        out["status"] = "CRASH"
        out["detail"] = (f"signal {-p.returncode}" if p.returncode < 0 else f"exit {p.returncode}") + \
                        (f": {err[:120]}" if err else "")
    return out


def gemver_case(n):
    # - (call arguments, outputs to compare, expected outputs)
    inputs = bench.initialize_gemver(n)
    expected = bench.gemver_numpy_reference(ALPHA, BETA, *inputs)
    A0, u1, v1, u2, v2, w0, x0, y, z = inputs
    A, x, w = A0.copy(), x0.copy(), w0.copy()
    return (ALPHA, BETA, A, u1, v1, u2, v2, w, x, y, z), (A, x, w), expected


def matmul_case(n, seed=0):
    # - C_out += A_in @ B_in
    r = np.random.default_rng(seed)
    A, B, C0 = r.random((n, n)), r.random((n, n)), r.random((n, n))
    C = C0.copy()
    return (A, B, C), (C,), (C0 + A @ B,)


def time_matmul(fn, n, min_time=0.3):
    # - Same rule as check_and_time_warm: median of >= 9 calls and >= min_time seconds;
    #   returns (median, correct, fastest call)
    args, outs, expected = matmul_case(n)
    fn(*args)
    correct = np.allclose(outs[0], expected[0], rtol=1e-5, atol=1e-5)
    times = []
    while len(times) < 9 or (sum(times) < min_time and len(times) < 200):
        start = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - start)
    return float(np.median(times)), correct, float(min(times))


def timed_until_quiet(measure):
    # - measure() -> (median, correct, fastest). On a busy machine a parallel call can wait a whole
    #   scheduler time slice for one preempted thread (0.15 ms -> 15 ms), and the median jumps.
    # - Re-time while median > NOISY_RATIO x fastest; keep the quietest attempt, flag if none was quiet.
    best = None
    for _ in range(TIME_ATTEMPTS):
        med, ok, fast = measure()
        if best is None or med < best[0]:
            best = (med, ok, fast)
        if med <= NOISY_RATIO * fast:
            return med, ok, False
    return best[0], best[1], True


def flop_count(kernel, n):
    return 2 * n ** 3 if kernel == "matmul" else bench.gemver_flop_count(n)


def child_main():
    # - Child side. stdin: {"source", "flags", "kernel", "check": [N...], "time_n": N or null}
    from numba.core.errors import NumbaError
    job = json.loads(sys.stdin.read())
    tree = ast.parse(job["source"])
    scope, local = {"np": np, "prange": prange}, {}
    exec(compile(tree, "<gemver_automation>", "exec"), scope, local)
    fn = njit(**job["flags"])(local[tree.body[0].name])
    kernel = job.get("kernel", "gemver")
    case = matmul_case if kernel == "matmul" else gemver_case

    def emit(**msg):
        print(json.dumps(msg), flush=True)

    broken = None
    for n in job.get("check", []):
        if broken:
            emit(n=n, status="COMPILE-ERROR", detail=broken)
            continue
        args, outs, expected = case(n)
        try:
            fn(*args)
        except NumbaError as e:
            broken = str(e).strip().splitlines()[-1][:160] if str(e).strip() else type(e).__name__
            emit(n=n, status="COMPILE-ERROR", detail=broken)
            continue
        except Exception as e:                 # IndexError (serial) / SystemError (prange)
            emit(n=n, status="OOB", detail=f"{type(e).__name__}: {str(e).splitlines()[0][:100] if str(e) else ''}")
            continue
        ok = all(np.allclose(g, e, rtol=1e-5, atol=1e-5) for g, e in zip(outs, expected))
        emit(n=n, status="PASS" if ok else "WRONG")
    n = job.get("time_n")
    if n and kernel == "matmul":
        elapsed, correct, noisy = timed_until_quiet(lambda: time_matmul(fn, n))
        emit(time_s=elapsed, correct=bool(correct), noisy=noisy)
    elif n:
        inputs = bench.initialize_gemver(n)
        expected = bench.gemver_numpy_reference(ALPHA, BETA, *inputs)
        elapsed, correct, noisy = timed_until_quiet(
            lambda: bench.check_and_time_warm(fn, inputs, expected, stats=True))
        emit(time_s=elapsed, correct=bool(correct), noisy=noisy)


SEVERITY = ("CRASH", "TIMEOUT", "COMPILE-ERROR", "OOB", "WRONG", "PASS")


def overall(checks, ns):
    # - The worst outcome over the checked sizes (missing = the child died before it)
    found = [checks.get(n, ("CRASH", ""))[0] for n in ns]
    return min(found, key=SEVERITY.index)


class Runner:
    """Checks and times programs; each distinct source text runs once."""

    def __init__(self, n_time, jobs, kernel="gemver"):
        self.n_time, self.jobs, self.kernel = n_time, jobs, kernel
        self.ns = sorted(set(CHECK_NS) | {n_time})
        self.results = {}           # (source, flags) -> dict

    def check_all(self, programs):
        # - programs: [(source, flags)]; bounds-checked children in parallel (2 threads each)
        todo = [p for p in dict.fromkeys(programs) if p not in self.results]

        def one(p):
            src, flags = p
            r = run_child({"source": src, "flags": dict(flags), "check": self.ns, "kernel": self.kernel},
                          boundscheck=True, threads=2)
            if r.get("status") in ("CRASH", "TIMEOUT"):
                for n in self.ns:
                    r["checks"].setdefault(n, (r["status"], r.get("detail", "")))
            return p, r
        done = 0
        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            for p, r in pool.map(one, todo):
                self.results[p] = {"checks": r["checks"], "time_s": None, "noisy": False}
                done += 1
                print(f"  checked {done}/{len(todo)}: {overall(r['checks'], self.ns)}", end="\r", flush=True)
        if todo:
            print()

    def time_all(self, programs, require_all=False):
        # - One timing child at a time (no other load), only if PASS at the timing N
        # - require_all: only if PASS at every N (search mode ranks only those)
        def ok(p):
            if require_all:
                return overall(self.results[p]["checks"], self.ns) == "PASS"
            return self.results[p]["checks"].get(self.n_time, ("",))[0] == "PASS"
        todo = [p for p in dict.fromkeys(programs) if ok(p) and self.results[p]["time_s"] is None]
        for k, (src, flags) in enumerate(todo, 1):
            r = run_child({"source": src, "flags": dict(flags), "time_n": self.n_time, "kernel": self.kernel},
                          boundscheck=False)
            if r.get("time_s") is not None and r.get("correct"):
                self.results[(src, flags)]["time_s"] = r["time_s"]
                self.results[(src, flags)]["noisy"] = bool(r.get("noisy"))
            print(f"  timed {k}/{len(todo)}", end="\r", flush=True)
        if todo:
            print()

    def gflops(self, p):
        t = self.results[p]["time_s"]
        return flop_count(self.kernel, self.n_time) / t / 1e9 if t else None


def flags_key(flags):
    return tuple(sorted(flags.items()))


def time_reference(n, rows=(("1_numba_naive", bench.gemver_numba_1), ("3_fastmath_ij_ji_ij", bench.gemver_opt_flags_3))):
    # - Hand-written baselines timed in the parent, same session, for context
    inputs = bench.initialize_gemver(n)
    expected = bench.gemver_numpy_reference(ALPHA, BETA, *inputs)
    out = []
    for name, fn in rows:
        t, ok, noisy = timed_until_quiet(lambda: bench.check_and_time_warm(fn, inputs, expected, stats=True))
        out.append((name, bench.gemver_flop_count(n) / t / 1e9, t, ok, noisy))
    return out


def fmt_num(v, spec):
    return "-" if v is None else format(v, spec)


NOISY_NOTE = (f"(noisy) = every timing attempt had median > {NOISY_RATIO:g} x its fastest call: other "
              f"programs interrupted the threads. Close them and re-run before using that number.")


def noisy_note(flags):
    # - The legend only when a row is marked
    return [NOISY_NOTE] if any(flags) else []


def gf_text(g, noisy):
    # - GFLOP/s cell, marked when the timing was noisy
    return fmt_num(g, ".2f") + (" (noisy)" if noisy and g is not None else "")


def write_outputs(stem, md_text, header, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(stem + ".md", "w", encoding="utf-8") as fh:
        fh.write(md_text + "\n")
    with open(stem + ".csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"\nMarkdown written to {stem}.md, CSV to {stem}.csv")


def banner(title, n):
    print(f"\n{title} (N = {n})")
    print(f"CPU: {cpu_note()}")
    print(f"Correctness: NUMBA_BOUNDSCHECK=1, N = {', '.join(map(str, sorted(set(CHECK_NS) | {n})))}; "
          f"njit flags for upstream passes: {UPSTREAM_FLAGS} (@swiftpack's default)\n")


# ---------------------------------------------------------
# Mode "passes": each provided pass alone, plus the default scheduler
# ---------------------------------------------------------
def provided_pass_plans():
    return [
        ("none (PolyBench loops)", []),
        ("LocalValueNumbering", [(LocalValueNumbering, {"directive": "lvn"})]),
        ("LoopExchange (i, j)", [(LoopExchange, {"target_loops": ("i", "j")})]),
        ("LoopTiling i by 32", [(LoopTiling, {"target_loop": "i", "tile_size": 32})]),
        ("LoopTiling j by 32", [(LoopTiling, {"target_loop": "j", "tile_size": 32})]),
        ("LoopParallelism i", [(LoopParallelism, {"loop_var": "i"})]),
        ("LoopParallelism j", [(LoopParallelism, {"loop_var": "j"})]),
        ("LoopUnrolling i by 4", [(LoopUnrolling, {"loop_var": "i", "factor": 4})]),
        ("LoopUnrolling j by 4", [(LoopUnrolling, {"loop_var": "j", "factor": 4})]),
        ("Default scheduler", AutoTileAndParallelizeScheduler().schedule(None)),
    ]


def report_passes(n, jobs):
    banner("GEMVER through the provided swiftpack passes", n)
    flags = flags_key(UPSTREAM_FLAGS)
    entries = []
    for name, plan in provided_pass_plans():
        tree, steps = run_plan(plan)
        entries.append((name, steps, loop_orders(tree), (ast.unparse(tree), flags)))
    runner = Runner(n, jobs)
    runner.check_all([e[3] for e in entries])
    runner.time_all([e[3] for e in entries])
    refs = time_reference(n)

    head = ("Schedule", "Steps", "Loop orders", "N=129", "N=512", f"GFLOP/s (N={n})", "Time (ms)")
    md = ["| " + " | ".join(head) + " |", "| " + " | ".join([":---"] * len(head)) + " |"]
    csv_rows = []
    for name, steps, orders, prog in entries:
        checks = runner.results[prog]["checks"]
        cell = lambda k: checks.get(k, ("-", ""))[0]
        t = runner.results[prog]["time_s"]
        g = runner.gflops(prog)
        md.append(f"| {name} | {steps_text(steps)} | `{orders}` | {cell(129)} | {cell(512)} | "
                  f"{gf_text(g, runner.results[prog]['noisy'])} | {fmt_num(t and t * 1e3, '.3f')} |")
        csv_rows.append((n, name, steps_text(steps), orders, cell(129), cell(512), cell(n),
                         "" if g is None else g, "" if t is None else t,
                         " / ".join(f"{k}: {v[1]}" for k, v in checks.items() if v[1])))
    for name, g, t, ok, noisy in refs:
        md.append(f"| *{name} (hand-written, reference)* | - | - | - | - | {gf_text(g, noisy)} | {t * 1e3:.3f} |")
    details = [(name, k, v[1]) for name, _, _, prog in entries
               for k, v in runner.results[prog]["checks"].items() if v[1]]
    if details:
        md += ["", "Details:", ""] + [f"- {name}, N={k}: {d}" for name, k, d in details]
    # - The legend goes into the .md too, so the table reads on its own
    md += [""] + noisy_note([runner.results[e[3]]["noisy"] for e in entries] + [r[4] for r in refs]) + [
           "Loop orders: one entry per top-level nest (S1 S2 S3 S4); * = prange loop; "
           "i[4xj] = an i loop whose body holds 4 copies of the j loop.",
           f"GFLOP/s only where the bounds-checked run at N={n} passed."]
    md_text = "\n".join(md)
    print(md_text)
    write_outputs(os.path.join(RESULTS_DIR, f"automation_passes_N{n}"), md_text,
                  ("n", "schedule", "steps", "loop_orders", "n129", "n512", "n_time", "gflops", "time_s", "details"),
                  csv_rows)


# ---------------------------------------------------------
# Mode "search": every combination of the provided passes
# ---------------------------------------------------------
SEARCH_EXCHANGE = (None, ("i", "j"))
SEARCH_TILE = (None,) + tuple((v, s) for v in "ij" for s in (16, 32, 64))   # "none" has no size
SEARCH_UNROLL = (None, ("i", 4), ("j", 4))
SEARCH_PARALLEL = (None, "i", "j")
SEARCH_LVN = (False, True)


def search_space():
    # - 2 x 7 x 3 x 3 x 2 = 252 schedules; fixed order: LVN, exchange, tile, unroll, parallel
    for lvn, ex, tile, unroll, par in itertools.product(SEARCH_LVN, SEARCH_EXCHANGE, SEARCH_TILE,
                                                        SEARCH_UNROLL, SEARCH_PARALLEL):
        plan = []
        if lvn:
            plan.append((LocalValueNumbering, {"directive": "lvn"}))
        if ex:
            plan.append((LoopExchange, {"target_loops": ex}))
        if tile:
            plan.append((LoopTiling, {"target_loop": tile[0], "tile_size": tile[1]}))
        if unroll:
            plan.append((LoopUnrolling, {"loop_var": unroll[0], "factor": unroll[1]}))
        if par:
            plan.append((LoopParallelism, {"loop_var": par}))
        name = ", ".join(filter(None, ["LVN" if lvn else "", f"exchange {','.join(ex)}" if ex else "",
                                       f"tile {tile[0]}/{tile[1]}" if tile else "",
                                       f"unroll {unroll[0]}x{unroll[1]}" if unroll else "",
                                       f"parallel {par}" if par else ""])) or "nothing"
        yield name, plan


def report_search(n, jobs):
    banner("Combinatorial search over the provided swiftpack passes", n)
    flags = flags_key(UPSTREAM_FLAGS)
    start = time.perf_counter()
    entries = []
    for name, plan in search_space():
        tree, steps = run_plan(plan)
        entries.append((name, steps, loop_orders(tree), (ast.unparse(tree), flags)))
    programs = list(dict.fromkeys(e[3] for e in entries))
    print(f"{len(entries)} schedules -> {len(programs)} distinct programs (AST work: "
          f"{time.perf_counter() - start:.1f} s). Checking with {jobs} parallel children...")
    runner = Runner(n, jobs)
    runner.check_all(programs)
    print("Timing the programs that pass at every N, one at a time...")
    runner.time_all(programs, require_all=True)
    refs = time_reference(n)

    status_of = {p: overall(runner.results[p]["checks"], runner.ns) for p in programs}
    illegal = [e for e in entries if any(s == "ILLEGAL" for _, s in e[1])]
    noop = [e for e in entries if any(s == "APPLIED (no change)" for _, s in e[1])]
    step_stats = Counter()
    for _, steps, _, _ in entries:
        for label, s in steps:
            step_stats[(label.split("(")[0], s)] += 1

    lines = [f"Search space: exchange x {len(SEARCH_EXCHANGE)}, tile x {len(SEARCH_TILE)}, "
             f"unroll x {len(SEARCH_UNROLL)}, parallel x {len(SEARCH_PARALLEL)}, LVN x {len(SEARCH_LVN)} "
             f"= {len(entries)} schedules -> {len(programs)} distinct programs.", "",
             f"- Schedules with at least one ILLEGAL step: {len(illegal)}",
             f"- Schedules with a step that changed nothing: {len(noop)}", "",
             "| Outcome | Schedules | Programs |", "| :--- | :--- | :--- |"]
    by_sched = Counter(status_of[e[3]] for e in entries)
    by_prog = Counter(status_of.values())
    for s in reversed(SEVERITY):
        if by_sched[s] or by_prog[s]:
            lines.append(f"| {s} | {by_sched[s]} | {by_prog[s]} |")
    lines += ["", "| Pass | APPLIED | no change | ILLEGAL |", "| :--- | :--- | :--- | :--- |"]
    for pname in ("LocalValueNumbering", "LoopExchange", "LoopTiling", "LoopUnrolling", "LoopParallelism"):
        lines.append(f"| {pname} | {step_stats[(pname, 'APPLIED')]} | {step_stats[(pname, 'APPLIED (no change)')]} "
                     f"| {step_stats[(pname, 'ILLEGAL')]} |")

    # - Rank only programs that pass at every N: an unrolled program can pass at N=512 and still be OOB at N=129
    ranked = sorted((p for p in programs if status_of[p] == "PASS" and runner.gflops(p)),
                    key=runner.gflops, reverse=True)
    lines += ["", f"Fastest correct programs at N={n} (PASS at every N; each with its first schedule):", "",
              "| # | GFLOP/s | Time (ms) | Loop orders | Schedules | First schedule |",
              "| :--- | :--- | :--- | :--- | :--- | :--- |"]
    for k, p in enumerate(ranked[:10], 1):
        own = [e for e in entries if e[3] == p]
        lines.append(f"| {k} | {gf_text(runner.gflops(p), runner.results[p]['noisy'])} | "
                     f"{runner.results[p]['time_s'] * 1e3:.3f} | `{own[0][2]}` | "
                     f"{len(own)} | {own[0][0]} |")
    for name, g, t, ok, noisy in refs:
        lines.append(f"| ref | {gf_text(g, noisy)} | {t * 1e3:.3f} | | | *{name} (hand-written)* |")
    if ranked:
        best = ranked[0]
        first = next(e for e in entries if e[3] == best)
        lines += ["", f"Best `@swiftpack` with the provided passes: **{runner.gflops(best):.2f} GFLOP/s**, "
                      f"schedule \"{first[0]}\" ({steps_text(first[1])})."]
    lines += [""] + noisy_note([runner.results[p]["noisy"] for p in ranked[:10]] + [r[4] for r in refs])
    md_text = "\n".join(lines)
    print("\n" + md_text)
    print(f"\nSearch took {time.perf_counter() - start:.0f} s.")
    csv_rows = []
    for name, steps, orders, p in entries:
        g = runner.gflops(p)
        csv_rows.append((n, name, steps_text(steps), orders, programs.index(p), status_of[p],
                         "" if g is None else g, "" if runner.results[p]["time_s"] is None else runner.results[p]["time_s"]))
    write_outputs(os.path.join(RESULTS_DIR, f"automation_search_N{n}"), md_text,
                  ("n", "schedule", "steps", "loop_orders", "program", "outcome", "gflops", "time_s"), csv_rows)


# ---------------------------------------------------------
# Modes "smart" and "matmul": the SmartScheduler
# ---------------------------------------------------------
def smart_flags(tree):
    # - Rule 7 (what smart_compile does): fastmath always, parallel only if there is a prange
    return {"parallel": has_prange(tree), "fastmath": True}


def run_smart(src, **kw):
    # - The SmartScheduler through upstream's pipeline; every step must be APPLIED, because the
    #   plan's nest numbers are only right if nothing was skipped
    sched = SmartScheduler(verbose=False, **kw)
    tree, log = transform(src, sched)
    if len(log) != len(sched.plan) or not all("APPLIED" in line for line in log):
        raise SystemExit("SmartScheduler: a planned step was not APPLIED:\n" + "\n".join(log))
    return sched, tree, log


def plan_log_lines(title, sched, tree):
    plan = plan_text(sched.plan)
    return ([f"# {title}", "", "## Decisions (one line per rule, with the reason)", ""] + sched.decisions +
            ["", f"## Plan ({len(plan)} steps, all APPLIED by upstream's TransformationPipeline)", ""] +
            [f"{k}. {t}" for k, t in enumerate(plan, 1)] +
            ["", "## Transformed code", "", "```python", ast.unparse(tree), "```"])


def flags_text(flags):
    on = [k for k, v in sorted(dict(flags).items()) if v]
    return ", ".join(on) or "none"


def comparison(n, runner, rows, refs):
    # - rows: [(name, tree, (source, flags))]
    ns = runner.ns
    md = ["| Program | Loop orders | njit flags | " + " | ".join(f"N={k}" for k in ns) +
          f" | GFLOP/s (N={n}) | Time (ms) |",
          "| :--- | :--- | :--- | " + " | ".join(":---" for _ in ns) + " | :--- | :--- |"]
    csv_rows = []
    for name, tree, prog in rows:
        r = runner.results[prog]
        g = runner.gflops(prog)
        status = [r["checks"].get(k, ("-", ""))[0] for k in ns]
        md.append(f"| {name} | `{loop_orders(tree)}` | {flags_text(prog[1])} | " + " | ".join(status) +
                  f" | {gf_text(g, r['noisy'])} | {fmt_num(r['time_s'] and r['time_s'] * 1e3, '.3f')} |")
        csv_rows.append((n, name, loop_orders(tree), flags_text(prog[1]), *status,
                         "" if g is None else g, "" if r["time_s"] is None else r["time_s"]))
    for name, g, t, ok, noisy in refs:
        md.append(f"| *{name} (hand-written)* | | | " + " | ".join("" for _ in ns) +
                  f" | {gf_text(g, noisy)} | {t * 1e3:.3f} |")
    details = [f"- {name}, N={k}: {v[1]}" for name, _, prog in rows
               for k, v in runner.results[prog]["checks"].items() if v[1]]
    if details:
        md += ["", "Details:", ""] + details
    md += [""] + noisy_note([runner.results[prog]["noisy"] for _, _, prog in rows] + [r[4] for r in refs]) + [
           "Loop orders: one entry per top-level nest; * = prange loop. "
               f"GFLOP/s only where the bounds-checked run at N={n} passed."]
    return md, csv_rows


def report_smart(n, jobs):
    banner("SmartScheduler on GEMVER", n)
    sched, tree, log = run_smart(GEMVER_SRC)
    plan_md = plan_log_lines("SmartScheduler on GEMVER", sched, tree)
    print("\n".join(plan_md) + "\n")
    # - Comparison points: the ablation without fusion, the best provided-pass schedule from
    #   `search`, and upstream's default scheduler (with @swiftpack's flags)
    nf_sched, nf_tree, _ = run_smart(GEMVER_SRC, fuse=False)
    # - Ablation: the same plan without its prange step (S4 serial), to see what the parallel S4
    #   costs or gains; expected: the fused loop alone = Baseline 11
    serial_plan = [(cls, kw) for cls, kw in sched.plan
                   if not (cls is OnNest and kw.get("pass_cls") is LoopParallelism)]
    serial_tree, _ = run_plan(serial_plan)
    par_tree, _ = run_plan([(LoopParallelism, {"loop_var": "i"})])
    default_tree, _ = run_plan(AutoTileAndParallelizeScheduler().schedule(None))
    rows = [("SmartScheduler", tree, (ast.unparse(tree), flags_key(smart_flags(tree)))),
            ("SmartScheduler, no fusion (ablation)", nf_tree,
             (ast.unparse(nf_tree), flags_key(smart_flags(nf_tree)))),
            ("SmartScheduler, no prange (ablation)", serial_tree,
             (ast.unparse(serial_tree), flags_key(smart_flags(serial_tree)))),
            ("parallel i (best schedule of `search`)", par_tree, (ast.unparse(par_tree), flags_key(UPSTREAM_FLAGS))),
            ("Default scheduler (upstream)", default_tree,
             (ast.unparse(default_tree), flags_key(UPSTREAM_FLAGS)))]
    runner = Runner(n, jobs)
    print(f"Checking {len(rows)} programs with bounds checking...")
    runner.check_all([r[2] for r in rows])
    print("Timing...")
    runner.time_all([r[2] for r in rows])
    refs = time_reference(n, rows=(("1_numba_naive", bench.gemver_numba_1),
                                   ("3_fastmath_ij_ji_ij", bench.gemver_opt_flags_3),
                                   ("11_fused_fastmath", bench.gemver_fused_11),
                                   ("12_fused_parallel", bench.gemver_fused_parallel_12)))
    table, csv_rows = comparison(n, runner, rows, refs)
    print("\n".join(table))
    # - The plan log has no timings: it is the same on every machine, so it goes with the report
    os.makedirs(IMAGES_DIR, exist_ok=True)
    plan_path = os.path.join(IMAGES_DIR, "smart_plan_gemver.txt")
    with open(plan_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(plan_md + ["", "## Ablation: fuse=False", ""] + nf_sched.decisions) + "\n")
    print(f"\nPlan log written to {plan_path}")
    md = plan_md + ["", f"## Correctness and speed (N = {n}, {cpu_name()})", ""] + table
    write_outputs(os.path.join(RESULTS_DIR, f"automation_smart_N{n}"), "\n".join(md),
                  ("n", "program", "loop_orders", "flags", *[f"n{k}" for k in runner.ns], "gflops", "time_s"),
                  csv_rows)


def report_matmul(n, jobs):
    print(f"\nSmartScheduler vs upstream's default scheduler on matmul (N = {n})")
    print(f"CPU: {cpu_note()}")
    if n % 32:
        print(f"Note: N % 32 = {n % 32}: the default scheduler's LoopUnrolling j by 32 has no remainder loop, "
              f"so it is expected to be OOB at N = {n} (and is then not timed).")
    sched, tree, log = run_smart(MATMUL_SRC)
    plan_md = plan_log_lines("SmartScheduler on matmul (the professor's kernel, with B_in)", sched, tree)
    print("\n".join(plan_md) + "\n")
    none_tree, _ = run_plan([], MATMUL_SRC)
    default_tree, default_steps = run_plan(AutoTileAndParallelizeScheduler().schedule(None), MATMUL_SRC)
    print("Default scheduler steps: " + steps_text(default_steps) + "\n")
    rows = [("none (ijk)", none_tree, (ast.unparse(none_tree), flags_key(UPSTREAM_FLAGS))),
            ("Default scheduler (upstream)", default_tree,
             (ast.unparse(default_tree), flags_key(UPSTREAM_FLAGS))),
            ("SmartScheduler", tree, (ast.unparse(tree), flags_key(smart_flags(tree))))]
    runner = Runner(n, jobs, kernel="matmul")
    print(f"Checking {len(rows)} programs with bounds checking (N = {', '.join(map(str, runner.ns))})...")
    runner.check_all([r[2] for r in rows])
    print("Timing...")
    runner.time_all([r[2] for r in rows])
    table, csv_rows = comparison(n, runner, rows, [])
    print("\n".join(table))
    os.makedirs(IMAGES_DIR, exist_ok=True)
    plan_path = os.path.join(IMAGES_DIR, "smart_plan_matmul.txt")
    with open(plan_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(plan_md + ["", "## Upstream's default scheduler on the same kernel", "",
                                       steps_text(default_steps)]) + "\n")
    print(f"\nPlan log written to {plan_path}")
    md = plan_md + ["", f"## Correctness and speed (N = {n}, {cpu_name()})", ""] + table
    write_outputs(os.path.join(RESULTS_DIR, f"automation_matmul_N{n}"), "\n".join(md),
                  ("n", "program", "loop_orders", "flags", *[f"n{k}" for k in runner.ns], "gflops", "time_s"),
                  csv_rows)


# ---------------------------------------------------------
# Mode "eval": the report's summary table
# ---------------------------------------------------------
# - Best manual is computed: the fastest PASS Numba baseline, without 10 (NumPy), 18 (BLAS) and
#   20 (column-major A: a data-layout change, not a compiler transformation). 19 counts.
# - Every row is timed in this session: baselines in this process (warm, check_and_time_warm),
#   swiftpack programs in children (bounds-checked first, then timed).
# - Abs speedup = 0_python_naive time / time. Python 0 is read from the same session's
#   results/gemver_results_N<N>.csv (md mode): timing it again at N = 4096 takes minutes.
NOT_MANUAL = ("10_", "18_", "20_")


def time_baselines(n):
    # - (name, seconds, correct, noisy) for every baseline of the main table except Python 0
    inputs = bench.initialize_gemver(n)
    inputs_f = (np.asfortranarray(inputs[0]),) + tuple(inputs[1:])     # Baseline 20's layout
    expected = bench.gemver_numpy_reference(ALPHA, BETA, *inputs)
    out = []
    entries = bench.baseline_functions(bench.default_panel_width(n))
    for k, (name, fn, *extra) in enumerate(entries, 1):
        t, ok, noisy = timed_until_quiet(lambda: bench.check_and_time_warm(
            fn, inputs_f if name.startswith("20_") else inputs, expected, tuple(extra[0]) if extra else (),
            stats=True))
        out.append((name, t, bool(ok), noisy))
        print(f"  baseline {k}/{len(entries)}", end="\r", flush=True)
    print()
    return out


def python_time_from_csv(n):
    # - (seconds, path, modified time) or None
    path = os.path.join(RESULTS_DIR, f"gemver_results_N{n}.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["baseline"] == "0_python_naive":
                return float(row["time_s"]), path, time.strftime("%Y-%m-%d %H:%M",
                                                                 time.localtime(os.path.getmtime(path)))
    return None


def best_search_schedule(n):
    # - (name, plan, note): the fastest PASS schedule of this session's `search` CSV
    path = os.path.join(RESULTS_DIR, f"automation_search_N{n}.csv")
    plans = dict(search_space())
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["outcome"] == "PASS" and r["gflops"]]
        if rows:
            best = max(rows, key=lambda r: float(r["gflops"]))
            return best["schedule"], plans[best["schedule"]], f"from {path}"
    return "parallel i", plans["parallel i"], (f"{path} not found: using \"parallel i\", the best "
                                               f"schedule of the N = 512 search; run `{n} search` first")


def rank_in_random_search(n, gflops):
    # - The SmartScheduler's program is not one of the random search's programs (there, "parallel"
    #   applies to the whole program). Rank its GFLOP/s among them (same session: run
    #   `gemver_numba_bench.py <N> random --budget 1000` first) and give its two nearest points:
    #   S1+S2 fused, ij ji ij, fastmath, one panel, 1 row/step, serial or outer-parallel
    path = os.path.join(RESULTS_DIR, f"random_search_N{n}_all.csv")
    if not os.path.exists(path):
        return [f"Random search: {path} not found (run `python benchmarks/gemver_numba_bench.py {n} random "
                f"--budget 1000` in this session to rank the SmartScheduler among all its programs)."]
    with open(path, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["correct"] == "PASS"]
    speeds = sorted((float(r["gflops"]) for r in rows), reverse=True)
    rank = 1 + sum(g > gflops for g in speeds)
    lines = [f"Random search ({len(rows)} programs, {path}): the SmartScheduler's {gflops:.2f} GFLOP/s would rank "
             f"{rank} of {len(rows) + 1}, {100 * gflops / speeds[0]:.0f}% of the best program ({speeds[0]:.2f})."]
    fused = [r for r in rows if r["fusion"] == "S1+S2" and (r["s1_order"], r["s2_order"], r["s4_order"]) ==
             ("ij", "ji", "ij") and r["fastmath"] == "True" and r["panel_width"] == str(n)
             and r["rows_per_step"] in ("1", "")]
    serial = [r for r in fused if r["parallel"] == "none"]
    outer = sorted((r for r in fused if r["parallel"] == "outer"), key=lambda r: -int(r["threads"] or 0))
    for label, pick in (("same loop, serial", serial[:1]), ("same loop, parallel outer (Baseline 12's loop), "
                                                           "most threads", outer[:1])):
        if pick:
            r = pick[0]
            lines.append(f"  nearest point: {label}" + (f" ({r['threads']} threads)" if r["threads"] else "") +
                         f": {float(r['gflops']):.2f} GFLOP/s")
    return lines


def passes_over_A(tree):
    # - Same rule as gemver_passes_over_A: a top-level nest that writes A reads and writes it
    #   (2 passes), one that only reads it is 1 pass (unfused 4, S1 + S2 fused 3)
    from swiftpack.smart import analyze, function_def, top_level_nests
    total = 0
    for nest in top_level_nests(function_def(tree)):
        acc = [a for a in analyze(nest).accesses if a.array == "A"]
        total += 2 if any(a.write for a in acc) else 1 if acc else 0
    return total


def report_eval(n, jobs):
    banner("Evaluation: manual baselines vs @swiftpack vs libraries", n)
    py = python_time_from_csv(n)
    print("0_python_naive: " + (f"{py[0]:.3f} s from {py[1]} (written {py[2]}; must be this session's "
                                 f"`{n} md` run)" if py else
                                 f"results/gemver_results_N{n}.csv not found: no Abs speedup "
                                 f"(run `python benchmarks/gemver_numba_bench.py {n} md` first)"))
    search_name, search_plan, search_note = best_search_schedule(n)
    print(f"Best provided-pass schedule: \"{search_name}\" ({search_note})\n")

    print("Timing the baselines (this process)...")
    base = time_baselines(n)
    flops = bench.gemver_flop_count(n)
    manual = [b for b in base if b[2] and not b[0].startswith(NOT_MANUAL)]
    best_manual = min(manual, key=lambda b: b[1])
    by_name = {b[0]: b for b in base}
    colmajor = min((b for b in base if b[0].startswith("20_") and b[2]), key=lambda b: b[1], default=None)

    sched, smart_tree, _ = run_smart(GEMVER_SRC)
    default_tree, _ = run_plan(AutoTileAndParallelizeScheduler().schedule(None))
    search_tree, search_steps = run_plan(search_plan)
    sp_rows = [("`@swiftpack` default scheduler", default_tree,
                (ast.unparse(default_tree), flags_key(UPSTREAM_FLAGS))),
               (f"`@swiftpack` best provided-pass schedule (\"{search_name}\")", search_tree,
                (ast.unparse(search_tree), flags_key(UPSTREAM_FLAGS))),
               ("`@swiftpack` SmartScheduler", smart_tree,
                (ast.unparse(smart_tree), flags_key(smart_flags(smart_tree))))]
    runner = Runner(n, jobs)
    print("Checking the swiftpack programs with bounds checking...")
    runner.check_all([r[2] for r in sp_rows])
    print("Timing them...")
    runner.time_all([r[2] for r in sp_rows])

    def row(name, t, passes, correct, noisy=False):
        g = flops / t / 1e9 if t else None
        speed = py[0] / t if (py and t) else None
        return (name, g, t, speed, passes, correct, noisy)

    pw = bench.default_panel_width(n)
    rows = [row(f"Best manual: {best_manual[0]}", best_manual[1],
                bench.gemver_passes_over_A(best_manual[0], n, pw), "PASS", best_manual[3])]
    for name, tree, prog in sp_rows:
        r = runner.results[prog]
        status = overall(r["checks"], runner.ns)
        bad = [f"{v[0]} at N={k}" for k, v in sorted(r["checks"].items()) if v[0] != "PASS"]
        rows.append(row(name, r["time_s"], passes_over_A(tree), "PASS" if status == "PASS" else
                        "no: " + ", ".join(bad), r["noisy"]))
    for lib in ("18_blas", "10_numpy"):
        b = by_name[lib]
        rows.append(row(f"Library: {lib}", b[1], bench.gemver_passes_over_A(lib, n, pw),
                        "PASS" if b[2] else "FAIL", b[3]))
    if colmajor:
        rows.append(row(f"*Footnote: {colmajor[0]} (changes the data layout, not a compiler transformation)*",
                        colmajor[1], bench.gemver_passes_over_A(colmajor[0], n, pw), "PASS", colmajor[3]))

    md = ["| Implementation | GFLOP/s | Time (ms) | Abs speedup | Passes over A | Correct |",
          "| :--- | :--- | :--- | :--- | :--- | :--- |"]
    for name, g, t, speed, passes, correct, noisy in rows:
        md.append(f"| {name} | {gf_text(g, noisy)} | {fmt_num(t and t * 1e3, '.3f')} | "
                  f"{fmt_num(speed, '.1f')} | {passes} | {correct} |")
    smart_t = runner.results[sp_rows[2][2]]["time_s"]
    notes = ["", f"N = {n}, {cpu_name()}, Numba threads: {bench.get_num_threads()}.",
             f"Best manual = fastest of {len(manual)} PASS Numba baselines (not 10, 18, 20); "
             f"runner-up: " + ", ".join(f"{b[0]} {flops / b[1] / 1e9:.2f}"
                                       for b in sorted(manual, key=lambda b: b[1])[1:3]) + " GFLOP/s.",
             f"Best provided-pass schedule: \"{search_name}\" ({steps_text(search_steps)}; {search_note})."]
    if smart_t:
        notes.append(f"SmartScheduler: {100 * best_manual[1] / smart_t:.0f}% of the best manual speed, "
                     f"{by_name['18_blas'][1] / smart_t:.2f}x 18_blas.")
        notes += rank_in_random_search(n, flops / smart_t / 1e9)
    if py:
        notes.append(f"Abs speedup vs 0_python_naive ({py[0]:.3f} s, from {py[1]}, written {py[2]}).")
    else:
        notes.append("Abs speedup: no 0_python_naive time (run md mode at this N first).")
    noisy_rows = [b[0] for b in base if b[3]]
    if noisy_rows or any(r[6] for r in rows):
        notes.append(NOISY_NOTE + (f" Noisy baselines: {', '.join(noisy_rows)}." if noisy_rows else ""))
    md += notes
    md_text = "\n".join(md)
    print("\n" + md_text)
    csv_rows = [(n, name, "" if g is None else g, "" if t is None else t, "" if s_ is None else s_, p, c, noisy)
                for name, g, t, s_, p, c, noisy in rows]
    csv_rows += [(n, f"baseline {b[0]}", flops / b[1] / 1e9, b[1], py[0] / b[1] if py else "",
                  bench.gemver_passes_over_A(b[0], n, pw), "PASS" if b[2] else "FAIL", b[3]) for b in base]
    write_outputs(os.path.join(RESULTS_DIR, f"automation_eval_N{n}"), md_text,
                  ("n", "implementation", "gflops", "time_s", "abs_speedup", "passes_over_A", "correct", "noisy"),
                  csv_rows)


# ---------------------------------------------------------
# Mode "graphs": figures for the report (doc/benchmarks/gemver_images/)
# ---------------------------------------------------------
RELATION_TEXT = {
    "elementwise": "same element, same iteration",
    "transposed": "{s_text} vs {t_text}:\nsame element after interchanging S{dst} (fusable)",
    "needs all": "S{dst} reads all of {array}:\nblocks fusion",
}


def report_graphs():
    import graphviz
    from swiftpack import ast_to_cfg_dict, generate_ddg, render_cfg_from_dict, visualize_ddg
    from swiftpack.smart import analyze, function_def, stage_graph, top_level_nests
    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tree = ast.parse(textwrap.dedent(GEMVER_SRC))

    # - 1. Upstream DDG (swiftpack.ddg): misses S1 -> S2 and S3 -> S4
    path = os.path.join(IMAGES_DIR, "gemver_ddg_upstream.png")
    ddg = generate_ddg(tree)
    with contextlib.redirect_stdout(io.StringIO()):
        visualize_ddg(ddg, path)
    print(f"Upstream DDG ({ddg.number_of_nodes()} statements): {path}")
    for u, v, d in ddg.edges(data=True):
        print(f"  {u}->{v} {d['dep_type']} {d['variable']} dist={d['distance_vector']}")

    # - 2. Our stage-level dependence graph (swiftpack.smart.deps)
    func = function_def(tree)
    nests = top_level_nests(func)
    infos = [analyze(nest) for nest in nests]
    g = graphviz.Digraph("gemver_ddg", format="png")
    g.attr(rankdir="TB", fontname="Helvetica", dpi="200")
    g.attr("node", shape="box", style="rounded", fontname="Helvetica", fontsize="11")
    g.attr("edge", fontname="Helvetica", fontsize="9")
    for k, nest in enumerate(nests):
        loops = " ".join(f"for {v}:" for v in infos[k].loop_vars)
        stmt = ast.unparse(nest).splitlines()[-1].strip()
        g.node(f"S{k + 1}", f"{STAGES[k]}\n{loops}\n{stmt}")
    print("Stage-level dependence graph (ours):")
    for e in stage_graph(func):
        src, dst = f"S{e['src'] + 1}", f"S{e['dst'] + 1}"
        if "carried_by" in e:
            label = f"{e['array']}: sum carried by {e['carried_by']}\n({e['carried_by']} can't be parallel)"
            g.edge(src, dst, label=label, color="gray40")
        else:
            s_acc = next(a for a in infos[e["src"]].accesses if a.array == e["array"] and a.write)
            t_acc = next((a for a in infos[e["dst"]].accesses if a.array == e["array"] and not a.write),
                         next(a for a in infos[e["dst"]].accesses if a.array == e["array"]))
            how = RELATION_TEXT[e["relation"]].format(s_text=s_acc.text, t_text=t_acc.text,
                                                      dst=e["dst"] + 1, array=e["array"])
            color = {"elementwise": "black", "transposed": "blue", "needs all": "red"}[e["relation"]]
            g.edge(src, dst, label=f"{e['array']} ({'/'.join(e['kinds'])})\n{how}", color=color)
        print(f"  {src} -> {dst}: {e}")
    out = g.render(filename="gemver_ddg", directory=IMAGES_DIR, cleanup=True)
    print(f"  written to {out}")

    # - 3. CFG (swiftpack.cfg). render_cfg_from_dict writes .dot/.pdf: keep those in results/
    cfg = ast_to_cfg_dict(textwrap.dedent(GEMVER_SRC))
    with contextlib.redirect_stdout(io.StringIO()):
        dot = render_cfg_from_dict(cfg, output_filename=os.path.join(RESULTS_DIR, "gemver_cfg"))
    dot.attr(dpi="200")
    out = dot.render(filename="gemver_cfg", directory=IMAGES_DIR, format="png", cleanup=True)
    print(f"CFG ({len(cfg)} basic blocks): {out}")


# ---------------------------------------------------------
# Mode "ir": LLVM IR vs assembly for the S4 loop
# ---------------------------------------------------------
IR_PATTERNS = {
    "fmul fast <4 x double>": r"fmul fast <4 x double>",
    "fadd fast <4 x double>": r"fadd fast <4 x double>",
    "@llvm.fma.v4f64": r"@llvm\.fma\.v4f64",
    "scalar fadd double": r"= fadd (?:[a-z]+ )*double ",
}
ASM_PATTERNS = {
    "vfmadd...pd ymm (vector FMA)": r"vfn?madd\w*pd\s.*ymm",
    "vmulpd / vaddpd ymm": r"v(?:mul|add)pd\s.*ymm",
    "vaddsd / vfmadd...sd (scalar)": r"\b(?:vaddsd|vfn?madd\w*sd)\b",
}


def _block(lines, hit, is_label):
    # - The basic block around line `hit`: from its label to the next label, or (assembly)
    #   to the jump back to its own label, whichever comes first
    start = hit
    while start > 0 and not is_label(lines[start]):
        start -= 1
    name = lines[start].split(":")[0].strip()
    end = start + 1
    while end < len(lines) and not is_label(lines[end]):
        end += 1
        if re.search(rf"\bj\w*\s+{re.escape(name)}\b", lines[end - 1]):
            break
    return lines[start:end]


# - Lines that show the math: accumulators (phi), multiply/add, fma calls, stores; loads are left out
IR_KEEP = re.compile(r"^\S.*:|\bphi\b|\bfmul\b|\bfadd\b|\bcall\b|\bstore\b|\bbr\b")


def _ir_excerpt(block, limit=20):
    # - Keep the lines that show the computation; "..." marks skipped address arithmetic
    out, skipped, kept = [], False, 0
    for line in block:
        if IR_KEEP.search(line):
            if skipped:
                out.append("  ...")
            out.append(line)
            skipped, kept = False, kept + 1
        else:
            skipped = True
        if kept >= limit:
            out.append("  ...")
            break
    return out


def _asm_excerpt(block, head=12, tail=3):
    # - A long (unrolled) loop: its first lines and the jump back
    return block if len(block) <= head + tail + 1 else block[:head] + ["\t..."] + block[-tail:]


def report_ir(n):
    print(f"\nLLVM IR vs assembly for the S4 loop (w[i] += alpha * A[i, j] * x[j], ij order), N = {n}")
    print(f"CPU: {cpu_name()}\n")
    inputs = bench.initialize_gemver(n)
    A, w, x = inputs[0], inputs[5], inputs[6]
    ir_label = lambda l: re.match(r"^[\w.\-]+:", l) is not None
    asm_label = lambda l: re.match(r"^\.?LBB\w*:|^\.L\w+:", l) is not None
    excerpt = [f"# S4 loop of GEMVER (w[i] = w[i] + alpha * A[i, j] * x[j]), compiled by Numba "
               f"on {cpu_name()}.", "# Generated by: python benchmarks/gemver_automation.py <N> ir", ""]
    for label, fastmath, base in (("fastmath=True (Baseline 3's S4)", True, "3_fastmath_ij_ji_ij"),
                                  ("fastmath=False (Baseline 1's S4)", False, "1_numba_naive")):
        fn = bench.rejit(bench._stage4_ij, fastmath=fastmath)
        fn(ALPHA, A.copy(), w.copy(), x)
        ir = "\n".join(fn.inspect_llvm().values()).splitlines()
        asm = "\n".join(fn.inspect_asm().values()).splitlines()
        ir_counts = {k: sum(1 for l in ir if re.search(p, l)) for k, p in IR_PATTERNS.items()}
        asm_counts = {k: sum(1 for l in asm if re.search(p, l)) for k, p in ASM_PATTERNS.items()}
        print(f"{label}:")
        for k, v in {**ir_counts, **asm_counts}.items():
            print(f"  {k:<32} {v}")
        vec_ir = ir_counts["fmul fast <4 x double>"] and ir_counts["fadd fast <4 x double>"]
        if vec_ir and not ir_counts["@llvm.fma.v4f64"] and asm_counts["vfmadd...pd ymm (vector FMA)"]:
            verdict = ("IR: separate fmul fast / fadd fast on <4 x double> (no fma intrinsic); "
                       "asm: vfmadd...pd ymm -> the backend fused them (fastmath allows contraction).")
        elif ir_counts["@llvm.fma.v4f64"]:
            verdict = "IR already has @llvm.fma.v4f64."
        elif not vec_ir and ir_counts["scalar fadd double"]:
            verdict = ("IR: scalar fadd double chain (no <4 x double>): without fastmath LLVM may not "
                       "reorder the sum, so it cannot use SIMD.")
        else:
            verdict = "Mixed; see the excerpt."
        ir_hit = next((k for k, l in enumerate(ir) if re.search(r"fmul fast <4 x double>", l)), None) \
            if vec_ir else next((k for k, l in enumerate(ir) if re.search(IR_PATTERNS["scalar fadd double"], l)), None)
        asm_pat = ASM_PATTERNS["vfmadd...pd ymm (vector FMA)"] if vec_ir else ASM_PATTERNS["vaddsd / vfmadd...sd (scalar)"]
        asm_hit = next((k for k, l in enumerate(asm) if re.search(asm_pat, l)), None)
        ir_block = _block(ir, ir_hit, ir_label) if ir_hit is not None else []
        if any(re.search(r"\bstore double\b", l) for l in ir_block):
            verdict += " The sum w[i] is stored on every iteration (the store stays inside the loop)."
        elif ir_block:
            verdict += " The sum stays in registers inside the loop; w[i] is stored after it."
        print(f"  -> {verdict}\n")
        excerpt += [f"## {label} [{base}]", f"# {verdict}", "", "### LLVM IR (inner loop block)"]
        excerpt += _ir_excerpt(ir_block) if ir_block else ["(not found)"]
        excerpt += ["", "### Assembly (inner loop block)"]
        excerpt += _asm_excerpt(_block(asm, asm_hit, asm_label)) if asm_hit is not None else ["(not found)"]
        excerpt.append("")
    os.makedirs(IMAGES_DIR, exist_ok=True)
    path = os.path.join(IMAGES_DIR, "gemver_ir_excerpt.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(excerpt))
    print(f"Excerpt written to {path}")


# ---------------------------------------------------------
# Command line
# ---------------------------------------------------------
MODES = ("passes", "search", "graphs", "ir", "smart", "matmul", "eval")


def parse_args(argv):
    n, modes, jobs = bench.DEFAULT_N, [], max(1, min(8, (os.cpu_count() or 2) // 2))
    args = list(argv)
    while args:
        arg = args.pop(0)
        if arg.startswith("--jobs"):
            value = arg.split("=", 1)[1] if "=" in arg else (args.pop(0) if args else "")
            jobs = int(value) if value.isdigit() and int(value) > 0 else jobs
        elif arg in MODES:
            modes.append(arg)
        elif arg.isdigit() and int(arg) > 0:
            n = int(arg)
        else:
            print(f"Ignoring unknown argument '{arg}'. Expected N, --jobs K, or one of: {', '.join(MODES)}.")
    return n, modes, jobs


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child_main()
        sys.exit(0)
    N_input, modes, jobs = parse_args(sys.argv[1:])
    if sys.platform == "win32":
        # - No "python.exe has stopped working" dialog when a child crashes: it would block the
        #   run until the timeout. Children inherit this error mode. (0x8003 = no error boxes)
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x8003)
    if not modes:
        print(f"Usage: python {os.path.basename(__file__)} [N] <mode> [--jobs K]\n"
              f"Modes: {', '.join(MODES)}  (default N = {bench.DEFAULT_N})")
        sys.exit(1)
    for mode in modes:
        if mode == "passes":
            report_passes(N_input, jobs)
        elif mode == "search":
            report_search(N_input, jobs)
        elif mode == "graphs":
            report_graphs()
        elif mode == "ir":
            report_ir(N_input)
        elif mode == "smart":
            report_smart(N_input, jobs)
        elif mode == "matmul":
            report_matmul(N_input, jobs)
        elif mode == "eval":
            report_eval(N_input, jobs)
