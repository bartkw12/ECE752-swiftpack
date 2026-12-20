"""SmartScheduler: a swiftpack Scheduler that looks at the code before choosing passes.

- Upstream's AutoTileAndParallelizeScheduler returns the same fixed list for every kernel.
  This one reads the loop nests (smart/deps.py) and decides, nest by nest:
    1. loop order: the loop in the last subscript of the 2-D arrays goes innermost
       (row-major: stride-1 accesses, the inner loop can be vectorized)
    2. fusion: adjacent nests that walk a shared array in the same order (one pass over it)
    3. parallelism: the outermost loop that carries no dependence gets a prange
    4. tiling: reuse is detected and logged, but not tiled (LoopTiling only strip-mines)
    5. no AST unrolling (LLVM already unrolls and vectorizes the stride-1 inner loop)
    6. LocalValueNumbering last, so the loop analysis sees clean code
- It plans on a copy of the tree and applies each step as it goes, so later decisions see the
  updated code (nest numbers change after a fusion). Every step is checked with our analysis
  AND the pass's own check_legality, so upstream's pipeline (which re-checks) applies all of them.
- njit flags are not part of a plan: smart_compile sets parallel=True only if a prange exists.
"""
import ast
import contextlib
import copy
import io
import itertools

from swiftpack.lvn import LocalValueNumbering
from swiftpack.loop_exchange import LoopExchange
from swiftpack.loop_parallelism import LoopParallelism
from swiftpack.scheduler import Scheduler
from swiftpack.smart.deps import analyze, can_interchange, carried_by, carried_loops, dependences, swap_sequence
from swiftpack.smart.loop_fusion import LoopFusion, fusion_verdict
from swiftpack.smart.nest import OnNest, function_def, loop_chain, loop_vars, top_level_nests

STRIDE1_2D = 10     # score of one stride-1 access to a 2-D (or larger) array
STRIDE1_1D = 1      # vectors count much less: they are small and stay in cache


def _quiet(fn):
    # - Upstream's LoopParallelism.check_legality prints every DDG edge
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


def _unique(accesses):
    # - One entry per distinct access text (x[i] read and written counts once)
    seen = {}
    for a in accesses:
        seen.setdefault(a.text, a)
    return list(seen.values())


def stride1_score(info, order):
    """Accesses whose last subscript is the innermost loop of `order` (2-D counts 10, 1-D 1)."""
    inner = order[-1]
    score, hits = 0, []
    for a in _unique(info.accesses):
        last = a.dims[-1] if a.dims else None
        if last and last[0] == "loop" and last[1] == inner:
            score += STRIDE1_2D if len(a.dims) >= 2 else STRIDE1_1D
            if len(a.dims) >= 2:
                hits.append(a.text)
    return score, hits


def carried_in_order(nest, info, order):
    """Loops that carry a dependence once the nest is reordered to `order` (legal orders only)."""
    names = loop_vars(loop_chain(nest))
    if list(order) == names:
        return carried_loops(nest)
    out = set()
    for loops, e, _ in dependences(info):
        permuted = [(v, e[list(loops).index(v)]) for v in order if v in loops]
        first = next(((v, c) for v, c in permuted if c != "="), None)
        if first and first[1] == "<":
            out.add(first[0])
    return out


def reuse_of(info, chain_vars):
    """[(access text, loop vars it is reused across)] for arrays with 2 or more dimensions."""
    out = []
    for a in _unique(info.accesses):
        if len(a.dims) < 2:
            continue
        used = {d[1] for d in a.dims if d[0] == "loop"}
        across = [v for v in chain_vars if v not in used]
        if across:
            out.append((a.text, across))
    return out


def plan_text(plan):
    """One short line per step, e.g. 'LoopExchange on nest 1 (i, j)'."""
    lines = []
    for cls, kw in plan:
        if cls is OnNest:
            rest = {k: v for k, v in kw.items() if k not in ("pass_cls", "nest")}
            lines.append(f"{kw['pass_cls'].__name__} on nest {kw['nest']} {_args(rest)}")
        elif cls is LoopFusion:
            lines.append(f"LoopFusion of nests {kw['nests'][0]} + {kw['nests'][1]} at depth {kw['depth']}")
        else:
            lines.append(f"{cls.__name__}")
    return lines


def _args(kw):
    vals = [", ".join(v) if isinstance(v, tuple) else str(v) for v in kw.values()]
    return f"({'; '.join(vals)})" if vals else ""


class SmartScheduler(Scheduler):
    """Chooses loop order, fusion and parallel loops from the code (see the module notes).

    After schedule(): .plan is the plan, .decisions the "[Smart] ..." reason lines,
    .planned the tree the plan produces (for tests and the report).
    """

    def __init__(self, verbose=True, lvn=True, fuse=True):
        # - fuse=False: an ablation for the report (fusion makes the fused nest serial)
        self.verbose, self.lvn, self.fuse = verbose, lvn, fuse
        self.plan, self.decisions, self.planned = [], [], None

    # ---------- helpers ----------
    def log(self, text):
        line = f"[Smart] {text}"
        self.decisions.append(line)
        if self.verbose:
            print(line)

    def nests(self):
        return top_level_nests(function_def(self.work))

    def label(self, k):
        # - e.g. "nest 1 (ij, writes x)"
        nest = self.nests()[k]
        order = "".join(v or "?" for v in loop_vars(loop_chain(nest)))
        written = sorted({a.array for a in analyze(nest).accesses if a.write})
        return f"nest {k} ({order}, writes {', '.join(written) or 'nothing'})"

    def step(self, cls, kwargs):
        # - Upstream's check, then apply on the working copy and record the step
        if not _quiet(lambda: cls().check_legality(self.work, **kwargs)):
            return False
        self.work = _quiet(lambda: cls().apply(self.work, **kwargs))
        ast.fix_missing_locations(self.work)
        self.plan.append((cls, dict(kwargs)))
        return True

    # ---------- the scheduler ----------
    def schedule(self, tree):
        self.plan, self.decisions = [], []
        self.work = copy.deepcopy(tree)
        for k in range(len(self.nests())):
            self.loop_order(k)
        if self.fuse:
            self.fusion()
        else:
            self.log("fusion turned off (fuse=False)")
        for k in range(len(self.nests())):
            self.parallel(k)
        for k in range(len(self.nests())):
            self.tiling(k)
        self.log("no AST unrolling: LLVM already unrolls and vectorizes the stride-1 inner loop "
                 "(and LoopUnrolling has no remainder loop)")
        if self.lvn:
            if self.step(LocalValueNumbering, {"directive": "lvn"}):
                self.log("LocalValueNumbering last: the loop analysis above ran on the clean code")
            else:
                self.log("LocalValueNumbering: ILLEGAL by its own check, skipped")
        self.planned = self.work
        return list(self.plan)

    # Rule 1: loop order
    def loop_order(self, k):
        nest = self.nests()[k]
        names = loop_vars(loop_chain(nest))
        if len(names) < 2 or None in names:
            return
        info = analyze(nest)
        if info.unknown:
            self.log(f"{self.label(k)}: keep the order, unknown access ({info.unknown})")
            return
        scored, refused = [], []
        for order in itertools.permutations(names):
            order = list(order)
            if order != names:
                verdict = can_interchange(nest, order)
                if not verdict:
                    refused.append(f"{''.join(order)}: {verdict.reason}")
                    continue
            score, hits = stride1_score(info, order)
            outer_carried = order[0] in carried_in_order(nest, info, order)
            # - Best score; ties: outer loop free of dependences, then fewest swaps
            scored.append(((-score, outer_carried, len(swap_sequence(names, order))), order, hits))
        key, best, hits = min(scored, key=lambda s: s[0])
        why = (f"{', '.join(hits)} {'has' if len(hits) == 1 else 'have'} {best[-1]} in the last dimension"
               if hits else "no 2-D array gets a stride-1 access")
        if best == names:
            note = f"; refused: {'; '.join(refused)}" if refused and not hits else ""
            self.log(f"{self.label(k)}: keep {''.join(names)} ({why}){note}")
            return
        swaps = swap_sequence(names, best)
        self.log(f"{self.label(k)}: {why} -> make {best[-1]} innermost: "
                 f"{''.join(names)} -> {''.join(best)} by exchange {', '.join(f'({a}, {b})' for a, b in swaps)}")
        for a, b in swaps:
            if not self.step(OnNest, {"pass_cls": LoopExchange, "nest": k, "target_loops": (a, b)}):
                self.log(f"  LoopExchange ({a}, {b}) is ILLEGAL by its own check: stop reordering nest {k}")
                return

    # Rule 2: fusion, greedy left to right
    def fusion(self):
        k = 0
        while k < len(self.nests()) - 1:
            a, b = self.nests()[k], self.nests()[k + 1]
            pair = f"{self.label(k)} + {self.label(k + 1)}"
            info_a, info_b = analyze(a), analyze(b)
            shared = sorted({x.array for x in info_a.accesses} & {x.array for x in info_b.accesses})
            if not shared:
                self.log(f"{pair}: no shared array, nothing to gain from fusion")
                k += 1
                continue
            depth = min(len(loop_chain(a)), len(loop_chain(b)))
            verdict = None
            for d in range(depth, 0, -1):
                v = fusion_verdict(self.work, (k, k + 1), d)
                verdict = verdict or v          # keep the deepest refusal reason for the log
                if v:
                    verdict, depth = v, d
                    break
            if not verdict:
                self.log(f"{pair}: no fusion ({verdict.reason})")
                k += 1
                continue
            if self.step(LoopFusion, {"nests": (k, k + 1), "depth": depth}):
                self.log(f"{pair}: fuse at depth {depth}, shared {', '.join(shared)} is read once "
                         f"({verdict.reason})")
                continue                        # try the fused nest with the next one
            self.log(f"{pair}: LoopFusion is ILLEGAL by its own check")
            k += 1

    # Rule 3: parallelism, outermost free loop only
    def parallel(self, k):
        nest = self.nests()[k]
        names = loop_vars(loop_chain(nest))
        info = analyze(nest)
        if not any(len(a.dims) >= 2 for a in info.accesses):
            self.log(f"{self.label(k)}: serial, only vectors (too little work for a prange)")
            return
        outer = names[0]
        carried = carried_loops(nest)
        if outer in carried:
            by = carried_by(nest).get(outer, [])
            self.log(f"{self.label(k)}: serial, outer loop {outer} carries {', '.join(by) or 'a dependence'}; "
                     f"an inner prange would fork/join once per row")
            return
        if not _quiet(lambda: OnNest().check_legality(self.work, pass_cls=LoopParallelism, nest=k,
                                                      loop_var=outer)):
            self.log(f"{self.label(k)}: serial, our analysis allows prange over {outer} "
                     f"but LoopParallelism's check refuses it")
            return
        label = self.label(k)
        self.step(OnNest, {"pass_cls": LoopParallelism, "nest": k, "loop_var": outer})
        self.log(f"{label}: prange over {outer} (outer loop, carries no dependence; "
                 f"its iterations are independent)")

    # Rule 4: tiling, detect and log only
    def tiling(self, k):
        nest = self.nests()[k]
        names = loop_vars(loop_chain(nest))
        reuse = reuse_of(analyze(nest), names)
        if not reuse:
            return
        text = "; ".join(f"{t} across {', '.join(v)}" for t, v in reuse)
        self.log(f"{self.label(k)}: reuse: {text}. No tiling: LoopTiling only strip-mines "
                 f"(same iteration order), and LoopExchange cannot move a tile loop outward "
                 f"(it swaps names, not ranges)")
