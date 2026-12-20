"""Array-aware dependence analysis for top-level loop nests.

- Upstream ddg.py keys accesses by their text: A[i, j] and A[j, i] are different "variables",
  so it misses S1 -> S2 and S3 -> S4 in GEMVER, and it treats separate nests that reuse i, j
  as one nest. This module looks at the subscripts instead.
- Each subscript dimension is parsed as an affine form "loop var + const". Anything else is
  "unknown", and every answer is then conservative (carried / illegal).
- Arrays are assumed not to alias each other (PolyBench assumption).
"""
import ast
import copy
import itertools
from dataclasses import dataclass, field

from swiftpack.smart.nest import loop_chain, loop_vars, top_level_nests

# Subscript dimension kinds
LOOP = "loop"   # (LOOP, var, const): var is an enclosing loop variable
INV = "inv"     # (INV, text): no loop variable in it (n, 0, n - 1)
UNK = "unk"     # (UNK,): anything else

_FLIP = {"<": ">", ">": "<", "=": "="}


class Verdict:
    """A yes/no answer with the reason, for the scheduler's log."""

    def __init__(self, ok, reason=""):
        self.ok, self.reason = bool(ok), reason

    def __bool__(self):
        return self.ok

    def __repr__(self):
        return f"Verdict({self.ok}, {self.reason!r})"


@dataclass(frozen=True)
class Access:
    array: str
    write: bool
    dims: tuple      # one entry per dimension, see LOOP / INV / UNK
    loops: tuple     # enclosing loop variables, outer to inner
    order: int       # textual order (a statement's reads come before its write)
    text: str        # e.g. "A[j, i]", for logs


@dataclass
class NestInfo:
    loop_vars: list
    accesses: list = field(default_factory=list)
    scalar_writes: dict = field(default_factory=dict)   # name -> enclosing loops
    scalar_reads: set = field(default_factory=set)
    unknown: str = ""                                   # why the analysis gave up ("" = it did not)


# ---------------------------------------------------------------------------
# Collecting the accesses of one nest
# ---------------------------------------------------------------------------

def _int_const(node):
    return isinstance(node, ast.Constant) and type(node.value) is int


def _flatten(node):
    # - A[i, j] and chained A[i][j] both give ("A", [i, j]).
    idx, cur = [], node
    while isinstance(cur, ast.Subscript):
        sl = cur.slice
        idx = (list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]) + idx
        cur = cur.value
    return (cur.id if isinstance(cur, ast.Name) else None), idx


class _Collector:
    def __init__(self, nest):
        self.info = NestInfo(loop_vars=[n.target.id for n in ast.walk(nest)
                                        if isinstance(n, ast.For) and isinstance(n.target, ast.Name)])
        # - Scalars assigned in the nest are not loop-invariant: A[t] with such a t is unknown.
        self.assigned = {t.id for n in ast.walk(nest) if isinstance(n, (ast.Assign, ast.AugAssign))
                         for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
                         if isinstance(t, ast.Name)}
        self.order = 0
        self.block([nest], ())

    def give_up(self, why):
        if not self.info.unknown:
            self.info.unknown = why

    def dim(self, node, enclosing):
        if isinstance(node, ast.Slice):
            return (UNK,)
        if isinstance(node, ast.Name):
            if node.id in enclosing:
                return (LOOP, node.id, 0)
            if node.id in self.info.loop_vars or node.id in self.assigned:
                return (UNK,)
            return (INV, node.id)
        if _int_const(node):
            return (INV, repr(node.value))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left, right = self.dim(node.left, enclosing), self.dim(node.right, enclosing)
            sign = 1 if isinstance(node.op, ast.Add) else -1
            if left[0] == LOOP and _int_const(node.right):
                return (LOOP, left[1], left[2] + sign * node.right.value)
            if right[0] == LOOP and sign == 1 and _int_const(node.left):
                return (LOOP, right[1], right[2] + node.left.value)
        # - Any other expression: invariant if it has no loop variable, no assigned scalar,
        #   no subscript and no call; else unknown.
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if names & (set(self.info.loop_vars) | self.assigned) or any(
                isinstance(n, (ast.Subscript, ast.Call)) for n in ast.walk(node)):
            return (UNK,)
        return (INV, ast.unparse(node))

    def access(self, node, write, enclosing):
        base, idx = _flatten(node)
        if base is None:
            # - e.g. A.shape[0]: array metadata, not an element access
            if write:
                self.give_up(f"write to {ast.unparse(node)}")
            for child in ast.iter_child_nodes(node):
                self.reads(child, enclosing)
            return
        for e in idx:
            self.reads(e, enclosing)
        self.info.accesses.append(Access(base, write, tuple(self.dim(e, enclosing) for e in idx),
                                         enclosing, self.order, ast.unparse(node)))
        self.order += 1

    def reads(self, node, enclosing):
        if isinstance(node, ast.Subscript):
            self.access(node, False, enclosing)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            self.info.scalar_reads.add(node.id)
        for child in ast.iter_child_nodes(node):
            self.reads(child, enclosing)

    def store(self, target, enclosing):
        if isinstance(target, ast.Subscript):
            self.access(target, True, enclosing)
        elif isinstance(target, ast.Name):
            self.info.scalar_writes[target.id] = enclosing
        else:
            self.give_up(f"assignment to {ast.unparse(target)}")

    def block(self, stmts, enclosing):
        for s in stmts:
            if isinstance(s, ast.For):
                if not isinstance(s.target, ast.Name) or s.orelse:
                    self.give_up("for loop with a tuple target or an else branch")
                    continue
                self.reads(s.iter, enclosing)
                self.block(s.body, enclosing + (s.target.id,))
            elif isinstance(s, ast.Assign):
                self.reads(s.value, enclosing)
                for t in s.targets:
                    self.store(t, enclosing)
            elif isinstance(s, ast.AugAssign):
                # - x[i] += v reads and writes x[i]
                if isinstance(s.target, ast.Subscript):
                    self.access(s.target, False, enclosing)
                else:
                    self.reads(s.target, enclosing)
                self.reads(s.value, enclosing)
                self.store(s.target, enclosing)
            elif isinstance(s, ast.Expr):
                self.reads(s.value, enclosing)
            elif not isinstance(s, ast.Pass):
                self.give_up(f"{type(s).__name__} statement")


def analyze(nest):
    """Accesses, scalars and loop variables of one nest (a For node)."""
    info = _Collector(nest).info
    info.scalar_reads -= set(info.loop_vars)
    return info


# ---------------------------------------------------------------------------
# Dependences inside one nest
# ---------------------------------------------------------------------------

def _common(s, t):
    n = 0
    while n < min(len(s.loops), len(t.loops)) and s.loops[n] == t.loops[n]:
        n += 1
    return s.loops[:n]


def _pair_vector(s, t, common):
    # - Direction from s's iteration to the iteration where t touches the same element,
    #   one entry per common loop: "<", "=", ">" or "*" (unknown / any).
    # - None: the two accesses can never touch the same element.
    if len(s.dims) != len(t.dims) or any(d[0] == UNK for d in s.dims + t.dims):
        return ("*",) * len(common)
    dist, star = {}, set()
    for ds, dt in zip(s.dims, t.dims):
        if ds[0] == LOOP and dt[0] == LOOP and ds[1] == dt[1]:
            v, d = ds[1], ds[2] - dt[2]
            if v in dist and dist[v] != d:
                star.add(v)
            dist[v] = d
        elif ds[0] == INV and dt[0] == INV:
            if ds[1] != dt[1] and ds[1].lstrip("-").isdigit() and dt[1].lstrip("-").isdigit():
                return None                     # A[0, j] vs A[1, j]
        else:
            star.update(d[1] for d in (ds, dt) if d[0] == LOOP)
    return tuple("*" if v in star or v not in dist else
                 "<" if dist[v] > 0 else ">" if dist[v] < 0 else "=" for v in common)


def dependences(info):
    """Concrete dependence direction vectors: [(loop vars, directions, array), ...].

    - "*" entries are expanded, and a vector whose first non-"=" entry is ">" is flipped
      (it is the same dependence seen from the other end), so every vector is
      lexicographically positive, or all "=" (loop-independent).
    - A scalar written in the nest is treated as carried by every enclosing loop.
    """
    deps = []

    def add(common, vec, name, self_pair):
        for e in itertools.product(*[("<", "=", ">") if c == "*" else (c,) for c in vec]):
            first = next((c for c in e if c != "="), None)
            if first is None and self_pair:
                continue                        # same access, same iteration
            if first == ">":
                e = tuple(_FLIP[c] for c in e)
            deps.append((common, e, name))

    acc = info.accesses
    for k, s in enumerate(acc):
        for t in acc[k:]:
            if s.array != t.array or not (s.write or t.write):
                continue
            common = _common(s, t)
            vec = _pair_vector(s, t, common)
            if vec is not None and common:
                add(common, vec, s.array, s is t)
    for name, loops in info.scalar_writes.items():
        if loops:
            add(tuple(loops), ("*",) * len(loops), name, True)
    return deps


def carried_loops(nest):
    """Loop variables that carry a dependence (such a loop cannot run in parallel)."""
    info = analyze(nest)
    if info.unknown:
        return set(info.loop_vars)
    carried = set()
    for loops, e, _ in dependences(info):
        for v, c in zip(loops, e):
            if c == "<":
                carried.add(v)
                break
    return carried


def carried_by(nest):
    """{loop var: sorted arrays/scalars whose dependence it carries} (for logs and figures)."""
    out = {}
    info = analyze(nest)
    for loops, e, name in dependences(info):
        for v, c in zip(loops, e):
            if c == "<":
                out.setdefault(v, set()).add(name)
                break
    return {v: sorted(names) for v, names in out.items()}


# ---------------------------------------------------------------------------
# Loop interchange
# ---------------------------------------------------------------------------

def swap_sequence(current, target):
    """Adjacent swaps (outer var, inner var) that turn order `current` into `target`.

    - Upstream LoopExchange only swaps a loop with the loop directly inside it.
    """
    order, swaps = list(current), []
    for pos, v in enumerate(target):
        k = order.index(v)
        while k > pos:
            swaps.append((order[k - 1], order[k]))
            order[k - 1], order[k] = order[k], order[k - 1]
            k -= 1
    return swaps


def can_interchange(nest, order):
    """Is reordering the nest's perfectly nested loops to `order` (outer -> inner) legal?

    - Structural, for upstream LoopExchange (it swaps the loop variable NAMES, not the
      ranges): perfect nest, identical ranges, no range that uses a loop variable.
    - Dependences: no direction vector may become lexicographically negative.
    """
    chain = loop_chain(nest)
    names = loop_vars(chain)
    if sorted(order) != sorted(names) or None in names:
        return Verdict(False, f"order {order} is not a permutation of the loops {names}")
    if any(isinstance(n, ast.For) for stmt in chain[-1].body for n in ast.walk(stmt)):
        return Verdict(False, "not a perfect nest")
    dumps = {ast.dump(loop.iter) for loop in chain}
    if len(dumps) > 1:
        return Verdict(False, "the loops have different ranges (LoopExchange swaps names only)")
    if any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(chain[0].iter)):
        return Verdict(False, "a range uses a loop variable")
    info = analyze(nest)
    if info.unknown:
        return Verdict(False, f"unknown access ({info.unknown})")
    perm = [names.index(v) for v in order]
    for loops, e, name in dependences(info):
        if list(loops) != names:
            return Verdict(False, f"{name} is not accessed in the innermost loop")
        permuted = [e[p] for p in perm]
        first = next((c for c in permuted if c != "="), None)
        if first == ">":
            return Verdict(False, f"dependence on {name} {e} becomes {tuple(permuted)}")
    return Verdict(True, "no dependence becomes negative")


# ---------------------------------------------------------------------------
# Loop fusion
# ---------------------------------------------------------------------------

class Renamer(ast.NodeTransformer):
    """Rename variables with ONE mapping, all at once ({j: i, i: j} swaps them)."""

    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Name(self, node):
        if node.id in self.mapping:
            node.id = self.mapping[node.id]
        return node


def fusion_mapping(nest_a, nest_b, depth):
    # - b's loop variables -> a's, by position (outer to outer), for the fused levels
    a_vars = loop_vars(loop_chain(nest_a))[:depth]
    b_vars = loop_vars(loop_chain(nest_b))[:depth]
    return dict(zip(b_vars, a_vars)), a_vars


def _fusion_directions(s, t, levels):
    # - Per fused level: "<", "=", ">" from "var + const" subscripts, "*" if the level is in
    #   neither access (the element is touched at every value of that level).
    if len(s.dims) != len(t.dims):
        return None, f"{s.text} / {t.text}: different number of subscripts"
    dist = {}
    for ds, dt in zip(s.dims, t.dims):
        if not (ds[0] == LOOP and dt[0] == LOOP and ds[1] in levels and dt[1] in levels):
            # - Name the culprit: an unfused (inner) loop variable means one fused iteration
            #   touches a whole range of elements
            inner = next((d[1] for d in (ds, dt) if d[0] == LOOP and d[1] not in levels), None)
            if inner:
                return None, (f"{s.text} / {t.text}: {inner} is not a fused loop, so one fused "
                              f"iteration touches all of the {inner} range")
            return None, f"{s.text} / {t.text}: a subscript is not a fused loop variable + constant"
        if ds[1] != dt[1]:
            return None, f"{s.text} / {t.text}: subscripts pair different loop variables"
        if ds[1] in dist:
            return None, f"{s.text} / {t.text}: one loop variable in two subscripts"
        dist[ds[1]] = ds[2] - dt[2]
    return [("<" if dist[v] > 0 else ">" if dist[v] < 0 else "=") if v in dist else "*"
            for v in levels], ""


def can_fuse(nest_a, nest_b, depth):
    """Can nest_b be fused into nest_a (a runs first) at `depth` levels?

    - Structure: both perfectly nested to `depth`, identical ranges at each fused level
      (after renaming b's loop variables to a's).
    - For each pair of accesses (s in a, t in b) to one array, at least one a write:
      every subscript is "same fused var + const"; scanning the fused levels outer to inner,
      the first non-"=" direction must be "<" (all "=" is fine: a's body runs first).
      ">" or "*" (a level in neither access) is illegal.
    """
    if depth < 1:
        return Verdict(False, "depth must be >= 1")
    ca, cb = loop_chain(nest_a), loop_chain(nest_b)
    if len(ca) < depth or len(cb) < depth:
        return Verdict(False, f"a nest is not perfectly nested to depth {depth}")
    mapping, levels = fusion_mapping(nest_a, nest_b, depth)
    if None in levels or None in mapping:
        return Verdict(False, "a loop has a tuple target")
    # - Free names in b that a's loop variables would capture after renaming
    b_names = {n.id for n in ast.walk(nest_b) if isinstance(n, ast.Name)}
    captured = (b_names - set(mapping)) & set(levels)
    if captured:
        return Verdict(False, f"nest b uses {sorted(captured)}, a loop variable of nest a")
    renamed_b = Renamer(mapping).visit(copy.deepcopy(nest_b))
    for level, (la, lb) in enumerate(zip(ca[:depth], loop_chain(renamed_b)[:depth])):
        if ast.dump(la.iter) != ast.dump(lb.iter):
            return Verdict(False, f"level {level}: ranges differ ({ast.unparse(la.iter)} vs "
                                  f"{ast.unparse(lb.iter)})")
    info_a, info_b = analyze(nest_a), analyze(renamed_b)
    if info_a.unknown or info_b.unknown:
        return Verdict(False, f"unknown access ({info_a.unknown or info_b.unknown})")
    wa, wb = set(info_a.scalar_writes), set(info_b.scalar_writes)
    shared = (wa & (wb | info_b.scalar_reads)) | (wb & info_a.scalar_reads)
    if shared:
        return Verdict(False, f"scalar(s) {sorted(shared)} flow between the nests")
    for s in info_a.accesses:
        for t in info_b.accesses:
            if s.array != t.array or not (s.write or t.write):
                continue
            dirs, why = _fusion_directions(s, t, levels)
            if dirs is None:
                return Verdict(False, why)
            first = next((c for c in dirs if c != "="), "=")
            if first in (">", "*"):
                return Verdict(False, f"{s.text} / {t.text}: directions {tuple(dirs)} over {tuple(levels)}"
                                      + (" ('*': the level is in neither subscript)" if first == "*" else ""))
    return Verdict(True, f"every shared element is touched by b at the same or a later fused iteration")


# ---------------------------------------------------------------------------
# Stage-level dependence graph (the gemver_ddg.png figure)
# ---------------------------------------------------------------------------

def _relation(s, t, a_vars, b_vars):
    # - How b's access meets a's: same element, transposed, or b needs many of a's elements.
    mapping = dict(zip(b_vars, a_vars))
    def norm(acc, m):
        return tuple((d[0], m.get(d[1], d[1]), d[2]) if d[0] == LOOP else d for d in acc.dims)
    ds, dt = norm(s, {}), norm(t, mapping)
    if ds == dt:
        return "elementwise"
    if len(a_vars) >= 2:
        swap = {a_vars[0]: a_vars[1], a_vars[1]: a_vars[0]}
        if norm(t, {v: swap.get(mapping.get(v, v), mapping.get(v, v)) for v in b_vars}) == ds:
            return "transposed"
    return "needs all"


def stage_graph(func_def):
    """Edges between top-level nests (stages S1, S2, ...) and self-edges.

    Returns a list of dicts: src, dst (0-based nest numbers), array, kinds (RAW/WAR/WAW),
    relation ("elementwise" / "transposed" / "needs all"), or for self-edges: carried_by.
    Cross-stage edges go from the LAST earlier stage that writes the array.
    """
    nests = top_level_nests(func_def)
    infos = [analyze(n) for n in nests]
    chains = [loop_vars(loop_chain(n)) for n in nests]
    edges = []
    for j, tj in enumerate(infos):
        for array in sorted({a.array for a in tj.accesses}):
            t_acc = [a for a in tj.accesses if a.array == array]
            t_writes = any(a.write for a in t_acc)
            for i in range(j - 1, -1, -1):
                s_acc = [a for a in infos[i].accesses if a.array == array]
                if not s_acc:
                    continue
                s_writes = any(a.write for a in s_acc)
                kinds = []
                if s_writes and any(not a.write for a in t_acc):
                    kinds.append("RAW")
                if s_writes and t_writes:
                    kinds.append("WAW")
                if t_writes and any(not a.write for a in s_acc):
                    kinds.append("WAR")
                if kinds:
                    s = next(a for a in s_acc if a.write) if s_writes else s_acc[0]
                    t = next((a for a in t_acc if not a.write), t_acc[0])
                    depth = min(len(chains[i]), len(chains[j]))
                    edges.append(dict(src=i, dst=j, array=array, kinds=kinds,
                                      relation=_relation(s, t, chains[i][:depth], chains[j][:depth])))
                if s_writes:
                    break               # an earlier writer is hidden behind this one
    for i, nest in enumerate(nests):
        for v, names in carried_by(nest).items():
            for name in names:
                edges.append(dict(src=i, dst=i, array=name, kinds=["RAW"], carried_by=v))
    return edges
