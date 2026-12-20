"""Loop fusion of two adjacent top-level nests (upstream: "Loop fusion: TODO").

- GEMVER: S1 updates A, S2 reads it. After S2 is exchanged to ji, both walk A row by row,
  and fusing them at depth 2 reads A once instead of twice (Baseline 11's loop: 4 -> 3 passes).
- Schedule entry: (LoopFusion, {"nests": (0, 1), "depth": 2})
"""
import ast

from swiftpack.transformation import Transformation
from swiftpack.smart.deps import Renamer, Verdict, can_fuse, fusion_mapping
from swiftpack.smart.nest import function_def, loop_chain, top_level_nests


def _pair(tree, nests):
    # - The two nests, if they are top-level nests k and k+1 with nothing in between.
    func = function_def(tree)
    k, k1 = nests
    found = top_level_nests(func)
    if k1 != k + 1 or not 0 <= k < len(found) - 1:
        return func, None, None, "nests must be (k, k+1)"
    a, b = found[k], found[k1]
    ia = next(n for n, stmt in enumerate(func.body) if stmt is a)
    if ia + 1 >= len(func.body) or func.body[ia + 1] is not b:
        return func, None, None, "a statement sits between the two nests"
    return func, a, b, ""


def fusion_verdict(tree, nests=(0, 1), depth=1):
    _, a, b, why = _pair(tree, nests)
    if a is None:
        return Verdict(False, why)
    return can_fuse(a, b, depth)


class LoopFusion(Transformation):
    """Fuse top-level nests k and k+1 at `depth` levels (1 = outer loops, 2 = two levels)."""

    def check_legality(self, tree, nests=(0, 1), depth=1, **kwargs):
        return bool(fusion_verdict(tree, nests, depth))

    def apply(self, tree, nests=(0, 1), depth=1, **kwargs):
        func, a, b, _ = _pair(tree, nests)
        mapping, _ = fusion_mapping(a, b, depth)
        # - Rename b's fused loop variables to a's, all at once (S2 after the exchange
        #   needs the swap {j: i, i: j}; one-by-one renaming would give A[j, j]).
        inner_b = loop_chain(b)[depth - 1]
        renamer = Renamer(mapping)
        moved = [renamer.visit(stmt) for stmt in inner_b.body]
        # - Append b's body after a's body at the fused level, then drop nest b.
        loop_chain(a)[depth - 1].body.extend(moved)
        func.body.remove(b)
        ast.fix_missing_locations(tree)
        return tree
