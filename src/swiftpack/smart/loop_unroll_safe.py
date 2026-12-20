"""Loop unrolling with a remainder loop.

- Upstream LoopUnrolling has no remainder loop: with N % factor != 0 the last unrolled
  copies index past the arrays. Numba does not check bounds, so the NumPy check can pass
  while the heap is already corrupted (GEMVER, N = 130, factor 4).
- Here: the main loop runs up to stop - max(stop - start, 0) % factor and is unrolled by
  upstream LoopUnrolling itself; a remainder loop runs the original body for the rest.
- Schedule entry: (UnrollWithRemainder, {"nest": 3, "loop_var": "j", "factor": 4})
"""
import ast
import copy

from swiftpack.loop_unrolling import LoopUnrolling
from swiftpack.transformation import Transformation
from swiftpack.smart.nest import function_def, top_level_nests


def _find(tree, nest, loop_var):
    # - (the For to unroll, the statement list that holds it); None if missing or ambiguous.
    func = function_def(tree)
    nests = top_level_nests(func)
    if not 0 <= nest < len(nests):
        return None, None
    hits = []
    def visit(stmts):
        for stmt in stmts:
            if isinstance(stmt, ast.For):
                if isinstance(stmt.target, ast.Name) and stmt.target.id == loop_var:
                    hits.append((stmt, stmts))
                visit(stmt.body)
    visit([nests[nest]])
    if len(hits) != 1:
        return None, None
    loop, holder = hits[0]
    return loop, (func.body if loop is nests[nest] else holder)


def _bounds(loop):
    # - (start, stop) for range(stop) / range(start, stop) / range(start, stop, 1); else None.
    it = loop.iter
    if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
            and not it.keywords):
        return None
    args = it.args
    if len(args) == 1:
        return ast.Constant(value=0), args[0]
    if len(args) == 2 or (len(args) == 3 and isinstance(args[2], ast.Constant) and args[2].value == 1):
        return args[0], args[1]
    return None


class UnrollWithRemainder(Transformation):

    def check_legality(self, tree, nest=0, loop_var="j", factor=4, **kwargs):
        if not isinstance(factor, int) or factor < 2:
            return False
        loop, _ = _find(tree, nest, loop_var)
        if loop is None or loop.orelse:
            return False
        bounds = _bounds(loop)
        if bounds is None:
            return False                # prange, a step other than 1, or not a range
        # - The bounds must not change inside the loop (they are evaluated twice).
        stored = {n.id for stmt in loop.body for n in ast.walk(stmt)
                  if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        used = {n.id for b in bounds for n in ast.walk(b) if isinstance(n, ast.Name)}
        return not (stored & (used | {loop_var}))

    def apply(self, tree, nest=0, loop_var="j", factor=4, **kwargs):
        loop, holder = _find(tree, nest, loop_var)
        start, stop = _bounds(loop)
        # - main_end = stop - max(stop - start, 0) % factor
        #   (max: Python's % is never negative, so an empty loop would still get a remainder)
        span = ast.Call(func=ast.Name(id="max", ctx=ast.Load()),
                        args=[ast.BinOp(left=copy.deepcopy(stop), op=ast.Sub(), right=copy.deepcopy(start)),
                              ast.Constant(value=0)], keywords=[])
        main_end = ast.BinOp(left=copy.deepcopy(stop), op=ast.Sub(),
                             right=ast.BinOp(left=span, op=ast.Mod(), right=ast.Constant(value=factor)))
        main = ast.For(target=ast.Name(id=loop_var, ctx=ast.Store()),
                       iter=ast.Call(func=ast.Name(id="range", ctx=ast.Load()),
                                     args=[copy.deepcopy(start), main_end], keywords=[]),
                       body=copy.deepcopy(loop.body), orelse=[])
        # - Upstream LoopUnrolling does the unrolling of the main loop (step 1, so its
        #   "loop_var + k" substitution is right here).
        main = LoopUnrolling().apply(ast.Module(body=[main], type_ignores=[]),
                                     loop_var=loop_var, factor=factor).body[0]
        remainder = ast.For(target=ast.Name(id=loop_var, ctx=ast.Store()),
                            iter=ast.Call(func=ast.Name(id="range", ctx=ast.Load()),
                                          args=[copy.deepcopy(main_end), copy.deepcopy(stop)], keywords=[]),
                            body=loop.body, orelse=[])
        index = next(k for k, stmt in enumerate(holder) if stmt is loop)
        holder[index:index + 1] = [main, remainder]
        ast.fix_missing_locations(tree)
        return tree
