"""Loop-nest helpers and the OnNest wrapper.

- Upstream passes select loops by variable name across the whole function. GEMVER's four
  nests all use i and j, so no pass can give one nest a different order from the others.
- OnNest runs one upstream pass on ONE top-level nest: the nest is wrapped in a temporary
  ast.Module, the pass's own check_legality/apply run on it, and the result is spliced back.
- Legal across nests: the nests still run in the same order, so a transformation inside one
  nest cannot break a dependence between two nests.
"""
import ast
import copy

from swiftpack.transformation import Transformation


def function_def(tree):
    # - The kernel's FunctionDef: the tree itself, or the first one in a Module.
    if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return tree
    for stmt in getattr(tree, "body", []):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return stmt
    raise ValueError("no function definition in the tree")


def top_level_nests(func_def):
    # - The top-level For statements of the function body, in order: nest 0, 1, 2, ...
    return [stmt for stmt in func_def.body if isinstance(stmt, ast.For)]


def loop_chain(nest):
    # - The perfectly nested For loops from the top: [outer, ..., inner].
    # - Stops at the first loop whose body is not exactly one For.
    chain = [nest]
    while len(chain[-1].body) == 1 and isinstance(chain[-1].body[0], ast.For):
        chain.append(chain[-1].body[0])
    return chain


def loop_vars(chain):
    return [loop.target.id if isinstance(loop.target, ast.Name) else None for loop in chain]


def nest_label(func_def, index):
    # - Short text for logs, e.g. "for i: for j:".
    chain = loop_chain(top_level_nests(func_def)[index])
    return " ".join(f"for {v}:" for v in loop_vars(chain))


class OnNest(Transformation):
    """Run an upstream pass on one top-level nest only.

    Schedule entry: (OnNest, {"pass_cls": LoopExchange, "nest": 1, "target_loops": ("i", "j")})
    """

    def check_legality(self, tree, pass_cls=None, nest=0, **pass_kwargs):
        if pass_cls is None:
            return False
        nests = top_level_nests(function_def(tree))
        if not 0 <= nest < len(nests):
            return False
        # - The pass sees only this nest (a copy: a legality check must not change the tree).
        module = ast.Module(body=[copy.deepcopy(nests[nest])], type_ignores=[])
        return bool(pass_cls().check_legality(module, **pass_kwargs))

    def apply(self, tree, pass_cls=None, nest=0, **pass_kwargs):
        func = function_def(tree)
        target = top_level_nests(func)[nest]
        index = next(k for k, stmt in enumerate(func.body) if stmt is target)
        module = pass_cls().apply(ast.Module(body=[target], type_ignores=[]), **pass_kwargs)
        # - A pass may return a Module, one statement, or a list of statements.
        if isinstance(module, ast.Module):
            new_body = module.body
        elif isinstance(module, list):
            new_body = module
        else:
            new_body = [module]
        func.body[index:index + 1] = new_body
        ast.fix_missing_locations(tree)
        return tree
