# Claude Code hand-off: GEMVER automation (fusion + smarter scheduler) and final report

Give this whole file to Claude Code on Bart's Linux laptop, opened in the `ECE752-swiftpack` repo.
It is self-contained. **Delete this file before opening the upstream pull request** (Task 7).

Revised Dec 19 after a review of this plan against the code on the branch (upstream `main` has
not changed since the Nov 9 merge). The corrections are folded into the sections below; facts
checked by running code say "verified".

---

## 0. Context

- Course: ECE 752, Compiler Design for High Performance (McMaster). Student: Bart Kowal.
- Repo: Bart's fork `bartkw12/ECE752-swiftpack` of the professor's `SwiftWare-Lab/swiftpack`.
- Starting branch: `claude/project-thread-usoz70`. It is Bart's `gemver-feedback` work (Dec 1)
  with upstream `main` (Nov 9) merged in. All 29 GEMVER baselines pass at N = 64.
- Deliverable: **`doc/benchmarks/gemver.md`**, a Markdown report in the same order as
  `doc/benchmarks/matmul.md` (Part 1: code optimization, Part 2: automation), sent as a PR to
  `SwiftWare-Lab/swiftpack`. Not an IEEE paper. The professor merges the best reports.
- Deadline: aim for **Dec 24**. He accepts anything before Dec 31, not in the new year.
  Order of work: Setup → Task 2 (nest, deps, fusion, unroll) → Task 1 (passes, graphs, ir) →
  Task 3 → Task 4 → Task 5. If time runs short, cut first the `search` mode (Task 1.2), then
  the unroll-and-jam stretch.
- What the professor asked for in the report (lecture + notes):
  1. Be better than the `matmul.md` template, same order; tables instead of images are fine; roofline.
  2. Part 2, automation: "use the provided transformations; if those don't work, make your own;
     also check for legality."
  3. Discuss `src/swiftpack/scheduler.py`. In his words it is "too dumb": a scheduler should come
     up with a schedule that fits the operation.
  4. Control-flow / data-flow / dependence graphs (the repo now has `cfg.py` and `ddg.py`).
  5. Generate Numba IR or LLVM IR and compare it with the assembly.
  6. **Don't make a very long document.** Link the slides (PDF) from the README.
- Scope chosen by Bart: **Option A, fusion + smarter scheduler.** Not in scope: privatization
  (automatic Baseline 12), autotuning. Mention those as future work.

### Baseline 20 is not a compiler transformation

Baseline 20 stores `A` by columns. The professor pointed out that a compiler cannot change the
layout of data the caller owns (`A` is an argument), so it is not a legal program transformation.
Rules:

- Keep Baseline 20 in `benchmarks/gemver_numba_bench.py` and discuss it in Part 1 under a heading
  such as "Beyond the compiler: changing the data layout (20)".
- Do **not** put it in any search space, in the scheduler, or in the "best manual" row of the
  performance evaluation table. It may appear as a footnote row ("if you control the layout").

---

## 1. Ground rules

- **Do not modify the professor's files.** That is every file that came from upstream:
  `src/swiftpack/*.py` (compiler, scheduler, ddg, cfg, lvn, loop_*), `test/*`, `demos/*`,
  `doc/compiler/*`, `doc/benchmarks/matmul.md`, `run_bench.sh`. Only exceptions: one GEMVER line
  in `doc/index.md` and `mkdocs.yml` (already there), and a short link block in `README.md` (Task 5).
- **All new compiler code goes in a new subpackage `src/swiftpack/smart/`.** Do not add exports to
  `src/swiftpack/__init__.py`; import as `from swiftpack.smart import SmartScheduler`. This keeps
  his code untouched. Bart decides at PR time whether `smart/` goes upstream (recommended: yes,
  because Part 2 of the report depends on it and the professor must be able to run it).
- Bugs found in his code are **reported, not fixed in place**: our own versions live in `smart/`,
  and Task 6 drafts GitHub issues for him.
- `.gitignore` ignores `doc/*`, `*.png` and `*.pdf`. Add new report files and figures with
  `git add -f`.
- Commit after each task with a clear message. Push to the working branch (see Setup).
- Conventions from Bart's local `CLAUDE.md` (it is gitignored, so it is not on the laptop; recreate
  it from Appendix B):
  - Do not rewrite the comments of baselines 0–12 unless they are wrong. Bart wrote them.
  - New code comments: short `# - ...` bullets (what changed, why, expected result). No long
    paragraphs.
  - Every kernel modifies `A, x, w` in place and must pass the NumPy check (rtol = atol = 1e-5).
    Always test an odd N (37, 129) so remainders are exercised.
  - Keep explanations simple. The professor asks about loop order, reuse, why an optimization is
    placed where it is, and whether a version is optimal.
- **Timing:** the laptop is for development and correctness. Its timings are only indicative. All
  numbers in the final report come from Bart's AMD Ryzen 9 5900X (Task 7), measured in one session
  on an idle machine, with the same warm-timing method as `check_and_time_warm`.

---

## 2. Setup on the laptop

The laptop already has the repo in `/home/bart/ECE 752/gemver/ECE752-swiftpack`. The branch
`gemver-final` was created on Dec 19 from `origin/claude/project-thread-usoz70` and holds this
revised file. The path contains a space: always quote it, and in scripts pass subprocess
arguments as lists, never as one shell string.

```bash
cd "/home/bart/ECE 752/gemver/ECE752-swiftpack"
git fetch origin && git checkout gemver-final && git pull   # work and push here from now on
# (fresh machine: git clone https://github.com/bartkw12/ECE752-swiftpack.git && git checkout gemver-final)

source .venv/bin/activate                  # existing venv: has numba, numpy, scipy, matplotlib
pip install -e . && pip install -r requirements.txt threadpoolctl   # adds networkx, graphviz, pytest
sudo apt install graphviz                  # the `dot` binary, needed by cfg.py rendering

python -m pytest -q test/test_ddg.py test/test_cfg.py
python benchmarks/gemver_numba_bench.py 64 /tmp/g64.png    # all rows should say PASS
```

Known upstream test failures (not ours): `test_war_dependency` and
`test_array_subscript_dependencies` fail because `ddg.py` never creates WAR edges. The two
`test_cfg.py` tests fail if the graphviz `dot` binary is missing.

**`test/test_matmul_transformer.py` is vacuous (verified).** Its kernel reads `B[k, j]`, but the
parameter is `B_in`. `@swiftpack` re-runs the source with `fn.__globals__` only, so the test's
local `B` is gone and every schedule raises a Numba `TypingError` (untyped global `B`). The test
swallows it (`except Exception: pass`), so all 500 schedules "pass" without running. Don't use it
as evidence for anything. Our own matmul test (Task 3) replaces it, and Task 6 reports it.

---

## 3. What we already know (probe run, Dec 19)

GEMVER (PolyBench loop order, `ij ij ij`) through upstream `@swiftpack` (Numba 0.68), checked
against NumPy. The probe script is in Appendix A.

| What was run | Legality result | Correct? |
| :--- | :--- | :--- |
| Default `AutoTileAndParallelizeScheduler` | LVN applied; exchange (j,k) illegal (no k); tiling i by 32 applied to all 4 nests, incl. 1-D S3; unroll j by 32 applied; parallel k illegal | N = 512 PASS; **N = 129 FAIL, then the process aborts: "corrupted size vs. prev_size"** |
| LVN alone | applied | PASS |
| LoopExchange (i,j) | applied | PASS, but flips all three 2-D nests to `ji ji ji`, our slowest order (0.75 vs 6.39 GFLOP/s at N = 4096) |
| LoopParallelism i | applied | PASS (S2 keeps walking columns) |
| LoopParallelism j | illegal (correct: `x[i]` sum) | |
| LoopTiling j by 32 | applied | PASS (no reuse in GEMVER, expect no gain) |
| LoopUnrolling i by 4 | applied | **N = 130 passes the NumPy check, then heap corruption** |

Root causes:

1. Passes select loops **by variable name across the whole function**. GEMVER's four nests all use
   `i, j`, so no pass can give S2 a different order from S1 and S4 (`ij ji ij` is the order that
   matters).
2. `LoopUnrolling` has **no remainder loop**. It writes past the arrays when N % factor != 0.
   Numba does not check bounds, so the NumPy check can pass while memory is already corrupted.
3. `ddg.py` keys accesses by their **text**: `A[i, j]` and `A[j, i]` are different "variables", so
   it misses S1 → S2 (through `A`) and S3 → S4 (through `x`). It treats separate nests that reuse
   `i, j` as one nest, and never makes WAR edges. Its edges for GEMVER:
   `1->1 A (0,0)`, `1->4 A (0,0)`, `2->2 x (0,1)`, `2->3 x (0,)`, `4->4 w (0,1)`.
4. There is **no loop fusion pass** (`loop_transformations.md`: "Loop fusion: TODO"). Fusion is
   GEMVER's biggest structural gain (4 → 3 passes over A: Baselines 11, 17b, 12).
5. The scheduler is a **fixed list tuned for matmul**. It never inspects the code.
6. `LoopExchange.apply` swaps only the loop **variable names**, not the `range(...)` bounds. It
   is correct only when both loops have identical ranges that don't depend on each other. That
   holds for GEMVER and his matmul (all `range(n)`), but not for `range(A.shape[0])` vs
   `range(B.shape[1])`, or for a tile loop.
7. `LoopTiling` only **strip-mines**: `for i_tile: for i in tile:` visits the same iterations in
   the same order, so it cannot improve locality on its own. `loop_transformations.md` says tiling
   "combin[es] strip-mining and loop permutation", but no pass does the permutation, and
   `LoopExchange` can't move a tile loop (6). `LoopUnrolling` substitutes `var + k` and ignores
   the step.

Also checked: LVN on a fused S1+S2 body stays correct (it keys whole right-hand sides, so it does
not reuse a stale `A[r, c]`). Its expression table is never invalidated on stores, so it is only
safe while the right-hand sides in a block are distinct (true for GEMVER, also after
unroll-and-jam). Keep verifying after every pass anyway.

Verified in the Dec 19 review (scratch probes, Numba 0.67):

- **`OnNest` works with his passes unchanged.** Each GEMVER nest wrapped alone in an
  `ast.Module` and checked with his passes:

  | Nest | `LoopExchange (i,j)` | `LoopParallelism i` | `LoopParallelism j` |
  | :--- | :--- | :--- | :--- |
  | 0 (S1) | legal | legal | legal |
  | 1 (S2) | legal | legal | illegal |
  | 2 (S3) | illegal | legal | illegal |
  | 3 (S4) | legal | legal | illegal |

  Exchange nest 1, then fuse nests 0+1 at depth 2: exactly Baseline 11's loop, correct at
  N = 37, 129 and 130 with bounds checking.
- The default scheduler at N = 129: `IndexError` with `NUMBA_BOUNDSCHECK=1`; without it the
  process aborts ("double free or corruption", exit 134).
- **Bounds checking inside a `prange` body raises `SystemError`** ("returned a result with an
  exception set"), not `IndexError`.
- The pipeline prints **APPLIED even when nothing changed**: `LoopUnrolling` after
  `LoopParallelism` on the same loop does nothing (it only matches `range`, not `prange`).
- The other order (unroll, then parallelize the same loop) does not compile: "Only constant step
  size of 1 is supported for prange".
- Baseline 16 ≈ Baseline 11 (LLVM hoists `u1[i]`, `beta*y[i]` by itself) and Baseline 14 (scalar
  accumulators give nothing). So the SmartScheduler's un-hoisted AST output can still reach
  Baseline 11. Say this in the report.

Watch-outs:

- `@swiftpack` uses `inspect.getsource`, so kernels must be defined at module level in a `.py` file.
- `swiftpack(..., **njit_kwargs)`: passing any njit kwarg **replaces** the default
  `{"parallel": True, "fastmath": True}`. Pass both explicitly.
- `SwiftPackCompiler` fixes `njit_kwargs` when the decorator runs, **before** `schedule()` is
  called. A scheduler can't choose the njit flags through `@swiftpack`: use `smart/compile.py`
  (Task 2).
- For every correctness run use `NUMBA_BOUNDSCHECK=1` (or `njit(boundscheck=True)`) so an
  out-of-bounds access raises instead of corrupting memory, and run each schedule in a
  **subprocess** so one crash doesn't kill the whole search. **Any exception or non-zero exit
  counts as a failure** (`IndexError` in serial code, `SystemError` inside `prange`, a signal
  when memory is already corrupted). Never time with bounds checking on.
- Import order in `gemver_automation.py`: first `matplotlib.use("Agg")` (ddg.py and the bench
  import pyplot when they load; the bench picks Agg only if argv has a `.png` path). Then
  `import gemver_numba_bench` **before** numpy, scipy and swiftpack, so its BLAS thread pins are
  set before NumPy loads OpenBLAS (otherwise 18_blas runs multi-threaded in `eval`).
- Generated kernels must keep the exact signature `(alpha, beta, A, u1, v1, u2, v2, w, x, y, z)`:
  `check_and_time_warm` hard-codes it. Use `initialize_gemver` data, not the random inputs of
  Appendix A.

---

## Task 1 (M1): the provided passes on GEMVER

New script **`benchmarks/gemver_automation.py`**. Don't name it `*_bench.py`, because
`demos/run_roofline.py` runs every `benchmarks/*_bench.py`. Import helpers from
`gemver_numba_bench.py` (`initialize_gemver`, `gemver_numpy_reference`, `check_and_time_warm`,
`gemver_flop_count`, `ALPHA`, `BETA`, `measure_bandwidth`, the baseline kernels for comparison).
The input kernel is the plain PolyBench loop nest (same loops as Baseline 1), written once at
module level. Modes (same CLI style as the bench file: `N` then a mode word):

How every mode runs a schedule (shared helpers):

- The parent process does all the AST work: it runs the pipeline (stdout captured), and after
  each step compares `ast.dump` before and after. A step that changed nothing is logged
  **APPLIED (no change)**, not APPLIED.
- Programs with the same `ast.unparse` text are run once.
- A child process (`sys.executable`, argument list) gets only the source text and the njit flags.
  It compiles with `NUMBA_BOUNDSCHECK=1` and checks N = 129 and N = 512. A second child, without
  bounds checking, times PASS programs at N with `check_and_time_warm`. No classes need pickling.
- Outcomes: **PASS**; **WRONG** (NumPy check fails); **OOB** (any exception under bounds
  checking); **CRASH** (killed by a signal); **COMPILE-ERROR** (e.g. a `prange` with step 4).
  A schedule counts as "illegal" when at least one of its steps was skipped as ILLEGAL.

1. `passes`: each provided pass alone, plus the default scheduler. Record the pipeline log
   (APPLIED / APPLIED (no change) / ILLEGAL per step), the outcome at N = 129 and N = 512, then
   warm time at N (only for PASS). Output: Markdown table and CSV in `results/`.
2. `search`: a combinatorial search over the **provided** passes only, in the style of
   `test/test_matmul_transformer.py::CombinatorialScheduler`. Dimensions: exchange {none, (i,j)}
   x tile {none, i/16, i/32, i/64, j/16, j/32, j/64} x parallel {none, i, j} x unroll {none,
   (i,4), (j,4)} x LVN {on, off} = **252 schedules** ("tile none" has no size). Fixed pass order:
   LVN, exchange, tile, unroll, parallel. Report how many are illegal and each outcome class, how
   many distinct programs there were, and the best PASS one. This gives the "best `@swiftpack`
   with his passes" number. Run the children in a process pool: one child costs about 0.6 s of
   imports plus 1–4 s of compiling (laptop).
3. `graphs`: figures for the report, forced into `doc/benchmarks/gemver_images/`:
   - `gemver_ddg_upstream.png`: `swiftpack.ddg.visualize_ddg` on GEMVER. Point out the missing
     S1 → S2 and S3 → S4 edges.
   - `gemver_ddg.png`: the correct **stage-level** dependence graph from our own analysis (Task 2,
     `smart/deps.py`). Nodes S1–S4, edges labeled with array, type and distance or direction:
     S1 → S2 on `A` (distance 0 element-wise after S2's exchange: fusable), S2 → S3 on `x`,
     S3 → S4 on `x` (S4 needs all of x: blocks fusion), S1 → S4 on `A`, self-edges for the `x` and
     `w` sums (carried by the inner loop: why that loop can't be parallel). Draw it with graphviz.
   - `gemver_cfg.png`: `swiftpack.cfg.ast_to_cfg_dict` + `render_cfg_from_dict` on GEMVER (one
     figure is enough). `render_cfg_from_dict` always renders a **PDF** and writes `.dot` and
     `.pdf` next to its `output_filename`: give it a path in `results/`, then render the Digraph
     it returns again with `format="png"` into `gemver_images/`.
   - Figure locations: benchmark plots stay in `doc/` as now (run_bench.sh style, linked from
     the report as `../gemver_*.png`). Report-only figures (DDG, CFG, IR excerpt) go to
     `doc/benchmarks/gemver_images/`.
4. `ir`: LLVM IR vs assembly for the S4 loop. Compile S4 on its own instead of searching the
   whole kernel's IR: `rejit(_stage4_ij, fastmath=True)` (Baseline 3's S4) and the plain
   `_stage4_ij` (Baseline 1's S4, no fastmath). Both helpers are already in the bench file. Use
   `fn.inspect_llvm()` and `fn.inspect_asm()` for the compiled signature. Look for
   `fadd fast <4 x double>`, `fmul fast <4 x double>` or `@llvm.fma.v4f64` in the IR, and
   `vfmadd231pd ... ymm` in the asm. **Report what is actually there.** If the IR shows separate
   `fmul fast` and `fadd fast` and the asm shows `vfmadd231pd`, say that the backend fused them
   (fastmath allows contraction). For the no-fastmath version expect a scalar `fadd double`
   chain. Write a short excerpt (10–20 lines each) to
   `doc/benchmarks/gemver_images/gemver_ir_excerpt.txt` for the report.

Done when: the `passes` table, the `search` summary, the three figures and the IR excerpt are
committed.

---

## Task 2 (M2): new passes in `src/swiftpack/smart/`

All classes subclass `swiftpack.transformation.Transformation` (`check_legality(tree, **kw)` and
`apply(tree, **kw)`) so they run in his `TransformationPipeline` unchanged.

0. **Package files.**
   - `smart/__init__.py`: needed, or setuptools' `find` (in `pyproject.toml`) skips `smart/`.
   - **`compile.py`**: `smart_compile(src_or_tree, scheduler, boundscheck=False)`. It runs the
     pipeline, then sets `parallel = any prange in the tree`, then
     `njit(fastmath=True, parallel=parallel, boundscheck=...)`. It returns the function and the
     pipeline log. This is how the SmartScheduler's rule 7 takes effect (`@swiftpack` fixes the
     njit flags before `schedule()` runs). The automation uses it everywhere.
1. **`nest.py`**: helpers plus the `OnNest` wrapper.
   - `top_level_nests(func_def)` returns the top-level `For` statements of the function body, in
     order (nest 0, 1, 2, ...).
   - `OnNest(Transformation)`, kwargs `pass_cls`, `nest`, plus the pass's own kwargs. It wraps the
     chosen nest in a temporary `ast.Module`, calls **his** pass's `check_legality` and `apply` on
     it, and splices the result back. This reuses his transformations unchanged ("use the provided
     transformations") and fixes root cause 1. A transformation inside one nest can't break
     dependences with other nests, because the nests still run in the same order.
   - Example: `(OnNest, {"pass_cls": LoopExchange, "nest": 1, "target_loops": ("i", "j")})`
     turns GEMVER into `ij ji ij`.
2. **`deps.py`**: array-aware dependence analysis (fixes root cause 3 for our own use).
   - Collect every array access in a nest: array name, read or write, and the subscript tuple,
     with each dimension parsed as an affine form `var + const` (`var` a loop variable, or
     loop-invariant). Anything else is "unknown", and the analysis is then conservative.
   - Also handle: `AugAssign` (matmul's `C[i, j] += ...`) is a read **and** a write of its
     target. Chained subscripts `C[i][j]` (his tests use them): parse them as `C[i, j]`, or mark
     them unknown. A **scalar** assigned inside the nest is carried by every enclosing loop
     (conservative; there are none in PolyBench GEMVER).
   - `carried_loops(nest)`: for each write, a loop whose variable does not appear in the write's
     subscripts carries a dependence (a reduction or output dependence, e.g. `x[i]` inside loop
     `j`). Pairs of accesses to the same array with `var + c` subscripts give distance vectors.
     Unknown means carried.
   - Direction vectors of such a write: let M be the loops missing from its subscripts. If
     |M| = 1, the vector is `<` on that loop and `=` elsewhere: every interchange stays legal,
     and that loop can't be parallel (`x[i]` in loop `j`; `C[i, j]` in loop `k`). If |M| >= 2,
     the vectors include `(<, >)` on two loops of M, so swapping those two is illegal under this
     strict test.
   - `can_interchange(nest, order)`: legal iff no distance or direction vector becomes
     lexicographically negative after the permutation, **and** the nest is structurally safe for
     his `LoopExchange` (root cause 6): perfectly nested, the swapped loops' `range(...)` are
     identical (`ast.dump`), and an inner range does not use an outer loop variable. Otherwise
     refuse. A 3-level permutation is a sequence of **adjacent** swaps (his exchanger needs l1's
     body to be exactly one `For` over l2). Check every intermediate step.
   - `can_fuse(nest_a, nest_b, depth)`: see the spec in item 3.
   - `stage_graph(func)`: the stage-level dependence graph used for the `gemver_ddg.png` figure.
3. **`loop_fusion.py`**: `LoopFusion(Transformation)`, kwargs `nests=(k, k+1)` and `depth` (1 = fuse
   the outer loops only, 2 = fuse two perfectly nested levels).
   - Structural checks: the two nests are adjacent; at each fused level the `range(...)` arguments
     are identical (compare with `ast.dump`); for `depth = 2` both nests are perfectly nested.
   - **Legality spec.** Map nest b's loop variables to nest a's by position (outer to outer,
     inner to inner) up to `depth`; call the fused levels L1 (outer) to Ld. For every pair of
     accesses (s in a, t in b) to the same array, where at least one is a write:
     - Every subscript dimension of s and t must be `fused var + const`, with the **same** var
       in s and t at that dimension (`A[r, c]` vs `A[r - 1, c]`). Otherwise **illegal**:
       - a dimension uses a variable that is not fused (an inner loop beyond `depth`): the
         access spans many fused iterations;
       - dimensions pair different vars (`A[i, j]` vs `A[j, i]` after renaming): some pairs
         meet at a negative distance;
       - the same var appears in two dimensions, or anything is unknown.
     - Give **each fused level** a direction. If Lk appears as `Lk + cs` in s and `Lk + ct` in t,
       b touches the element at Lk + d with d = cs - ct: `<` if d > 0, `=` if d = 0, `>` if
       d < 0. If Lk appears in **neither** access, the element is touched at every value of Lk:
       `*`. Never treat a missing level as distance 0.
     - Scan the levels from outer to inner. **Legal** if the first level that is not `=` is
       `<`, or if all are `=` (a's body runs before b's in the same fused iteration).
       **Illegal** if that level is `>` or `*`.
     - Scalars: a scalar written in one nest and used in the other is **illegal** (LVN runs
       last, so its temporaries never appear here).
   - Expected on GEMVER (unit tests in `test/test_smart_fusion.py`, a new file):
     - S1 (`ij`) + S2 **after** exchanging S2 to `ji`: legal at depth 2 (S2 reads `A[j, i]`, which
       becomes `A[r, c]`, the same element S1 wrote, d = 0). Result = Baseline 11's loop.
     - S1 + S2 **before** the exchange: illegal (transposed access).
     - S2 or S3 + S4: illegal (S4 row i reads every `x[j]`).
     - S2 (`ji`) + S3 at depth 1: illegal under this strict test (S3 reads `x[r]` while S2 keeps
       adding to it in later rows). Mention in the report that a reduction-aware test could allow it.
     - S2 (`ji`) + S4 at depth 2 (as a direct `can_fuse` call): illegal. Both touch `x[C]`, and
       level R is in neither access, so it is `*`. This test catches the "missing level = 0" bug.
     - Not GEMVER: a row sum `for r: for c: x[r] = x[r] + A[r, c]`, then a nest that reads `x[r]`
       in its inner loop: illegal at depth 2 (`=`, `*`), legal at depth 1 (`=`).
   - `apply`: rename b's fused variables to a's in b's body, then concatenate the bodies at the
     fused level. Rename **all variables at once** with one mapping (S2 after the exchange needs
     the swap `{j: i, i: j}`). Renaming one after the other turns S2 into
     `x[j] = x[j] + beta * A[j, j] * y[j]` (verified). `check_legality` refuses the fusion if
     b's body uses one of a's loop-variable names as a free variable.
4. **`loop_unroll_safe.py`**: `UnrollWithRemainder(Transformation)`, same kwargs as his
   `LoopUnrolling` plus `nest`. Main loop up to `stop - (stop - start) % factor`, then a remainder
   loop with the original body. This fixes root cause 2 (test N = 129, 130 with bounds checking).
   - Write the main loop's end as `stop - max(stop - start, 0) % factor`. Python's `%` is never
     negative, so without the `max` an empty loop (stop < start) still gets a remainder that
     runs.
   - Only constant step 1 (`check_legality` refuses other steps): his unroller substitutes
     `var + k` and ignores the step.
   - Reuse his `LoopUnrolling.apply` for the main loop (a copy with the shortened range); only
     the remainder loop is ours. This still "uses the provided transformations".
   - On a top-level loop the remainder adds a new top-level `For`, so later nest numbers shift.
     On an inner loop it makes the nest imperfect, so do any exchange or fusion before
     unrolling.
5. *(Stretch, only if Tasks 1–4 are done by the end of Dec 21.)* **`unroll_and_jam.py`**:
   `UnrollAndJam(nest, factor)` with a remainder. Unroll the outer loop and jam the copies into
   the inner loop body (Baseline 17's idea). Legal iff no dependence has direction `(<, >)`.

Done when: `pytest -q test/test_smart_*.py` passes, with odd N and bounds checking; and each
new pass works inside his `TransformationPipeline`.

---

## Task 3 (M3): `SmartScheduler` (`src/swiftpack/smart/scheduler.py`)

A `swiftpack.scheduler.Scheduler` subclass whose `schedule(tree)` **looks at the code**. It plans on
a deep copy of the tree and applies each chosen step as it goes, so later decisions see the updated
code (nest numbers change after fusion). It returns the plan for his pipeline, which re-checks
legality before each step. It prints one line per decision with the reason, for the report, e.g.
`[Smart] nest 1 (S2): A[j, i] has i in the last dimension -> make i innermost: exchange (i, j)`.

- The plan's nest numbers are right only if the pipeline applies every step exactly as planned.
  The `smart` mode and the tests **assert that every step was APPLIED**, and fail loudly
  otherwise.
- Call his `check_legality` methods inside `contextlib.redirect_stdout`: `LoopParallelism`
  prints every DDG edge.

Rules, in this order:

1. **Loop order (stride-1 innermost).** Arrays are row-major (C order), so the loop variable in an
   access's last subscript dimension should be the innermost loop. For each nest, score each legal
   permutation by the accesses to arrays with 2 or more dimensions that become stride-1 (vectors
   count much less). Pick the best. Ties: first prefer an order whose outermost loop carries no
   dependence (matmul: `ikj` over `kij`), then the order closest to the original. Check legality
   with `deps.can_interchange` (including its structural checks) **and** his
   `LoopExchange.check_legality` via `OnNest`, for each adjacent swap.
2. **Fusion.** Greedily, left to right: fuse adjacent nests when `can_fuse` holds and both walk
   their shared 2-D array in the same order. On GEMVER: S1 + S2 fused; S3 and S4 not.
3. **Parallelism.** Per nest, parallelize the **outermost** loop that carries no dependence
   (`deps.carried_loops`, cross-checked with his `LoopParallelism.check_legality` via `OnNest`).
   Never parallelize an inner loop (fork/join per row; Baseline 4_parallel_inner is 3.27 vs
   9.79 GFLOP/s serial). Skip 1-D nests that touch only vectors (too little work). On GEMVER the
   fused S1 + S2 stays serial (its outer loop carries the `x` sum; privatization is future work)
   and S4 gets `prange` over `i`.
4. **Tiling: detect reuse, log it, skip it** (decided Dec 19). Detect temporal reuse of an array
   with 2 or more dimensions inside the nest (a loop variable absent from its subscripts, as
   `A[i, k]` across `j` in matmul) and print it. Don't tile:
   - his `LoopTiling` only strip-mines (root cause 7), which can't improve locality;
   - `LoopExchange` can't move a tile loop outward (root cause 6).

   Log for example `[Smart] nest 0: A[i, k] is reused across j, but LoopTiling only strip-mines
   (same order): no tiling`. GEMVER: no reuse, so nothing to log (matches Baselines 5–9). There is
   no "larger than L2" test: the schedule is made from the AST, before N is known. Real tiling
   (strip-mine, plus an interchange that also swaps the ranges) is future work.
5. **No inner-loop AST unrolling.** LLVM already vectorizes the stride-1 inner loop. Use
   `UnrollWithRemainder` only if a measured test shows a gain. `UnrollAndJam` by 4 on the fused
   nest if the stretch pass exists.
6. **LVN last.** Run his `LocalValueNumbering` after the loop passes, so the analysis sees clean
   code.
7. njit flags: `fastmath=True`; `parallel=True` only if the plan contains a `prange`. Applied by
   `smart_compile` (Task 2.0): `@swiftpack` can't do it (see the watch-outs in section 3).

Expected GEMVER plan: exchange nest 1 → fuse nests 0+1 (depth 2) → `prange` on S4's `i` → LVN.
That is Baseline 11 plus a parallel S4. Expect roughly Baseline 11 or better, well above the
default scheduler and BLAS (18), below hand-tuned Baseline 12 and 17b.

Generality checks (short table in the report):

- **matmul** (the professor's kernel): expect `ikj` (C and B stride-1 with `j` inner), `prange`
  over `i`, and the reuse of `A[i, k]` logged with no tiling. Must stay correct: a new
  `test/test_smart_scheduler.py` runs it with `B_in` (not `B`) and asserts `allclose` at N = 37
  and 64 with bounds checking. Compare with his default scheduler and his best manual number,
  both timed on the 5900X (Task 7). Run his default scheduler only at N a multiple of 32: its
  `LoopUnrolling j by 32` has no remainder and corrupts memory otherwise. Don't tune beyond that.
- *(If time allows)* one or two related PolyBench kernels from `ECE752-polybench-python`
  (`mvt`, `atax`, `bicg`): correct, plus the plan it picked.

**Tie it to the presentation's search space.** The existing `random` mode (7 knobs: loop order,
fastmath, parallel loop, threads, panel width, rows per step, fusion; 36,864 points, 700 legal
programs) stays as it is: it searches our hand-written building blocks, and the report keeps it
(condensed).

The SmartScheduler's program is **not one of the 700**. In that space the `parallel` knob applies
to the whole program: "S1+S2 fused + parallel outer + S4 ij" builds Baseline 12's privatized
kernel. There is no "S4 only parallel" value. Comparing with the Nov run would also mix sessions.
So:

- Task 7 re-runs `random --budget 1000` (all 700 programs) in the same session as `smart`.
- Report the SmartScheduler program's rank by GFLOP/s among the 700 and its share of the best.
- Also give its two nearest knob points: `S1+S2, ij ji ij, fastmath, serial, one panel, 1 row/step`
  (the same program without the `prange`) and the same point with `parallel outer` (Baseline 12's
  loop).
- Note which of its decisions match the legality rules the random search used (they should: same
  dependence reasoning, now derived from the code instead of written by hand).

Add mode **`smart`** to `gemver_automation.py`: print the plan with reasons, the transformed source
(`ast.unparse`), the pipeline log (assert every step APPLIED), correctness at N = 129 and N = 512,
and time at N. Add mode **`matmul`**: the SmartScheduler and his default scheduler on his matmul
kernel (module level, `B_in`). Print the plan, correctness, and GFLOP/s at N, which must be a
multiple of 32 for the default scheduler.

Done when: the SmartScheduler output is correct on GEMVER (odd and even N) and matmul
(`test/test_smart_scheduler.py`), and the plan log is saved. (Don't cite his
`test_matmul_transformer.py`: it can't fail, see Setup.)

**Status (Dec 19): done.** `src/swiftpack/smart/scheduler.py`, `test/test_smart_scheduler.py`
(15 tests), modes `smart` and `matmul`. Plan logs (no timings, same on every machine):
`doc/benchmarks/gemver_images/smart_plan_gemver.txt` and `smart_plan_matmul.txt`. Findings for
Tasks 4–5 (laptop, indicative only; re-check on the 5900X):

- The GEMVER plan is exactly the expected one, all 4 steps APPLIED. Matmul: `ikj`, `prange i`,
  reuse logged, no tiling. Also correct on mvt, a row recurrence (stays serial) and a kernel whose
  loops have different ranges (interchange refused).
- **The result depends on N.** At N = 4096 the SmartScheduler program is at least as fast as
  Baselines 11 and 12. At N = 512 it is slower than Baseline 11, while the same code without
  the `prange` matches Baseline 11. Cause (measured): A is 2 MB at N = 512, so it stays in cache
  between the warm timing calls. The parallel S4 leaves each thread's rows of A in that core's
  L2, and the next call's serial fused S1 + S2 must pull every line back from the other cores.
  At N = 4096, A (128 MB) comes from DRAM either way.
- **Ablation `SmartScheduler(fuse=False)`** (row in the `smart` table): S1 `prange`, S2 `ji`
  serial, S4 `prange`. Faster at N = 512 (S1 and S4 split the rows across threads the same way,
  so A stays in place), slower at N = 4096 (one more pass over A). Fusion trades S1's
  parallelism for one less pass over A. Use this for "is it optimal?": no single plan is best at
  every N, and the scheduler plans from the AST, before N is known. Picking fusion by size needs
  N at schedule time (future work, with privatization of the `x` sum as in Baseline 12).

---

## Task 4: performance evaluation

Mode **`eval`** in `gemver_automation.py`, run at N = 4096 and N = 512. It writes the Markdown table
for the report (fills the template's last table):

| Implementation | GFLOP/s | Time (ms) | Abs speedup | Passes over A | Correct |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Best manual (fastest PASS Numba baseline, computed; not 10, 18 or 20) | | | | | |
| `@swiftpack` default scheduler | | | | | |
| `@swiftpack` best of the provided-pass search (Task 1) | | | | | |
| `@swiftpack` SmartScheduler | | | | | |
| Best library (18_blas; also 10_numpy) | | | | | |
| *Footnote: 20_colmajor (changes the data layout, not a compiler transformation)* | | | | | |

Abs speedup is relative to `0_python_naive`, as in the main table.

- "Best manual" is **computed**, not assumed: the fastest PASS row among the Numba baselines,
  excluding 10 (NumPy), 18 (BLAS) and 20 (data layout). 19 counts: it doesn't change the layout.
- Take the `0_python_naive` time from the same session's `results/gemver_results_N<N>.csv`
  (written by `md` mode). Timing pure Python again at N = 4096 takes minutes.
- Passes over A: `gemver_passes_over_A` for baselines. For the swiftpack rows, count them from
  the transformed code: 4 unfused, 3 with S1+S2 fused.

**Status (Dec 19): done.** `python benchmarks/gemver_automation.py <N> eval` writes
`results/automation_eval_N<N>.md` / `.csv` (the CSV also lists every baseline).

- Every row is timed in the eval session: the baselines in the parent process (same list as the
  main table: `baseline_functions(pw)`, moved to module level in the bench file), the swiftpack
  programs in children after the bounds-checked run. Python 0 comes from
  `results/gemver_results_N<N>.csv`, and the best-search row from
  `results/automation_search_N<N>.csv`; both must come from the same session, so run `md` and
  `search` at that N first (eval prints the CSV's write time, and falls back to "parallel i"
  with a note when the search CSV is missing).
- **Timing noise (found on the laptop).** Numba uses every hardware thread, and its OpenMP
  workers busy-wait. When another program (a browser) takes a core, a parallel call waits a whole
  scheduler time slice for the preempted thread: 0.15 ms becomes about 15 ms, and if more than
  half the calls are hit, the median is 100x too slow. `check_and_time_warm(..., stats=True)`
  now also returns the fastest call. gemver_automation re-times a run whose median is more than
  2x its fastest call (up to 3 attempts), and marks it "(noisy)" if no attempt was quiet.
  `4_parallel_inner` can stay noisy by itself (fork/join per row). On the 5900X: close the
  browser and everything else, and re-run any table that shows "(noisy)".

---

## Task 5 (M4): rewrite `doc/benchmarks/gemver.md`

The current draft is about 6,900 words. Target **about 4,500 words including tables**. Detail moves
to the slides PDF and the code comments. Keep the `matmul.md` order:

1. **Introduction** (~150 words): GEMVER's four stages, the test machine, and a link to the slides
   `doc/benchmarks/gemver_slides.pdf` (already committed: a PDF of "GEMVER Presentation v3").
2. **Code optimization**
   - Kernel analysis (~300): stage table, memory-bound argument, `gemver_ddg.png` with what it
     implies (fusion, parallel loops). One sentence plus a link for `gemver_cfg.png`.
   - Baselines 0–20 (~1,500): one short subsection each (code excerpt, why, result). Group 5–9,
     put 16 in one line, add **20 as "Beyond the compiler: data layout"** (see the rule in
     section 0).
   - IR box (~150): the LLVM IR vs `vfmadd231pd` excerpt from Task 1.
   - Summary table (full at N = 4096, compact at N = 512), roofline, short scalability note (~500).
3. **Automation**
   - Search space (~300): condensed from the draft. Drop the long seed-replay discussion; keep the
     legality-pruning table and one paragraph.
   - Provided transformations on GEMVER (~400): Task 1 table, written as
     **Description / Legality / Result** per pass (this fills the template's
     "Transformation 1 / Legality: TODO"). Root causes 1–7 in short bullets.
   - New transformations (~400): `OnNest`, `UnrollWithRemainder`, `LoopFusion` with its legality
     rule and the GEMVER examples (legal after the exchange, illegal before).
   - Scheduler (~400): what upstream's scheduler does and why it fails on GEMVER (the N = 129
     crash), the SmartScheduler rules, the plan it prints for GEMVER, the matmul check.
   - Performance evaluation (~150): Task 4 table and two or three sentences on the gap to the best
     manual version (privatization and unroll-and-jam are what it lacks).
4. **Limitations and future work** (~150): privatization for the fused parallel loop,
   reduction-aware fusion (S2 + S3, column panels), real tiling (strip-mine plus an interchange
   that also swaps the ranges), autotuning, an upstream DDG fix.
5. **How to reproduce**: the commands from Task 7.

Use the existing 5900X numbers as placeholders and mark every number that Task 7 must refresh with
`<!-- 5900X -->`. Laptop numbers must never appear in the final report.

Also:
- `README.md`: add a short "Benchmark reports" block that links `doc/benchmarks/gemver.md` and
  `doc/benchmarks/gemver_slides.pdf` (the professor asked for the PowerPoint PDF linked from the
  README).
- Check that every image link renders on GitHub (relative paths from `doc/benchmarks/`).

**Status (Dec 20): done.** `doc/benchmarks/gemver.md` rewritten in the order above.

- Size: about 4,600 words of text, tables and code (`wc -w` gives 5,400, because it counts every
  `|` of the tables; the old draft was 6,933 by the same count).
- Every number from a run carries `<!-- 5900X: <mode> -->`, naming the run that refreshes it
  (`grep -n "<!-- 5900X" doc/benchmarks/gemver.md`). Numbers never measured on the 5900X
  (the provided-pass table, the search best, the swiftpack eval rows, matmul) are written `TBD`.
  One claim is marked `check`: the N = 512 vs 4096 ablation (`4096 smart`, `512 smart`).
- Baseline 20's rows (both N) come from the Dec 1 charts; the other placeholders are the old
  draft's 5900X numbers. No laptop numbers are in the report.
- All 13 image and file links resolve from `doc/benchmarks/` and are tracked by git.
- `README.md` has a "Benchmark reports" block (report and slides).
- `eval` now also prints the SmartScheduler's rank among the random-search programs and its two
  nearest knob points (serial `S1+S2, 1 row/step`, and outer-parallel), read from
  `results/random_search_N<N>_all.csv`. Run `<N> random --budget 1000` first; without that CSV it
  prints the command instead.

---

## Task 6: draft upstream issues (Bart files them)

Write them in a local, untracked file `issue_drafts.md` (not committed). Short and reproducible,
each with a minimal code snippet:

1. `LoopUnrolling` has no remainder loop: out-of-bounds writes and heap corruption when N % factor
   != 0 (GEMVER, N = 130, factor 4; the default scheduler at N = 129).
2. `ddg.py` matches array accesses by subscript text: misses `A[i, j]` → `A[j, i]` dependences,
   merges separate nests that reuse loop names, and has no WAR edges (two of its own tests fail).
3. Passes select loops by name across the whole function. Suggest a nest selector like `OnNest`.
4. `test/test_matmul_transformer.py` can never fail: the kernel reads `B` instead of `B_in`, so
   every schedule raises a Numba `TypingError`, and `except Exception: pass` hides it. Suggest
   `B_in`, and catching only the expected exceptions.
5. `LoopExchange.apply` swaps the loop variable names but not the `range(...)` bounds: wrong
   code when the two ranges differ (snippet: `range(A.shape[0])` / `range(B.shape[1])`).
6. `LoopTiling` only strip-mines, so the iteration order doesn't change. The doc says tiling
   combines strip-mining and loop permutation.
7. `LocalValueNumbering` blocks `LoopParallelism`: LVN rewrites every statement as
   `tmp = expr; target = tmp`, and the DDG treats the scalar `tmp` as a dependence carried by the
   outer loop (distance (1, 1), `<`), so `LoopParallelism(i)` becomes ILLEGAL. Numba privatizes
   such scalars in a `prange`, so it is a false positive. It is also why the default scheduler
   (LVN first) never parallelizes. Found by the `search` mode: "parallel i" is the fastest PASS
   program, while "LVN, parallel i" is skipped as ILLEGAL.
8. Smaller ones, in one issue:
   - The pipeline prints APPLIED when a pass changed nothing (`LoopUnrolling` on a `prange`
     loop).
   - `LoopUnrolling` ignores the step (`var + k` instead of `var + k * step`).
   - `LoopParallelism.check_legality` always prints every DDG edge.
   - `AutoTileAndParallelizeScheduler` asks for `LoopParallelism(k)` (its comment says "loop
     'i'"), which is ILLEGAL on matmul, so the default scheduler never parallelizes.

Each issue should end with the footer
`Generated by [Claude Code](https://claude.ai/code)` under a `---` line, since the text is drafted
by Claude Code.

**Status (Dec 20): drafted.** `issue_drafts.md` has the 8 issues above. It is listed in
`.git/info/exclude`, so `git status` never shows it.

- Every snippet was run on upstream `main` @ 5b3a2ee (the professor's files on `gemver-final` are
  identical to it). The outputs in the drafts are the real outputs.
- New facts found while writing them:
  - Issue 2 is worse than "missed edges": `LoopParallelism` accepts a prefix sum
    (`x[i] += x[i - 1]`), and the `prange` version gives wrong results.
  - Issue 7's root cause is wider than LVN: any scalar written and then read in the same iteration
    gets distance 1, so a hand-written temporary also blocks `LoopParallelism`. LVN leaves
    matmul's `C[i, j] += ...` alone, so on matmul only the `k` (issue 8.4) blocks the default
    scheduler. With `i`, all five steps apply and the result is correct (at N = 256).
  - Issue 4: with `B_in`, all 216 distinct schedules of the matmul test pass, and none raises.
- Before filing: open the PR, replace `#PR` in the drafts with its number, and file one issue per
  `##` section (the heading without its number is the title).

---

## Task 7: back on the 5900X (Bart)

```bash
git pull
# close everything else; same session for all runs
python benchmarks/gemver_numba_bench.py 4096 md
python benchmarks/gemver_numba_bench.py 512 md
python benchmarks/gemver_numba_bench.py 4096 breakdown
python benchmarks/gemver_numba_bench.py scale
python benchmarks/gemver_numba_bench.py 512 asm
python benchmarks/gemver_numba_bench.py 4096 random --budget 1000   # all 700 programs (~9 min); ranks the SmartScheduler
python demos/run_roofline.py benchmarks/gemver_numba_bench.py --n 4096 --all
python benchmarks/matmul_numba_bench.py 512 results/matmul_512.png  # his best manual matmul number on this machine
python benchmarks/gemver_automation.py 512 matmul                   # SmartScheduler vs his default scheduler on matmul
python benchmarks/gemver_automation.py 4096 passes
python benchmarks/gemver_automation.py 4096 search
python benchmarks/gemver_automation.py 4096 smart
python benchmarks/gemver_automation.py 512 smart                    # the N = 512 cache effect (Task 3 status)
python benchmarks/gemver_automation.py 512 search                   # eval reads the best schedule from it
python benchmarks/gemver_automation.py 4096 eval                    # needs 4096 md, search and random (above)
python benchmarks/gemver_automation.py 512 eval
python benchmarks/gemver_automation.py 512 ir
```

Then have Claude Code replace every number marked `<!-- 5900X: <mode> -->` in `gemver.md` from the
output of that mode, fill every `TBD`, verify the claim marked `check`, and regenerate the figures.
Remove the markers only after the refresh.

## Pull request checklist (upstream: `SwiftWare-Lab/swiftpack`, from `gemver-final`)

- [ ] `git rm HANDOFF_gemver_final.md` and `git rm .vscode/settings.json` (personal files).
- [ ] Not in the diff: `issue_drafts.md`, `CLAUDE.md`, `results/`, `asm/`.
- [ ] None of the professor's files modified (`git diff upstream/main --stat`: only new files, plus
      the GEMVER lines in `doc/index.md`, `mkdocs.yml` and `README.md`).
- [ ] `.gitignore`: it currently adds 20 lines to upstream's, some personal (`CLAUDE.md`,
      `.claude/`, `*hand-off.md`, "files to be removed"). For the PR, keep only `results/`,
      `asm/` and `demos/roofline_output/` (mention them in the PR text), or revert it to
      upstream's. Keep the personal lines in `.git/info/exclude` instead.
- [ ] `src/swiftpack/smart/__init__.py` is in the diff, and `pip install -e .` then
      `python -c "from swiftpack.smart import SmartScheduler"` works.
- [ ] `python benchmarks/gemver_numba_bench.py 512 doc/gemver_numba_bench_512.png` works
      headless (his `run_bench.sh` style).
- [ ] Every number in `gemver.md` is from the 5900X session; the report is about 4,500 words.
- [ ] Decide: include `src/swiftpack/smart/` (recommended) or leave it in the fork and say so in
      the report.
- [ ] Open the PR, then file the issues from Task 6.

---

## Appendix A: probe script (Dec 19)

```python
import ast, textwrap, sys, io, contextlib
import numpy as np
from numba import njit, prange
from swiftpack.compiler import TransformationPipeline
from swiftpack.scheduler import Scheduler, AutoTileAndParallelizeScheduler
from swiftpack import LocalValueNumbering, LoopExchange, LoopTiling, LoopParallelism, LoopUnrolling
from swiftpack.ddg import generate_ddg

SRC = '''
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

def ref(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
    A += np.outer(u1, v1) + np.outer(u2, v2)
    x += beta * A.T @ y
    x += z
    w += alpha * A @ x

def inputs(n, seed=0):
    r = np.random.default_rng(seed)
    return (1.5, 1.2, r.random((n, n)), *[r.random(n) for _ in range(8)])

class Fixed(Scheduler):
    def __init__(self, plan): self.plan = plan
    def schedule(self, tree): return self.plan

def run(plan, label, ns=(512, 129)):
    tree = ast.parse(textwrap.dedent(SRC))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = TransformationPipeline(Fixed(plan)).execute(tree)
    log = [l for l in buf.getvalue().splitlines() if l.startswith('[Pipeline]')]
    ast.fix_missing_locations(out)
    g = {'prange': prange, 'np': np}; loc = {}
    exec(compile(out, '<sp>', 'exec'), g, loc)
    fn = njit(parallel=True, fastmath=True)(loc['gemver'])
    res = []
    for n in ns:
        a = inputs(n); b = tuple(np.copy(t) if isinstance(t, np.ndarray) else t for t in a)
        fn(*a); ref(*b)
        ok = all(np.allclose(p, q, rtol=1e-5, atol=1e-5) for p, q in zip(a[2:], b[2:]))
        res.append(f"N={n}:{'PASS' if ok else 'FAIL'}")
    print(f"\n=== {label}: {' '.join(res)}")
    for l in log: print('  ', l)
    if '--src' in sys.argv: print(textwrap.indent(ast.unparse(out), '    | '))

if __name__ == '__main__':
    ddg = generate_ddg(ast.parse(textwrap.dedent(SRC)))
    for u, v, d in ddg.edges(data=True):
        print(f"  {u}->{v} {d['dep_type']} {d['variable']} dist={d['distance_vector']}")
    run(AutoTileAndParallelizeScheduler().schedule(None), "default scheduler")
    # Run each single-pass case in its own process: a corrupted heap aborts later runs.
```

(The probe uses random inputs. The automation uses `initialize_gemver`, the bench's PolyBench data.)

## Appendix B: local `CLAUDE.md` for the laptop (gitignored, do not commit)

```markdown
# CLAUDE.md
- Course: ECE 752 (McMaster). Student: Bart Kowal. Fork of the professor's swiftpack.
- Branch: gemver-final. Task list: HANDOFF_gemver_final.md (delete before the upstream PR).
- Main files: benchmarks/gemver_numba_bench.py (baselines 0-20), benchmarks/gemver_automation.py
  (swiftpack automation), src/swiftpack/smart/ (our passes and SmartScheduler),
  doc/benchmarks/gemver.md (the report).
- Never edit the professor's files (src/swiftpack/*.py outside smart/, test/*, demos/*,
  doc/compiler/*, matmul.md, run_bench.sh).
- Do not rewrite the comments of baselines 0-12 unless they are wrong. Bart wrote them.
- New code comments: short "# - ..." bullets: what changed, why, expected result.
- Every kernel updates A, x, w in place and must pass the NumPy check (rtol=atol=1e-5).
  Test odd N (37, 129). Use NUMBA_BOUNDSCHECK=1 for correctness runs: any exception or
  non-zero exit counts as a failure (inside prange it raises SystemError, not IndexError).
  Never time with bounds checking on.
- Baseline 20 (A by columns) changes the data layout: keep it in the bench and the report,
  never in the search space, the scheduler, or the "best manual" row.
- Final numbers come only from the 5900X (12 cores, AVX2, 32 MB L3 per CCD). Laptop numbers
  are for development only.
- Keep explanations simple. The professor asks about loop order, reuse, why an optimization
  is placed where it is, and whether a version is optimal.
```
