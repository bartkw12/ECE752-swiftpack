# Claude Code hand-off: GEMVER automation (fusion + smarter scheduler) and final report

Give this whole file to Claude Code on Bart's Linux laptop, opened in the `ECE752-swiftpack` repo.
It is self-contained. **Delete this file before opening the upstream pull request** (Task 7).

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

```bash
git clone https://github.com/bartkw12/ECE752-swiftpack.git
cd ECE752-swiftpack
git checkout -b gemver-final origin/claude/project-thread-usoz70
git push -u origin gemver-final            # work and push here from now on

python3 -m venv .venv && source .venv/bin/activate
pip install -e . && pip install -r requirements.txt threadpoolctl
sudo apt install graphviz                  # the `dot` binary, needed by cfg.py rendering

python -m pytest -q test/test_ddg.py test/test_cfg.py
python benchmarks/gemver_numba_bench.py 64 /tmp/g64.png    # all rows should say PASS
```

Known upstream test failures (not ours): `test_war_dependency` and
`test_array_subscript_dependencies` fail because `ddg.py` never creates WAR edges. The two
`test_cfg.py` tests fail if the graphviz `dot` binary is missing. Don't run the full
`test_matmul_transformer.py` (500 schedules) on every change. Run it once at the end of Task 3 to
show his matmul path is untouched.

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

Also checked: LVN on a fused S1+S2 body stays correct (it keys whole right-hand sides, so it does
not reuse a stale `A[r, c]`). Keep verifying after every pass anyway.

Watch-outs:

- `@swiftpack` uses `inspect.getsource`, so kernels must be defined at module level in a `.py` file.
- `swiftpack(..., **njit_kwargs)`: passing any njit kwarg **replaces** the default
  `{"parallel": True, "fastmath": True}`. Pass both explicitly.
- For every correctness run use `NUMBA_BOUNDSCHECK=1` (or `njit(boundscheck=True)`) so an
  out-of-bounds write raises `IndexError` instead of corrupting memory, and run each schedule in a
  **subprocess** so one crash doesn't kill the whole search.

---

## Task 1 (M1): the provided passes on GEMVER

New script **`benchmarks/gemver_automation.py`**. Don't name it `*_bench.py`, because
`demos/run_roofline.py` runs every `benchmarks/*_bench.py`. Import helpers from
`gemver_numba_bench.py` (`initialize_gemver`, `gemver_numpy_reference`, `check_and_time_warm`,
`gemver_flop_count`, `ALPHA`, `BETA`, `measure_bandwidth`, the baseline kernels for comparison).
The input kernel is the plain PolyBench loop nest (same loops as Baseline 1), written once at
module level. Modes (same CLI style as the bench file: `N` then a mode word):

1. `passes`: each provided pass alone, plus the default scheduler. Record the pipeline log
   (APPLIED / ILLEGAL per step), correctness at N = 129 and N = 512 with bounds checking in a
   subprocess (PASS / FAIL / CRASH), then warm time at N (only for PASS). Output: Markdown table
   and CSV in `results/`.
2. `search`: a combinatorial search over the **provided** passes only, in the style of
   `test/test_matmul_transformer.py::CombinatorialScheduler`. Dimensions: exchange {none, (i,j)}
   x tile {none, i, j} x tile size {16, 32, 64} x parallel {none, i, j} x unroll {none, (i,4),
   (j,4)} x LVN {on, off}. Report how many are illegal, wrong or crash, and the best legal and
   correct one. This gives the "best `@swiftpack` with his passes" number.
3. `graphs`: figures for the report, forced into `doc/benchmarks/gemver_images/`:
   - `gemver_ddg_upstream.png`: `swiftpack.ddg.visualize_ddg` on GEMVER. Point out the missing
     S1 → S2 and S3 → S4 edges.
   - `gemver_ddg.png`: the correct **stage-level** dependence graph from our own analysis (Task 2,
     `smart/deps.py`). Nodes S1–S4, edges labeled with array, type and distance or direction:
     S1 → S2 on `A` (distance 0 element-wise after S2's exchange: fusable), S2 → S3 on `x`,
     S3 → S4 on `x` (S4 needs all of x: blocks fusion), S1 → S4 on `A`, self-edges for the `x` and
     `w` sums (carried by the inner loop: why that loop can't be parallel). Draw it with graphviz.
   - `gemver_cfg.png`: `swiftpack.cfg.ast_to_cfg_dict` + `render_cfg_from_dict` on GEMVER (one
     figure is enough).
4. `ir`: LLVM IR vs assembly for `gemver_opt_flags_3` (fastmath). Use `fn.inspect_llvm()` and
   `fn.inspect_asm()` for the compiled signature and extract the S4 inner loop. Look for
   `fadd fast <4 x double>`, `fmul fast <4 x double>` or `@llvm.fma.v4f64` in the IR, and
   `vfmadd231pd ... ymm` in the asm. **Report what is actually there.** If the IR shows separate
   `fmul fast` and `fadd fast` and the asm shows `vfmadd231pd`, say that the backend fused them
   (fastmath allows contraction). Do the same for `gemver_numba_1` (no fastmath): expect a scalar
   `fadd double` chain. Write a short excerpt (10–20 lines each) to
   `doc/benchmarks/gemver_images/gemver_ir_excerpt.txt` for the report.

Done when: the `passes` table, the `search` summary, the three figures and the IR excerpt are
committed.

---

## Task 2 (M2): new passes in `src/swiftpack/smart/`

All classes subclass `swiftpack.transformation.Transformation` (`check_legality(tree, **kw)` and
`apply(tree, **kw)`) so they run in his `TransformationPipeline` unchanged.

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
   - `carried_loops(nest)`: for each write, a loop whose variable does not appear in the write's
     subscripts carries a dependence (a reduction or output dependence, e.g. `x[i]` inside loop
     `j`). Pairs of accesses to the same array with `var + c` subscripts give distance vectors.
     Unknown means carried.
   - `can_interchange(nest, order)`: legal iff no distance or direction vector becomes
     lexicographically negative after the permutation.
   - `can_fuse(nest_a, nest_b, depth)`: see the spec in item 3.
   - `stage_graph(func)`: the stage-level dependence graph used for the `gemver_ddg.png` figure.
3. **`loop_fusion.py`**: `LoopFusion(Transformation)`, kwargs `nests=(k, k+1)` and `depth` (1 = fuse
   the outer loops only, 2 = fuse two perfectly nested levels).
   - Structural checks: the two nests are adjacent; at each fused level the `range(...)` arguments
     are identical (compare with `ast.dump`); for `depth = 2` both nests are perfectly nested.
   - **Legality spec.** Map nest b's loop variables to nest a's by position (outer to outer,
     inner to inner) up to `depth`. For every pair of accesses (s in a, t in b) to the same array,
     where at least one is a write:
     - If every subscript dimension of s and t is `same fused var + const`, the element touched by a
       at fused iteration I is touched by b at iteration I + d. **Legal iff d is lexicographically
       >= 0** (b never touches it before a has).
     - If a dimension of s or t uses a variable that is not fused (an inner loop beyond `depth`),
       the access spans many fused iterations: direction unknown, so **illegal** (unless both
       accesses are reads).
     - If dimensions pair different vars (`A[i, j]` vs `A[j, i]` after renaming), some pairs meet
       at a negative distance, so **illegal**.
     - Anything unknown: **illegal**.
   - Expected on GEMVER (unit tests in `test/test_smart_fusion.py`, a new file):
     - S1 (`ij`) + S2 **after** exchanging S2 to `ji`: legal at depth 2 (S2 reads `A[j, i]`, which
       becomes `A[r, c]`, the same element S1 wrote, d = 0). Result = Baseline 11's loop.
     - S1 + S2 **before** the exchange: illegal (transposed access).
     - S2 or S3 + S4: illegal (S4 row i reads every `x[j]`).
     - S2 (`ji`) + S3 at depth 1: illegal under this strict test (S3 reads `x[r]` while S2 keeps
       adding to it in later rows). Mention in the report that a reduction-aware test could allow it.
   - `apply`: rename b's fused variables to a's in b's body, then concatenate the bodies at the
     fused level.
4. **`loop_unroll_safe.py`**: `UnrollWithRemainder(Transformation)`, same kwargs as his
   `LoopUnrolling` plus `nest`. Main loop up to `stop - (stop - start) % factor`, then a remainder
   loop with the original body. This fixes root cause 2 (test N = 129, 130 with bounds checking).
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

Rules, in this order:

1. **Loop order (stride-1 innermost).** Arrays are row-major (C order), so the loop variable in an
   access's last subscript dimension should be the innermost loop. For each nest, score each legal
   permutation by the accesses to arrays with 2 or more dimensions that become stride-1 (vectors
   count much less). Pick the best. Ties: keep the original, or prefer the order whose outermost
   loop carries no dependence. Check legality with `deps.can_interchange` **and** his
   `LoopExchange.check_legality` via `OnNest`.
2. **Fusion.** Greedily, left to right: fuse adjacent nests when `can_fuse` holds and both walk
   their shared 2-D array in the same order. On GEMVER: S1 + S2 fused; S3 and S4 not.
3. **Parallelism.** Per nest, parallelize the **outermost** loop that carries no dependence
   (`deps.carried_loops`, cross-checked with his `LoopParallelism.check_legality` via `OnNest`).
   Never parallelize an inner loop (fork/join per row; Baseline 4_parallel_inner is 3.27 vs
   9.79 GFLOP/s serial). Skip 1-D nests that touch only vectors (too little work). On GEMVER the
   fused S1 + S2 stays serial (its outer loop carries the `x` sum; privatization is future work)
   and S4 gets `prange` over `i`.
4. **Tiling only with reuse.** Tile only if some array with 2 or more dimensions has temporal reuse
   inside the nest (a loop variable absent from its subscripts, as `A[i, k]` across `j` in matmul)
   and the nest's data is larger than L2. GEMVER: no reuse, so no tiling (matches Baselines 5–9).
5. **No inner-loop AST unrolling.** LLVM already vectorizes the stride-1 inner loop. Use
   `UnrollWithRemainder` only if a measured test shows a gain. `UnrollAndJam` by 4 on the fused
   nest if the stretch pass exists.
6. **LVN last.** Run his `LocalValueNumbering` after the loop passes, so the analysis sees clean
   code.
7. njit flags: `fastmath=True`; `parallel=True` only if the plan contains a `prange`.

Expected GEMVER plan: exchange nest 1 → fuse nests 0+1 (depth 2) → `prange` on S4's `i` → LVN.
That is Baseline 11 plus a parallel S4. Expect roughly Baseline 11 or better, well above the
default scheduler and BLAS (18), below hand-tuned Baseline 12 and 17b.

Generality checks (short table in the report):

- **matmul** (the professor's kernel): expect `ikj` (C and B stride-1 with `j` inner), `prange`
  over `i`, tiling considered because of reuse. Must stay correct. Compare with his default
  scheduler and his best manual number. Don't tune beyond that.
- *(If time allows)* one or two related PolyBench kernels from `ECE752-polybench-python`
  (`mvt`, `atax`, `bicg`): correct, plus the plan it picked.

**Tie it to the presentation's search space.** The existing `random` mode (7 knobs: loop order,
fastmath, parallel loop, threads, panel width, rows per step, fusion; 36,864 points, 700 legal
programs) stays as it is: it searches our hand-written building blocks, and the report keeps it
(condensed). Map the SmartScheduler's plan onto those 7 knobs (e.g. GEMVER: `ij ji ij`, fastmath on,
fusion S1+S2 by rows, rows per step 1, parallel S4 outer, threads = default) and report where its
program ranks among the 700 timed programs and its share of the best (19.7 GFLOP/s in the Nov run).
Also note which of its decisions match the legality rules the random search used (they should:
same dependence reasoning, now derived from the code instead of written by hand).

Add mode **`smart`** to `gemver_automation.py`: print the plan with reasons, the transformed source
(`ast.unparse`), correctness at N = 129 and N = 512, and time at N.

Done when: the SmartScheduler output is correct on GEMVER (odd and even N) and matmul, the plan
log is saved, and his `test_matmul_transformer.py` still passes (run once).

---

## Task 4: performance evaluation

Mode **`eval`** in `gemver_automation.py`, run at N = 4096 and N = 512. It writes the Markdown table
for the report (fills the template's last table):

| Implementation | GFLOP/s | Time (ms) | Abs speedup | Passes over A | Correct |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Best manual (fastest legal baseline except 20; likely 12_fused_parallel) | | | | | |
| `@swiftpack` default scheduler | | | | | |
| `@swiftpack` best of the provided-pass search (Task 1) | | | | | |
| `@swiftpack` SmartScheduler | | | | | |
| Best library (18_blas; also 10_numpy) | | | | | |
| *Footnote: 20_colmajor (changes the data layout, not a compiler transformation)* | | | | | |

Abs speedup is relative to `0_python_naive`, as in the main table.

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
     "Transformation 1 / Legality: TODO"). Root causes 1–5 in short bullets.
   - New transformations (~400): `OnNest`, `UnrollWithRemainder`, `LoopFusion` with its legality
     rule and the GEMVER examples (legal after the exchange, illegal before).
   - Scheduler (~400): what upstream's scheduler does and why it fails on GEMVER (the N = 129
     crash), the SmartScheduler rules, the plan it prints for GEMVER, the matmul check.
   - Performance evaluation (~150): Task 4 table and two or three sentences on the gap to the best
     manual version (privatization and unroll-and-jam are what it lacks).
4. **Limitations and future work** (~150): privatization for the fused parallel loop,
   reduction-aware fusion (S2 + S3, column panels), autotuning, an upstream DDG fix.
5. **How to reproduce**: the commands from Task 7.

Use the existing 5900X numbers as placeholders and mark every number that Task 7 must refresh with
`<!-- 5900X -->`. Laptop numbers must never appear in the final report.

Also:
- `README.md`: add a short "Benchmark reports" block that links `doc/benchmarks/gemver.md` and
  `doc/benchmarks/gemver_slides.pdf` (the professor asked for the PowerPoint PDF linked from the
  README).
- Check that every image link renders on GitHub (relative paths from `doc/benchmarks/`).

---

## Task 6: draft upstream issues (Bart files them)

Write them in a local, untracked file `issue_drafts.md` (not committed). Short and reproducible,
each with a minimal code snippet:

1. `LoopUnrolling` has no remainder loop: out-of-bounds writes and heap corruption when N % factor
   != 0 (GEMVER, N = 130, factor 4; the default scheduler at N = 129).
2. `ddg.py` matches array accesses by subscript text: misses `A[i, j]` → `A[j, i]` dependences,
   merges separate nests that reuse loop names, and has no WAR edges (two of its own tests fail).
3. Passes select loops by name across the whole function. Suggest a nest selector like `OnNest`.

Each issue should end with the footer
`Generated by [Claude Code](https://claude.ai/code)` under a `---` line, since the text is drafted
by Claude Code.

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
python demos/run_roofline.py benchmarks/gemver_numba_bench.py --n 4096 --all
python benchmarks/gemver_automation.py 4096 passes
python benchmarks/gemver_automation.py 4096 search
python benchmarks/gemver_automation.py 4096 smart
python benchmarks/gemver_automation.py 4096 eval
python benchmarks/gemver_automation.py 512 eval
python benchmarks/gemver_automation.py 512 ir
```

Then have Claude Code replace every `<!-- 5900X -->` number from these outputs and regenerate the
figures.

## Pull request checklist (upstream: `SwiftWare-Lab/swiftpack`, from `gemver-final`)

- [ ] `git rm HANDOFF_gemver_final.md` and `git rm .vscode/settings.json` (personal files).
- [ ] Not in the diff: `issue_drafts.md`, `CLAUDE.md`, `results/`, `asm/`.
- [ ] None of the professor's files modified (`git diff upstream/main --stat`: only new files, plus
      the GEMVER lines in `doc/index.md`, `mkdocs.yml` and `README.md`).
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
  Test odd N (37, 129). Use NUMBA_BOUNDSCHECK=1 for correctness runs.
- Baseline 20 (A by columns) changes the data layout: keep it in the bench and the report,
  never in the search space, the scheduler, or the "best manual" row.
- Final numbers come only from the 5900X (12 cores, AVX2, 32 MB L3 per CCD). Laptop numbers
  are for development only.
- Keep explanations simple. The professor asks about loop order, reuse, why an optimization
  is placed where it is, and whether a version is optimal.
```
