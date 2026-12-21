# GEMVER example

<!-- Numbers marked "5900X" are refreshed from the Task 7 runs; "TBD" = not measured on the 5900X yet. -->

GEMVER is a PolyBench linear-algebra kernel: two rank-1 updates (BLAS GER) followed by two
matrix-vector products (GEMV). For an `N x N` matrix `A` and vectors `u1, v1, u2, v2, w, x, y, z`
it runs four stages in order:

```
S1:  A = A + u1 v1^T + u2 v2^T      (update every element of A)
S2:  x = x + beta * A^T y           (matrix-vector product with A transposed)
S3:  x = x + z                      (vector add)
S4:  w = w + alpha * A x            (matrix-vector product)
```

As in `matmul.md`, Part 1 optimizes the code by hand (`../../benchmarks/gemver_numba_bench.py`,
Baselines 0-20) and Part 2 automates it with `swiftpack` (`../../benchmarks/gemver_automation.py`
and our passes in `../../src/swiftpack/smart/`). Every version updates `A`, `x` and `w` in place
and is checked against NumPy (`rtol = atol = 1e-5`). All numbers come from an AMD Ryzen 9 5900X.
More figures are in the slides: [gemver_slides.pdf](gemver_slides.pdf).

## Code optimization

### Kernel analysis

GEMVER is **memory-bound**. It does about 10 FLOPs per element of `A`, but the plain code moves
`A` through memory four times (S1 reads and writes it, S2 and S4 read it again): 0.31 FLOP/byte.
One core can do about 73 GFLOP/s but stream only about 37 GB/s, so it would need about 2 FLOP/byte
to keep busy. A good first estimate is **time = passes over A x time per pass** (about 3.5 ms at
`N = 4096`, where `A` is 134 MB). <!-- 5900X: roofline --> Every optimization below either makes a
pass as fast as memory allows (stride-1 access, SIMD) or removes a pass (fusion).

| Stage | FLOPs | Bytes of A moved | FLOP/byte | Depends on |
| :--- | :--- | :--- | :--- | :--- |
| S1 | 4N² | 16N² (read + write) | 0.25 | nothing: every element is independent |
| S2 | 3N² | 8N² (read) | 0.375 | the new `A` from S1 |
| S3 | N | none (3 vectors) | - | all of S2 |
| S4 | 3N² | 8N² (read) | 0.375 | the **final** `x`, so all of S1-S3 |

The dependence graph decides which loops can be reordered, fused or run in parallel. It comes from
our own analysis (`smart/deps.py`, Part 2), because upstream's `ddg.py` misses the edges that
matter:

![GEMVER stage dependence graph](gemver_images/gemver_ddg.png)

- **S1 -> S2 (blue):** S2 reads `A[j, i]`, the transpose of what S1 writes. Once S2's loops are
  interchanged, both walk `A` by rows and touch the same element in the same iteration: fusable.
- **S3 -> S4 (red):** row `i` of S4 reads every `x[j]`, and `x` is final only after the last row
  of S2. Whole rows of S4 cannot join the earlier stages.
- **Self-edges:** S2 and S4 are sums carried by the inner loop `j`, so `j` cannot be parallel;
  `i` can. S1 carries nothing.

The control-flow graph (`swiftpack.cfg`) is simply four loop nests in a row, each body one basic
block: [gemver_cfg.png](gemver_images/gemver_cfg.png).

### 0- naive baseline

The PolyBench loops, run by the Python interpreter. Part 2 starts from the same code.

```python
def gemver_python_0(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
    n = A.shape[0]
    for i in range(n):                       # S1
        for j in range(n):
            A[i, j] = A[i, j] + u1[i] * v1[j] + u2[i] * v2[j]
    for i in range(n):                       # S2
        for j in range(n):
            x[i] = x[i] + beta * A[j, i] * y[j]
    for i in range(n):                       # S3
        x[i] = x[i] + z[i]
    for i in range(n):                       # S4
        for j in range(n):
            w[i] = w[i] + alpha * A[i, j] * x[j]
```

It runs at 0.007 GFLOP/s (22.6 s at `N = 4096`) and is the reference for "Abs Speedup".
<!-- 5900X: 4096 md -->

### 1- numba optimized

The same code with `@njit`: about 200x faster (1.5 GFLOP/s). <!-- 5900X: 4096 md --> Two problems
remain. S2 reads `A[j, i]` with `j` inner, so it walks **down a column** of the row-major matrix
and uses one double of every 64-byte cache line. And S2 and S4 are sums, which LLVM may not reorder
without permission, so there is no SIMD.

### 2- loop exchange

`A` is stored by rows, so the inner loop should move along a row. S1 and S4 index `A[i, j]` and
need `j` inner; S2 indexes the transpose `A[j, i]` and needs `i` inner. The best order is `ij ji ij`:

```python
for j in range(n):                       # S2 as ji: i inner, along row j of A
    for i in range(n):
        x[i] = x[i] + beta * A[j, i] * y[j]
```

The new inner loop also has independent iterations, so LLVM vectorizes it even without fastmath:
4.4x faster than Baseline 1. The `search` mode measures all 8 orders (`N = 4096`, GFLOP/s):
<!-- 5900X: 4096 search -->

| S1 S2 S4 | fastmath off | fastmath on | Stages that read A along rows |
| :--- | :--- | :--- | :--- |
| ij ji ij | 6.34 | 9.90 | S1 S2 S4 |
| ij ji ji | 1.60 | 1.60 | S1 S2 |
| ij ij ij (PolyBench) | 1.44 | 1.52 | S1 S4 |
| ji ij ji | 0.53 | 0.53 | none |
| other 4 orders | 0.71-1.16 | 0.73-1.21 | one or two |

Only the order where **all three** stages read along rows is fast: one stage that walks columns
costs about 100 ms by itself and sets the time.

### 3- compiler flags

`fastmath=True` lets LLVM reorder the S4 sum `w[i] + A[i,0]*x[0] + A[i,1]*x[1] + ...`: it keeps
partial sums in AVX2 registers and uses fused multiply-add (FMA). The gain is 1.5x at `N = 4096`
and 2.5x at `N = 512`, where `A` is in cache. <!-- 5900X: 4096 md, 512 md -->

**LLVM IR vs assembly** (S4's inner loop, `python benchmarks/gemver_automation.py 512 ir`; full
excerpt in [gemver_ir_excerpt.txt](gemver_images/gemver_ir_excerpt.txt)). <!-- 5900X: 512 ir -->
With fastmath the IR keeps four `<4 x double>` partial sums, with separate multiplies and adds:

```llvm
vector.body:
  %vec.phi = phi <4 x double> [ %10, %vector.ph ], [ %23, %vector.body ]   ; 1 of 4 partial sums
  %15 = fmul fast <4 x double> %wide.load, %broadcast.splat
  %19 = fmul fast <4 x double> %15, %wide.load13
  %23 = fadd fast <4 x double> %19, %vec.phi
```

The assembly has no separate add: the backend contracted each `fmul` + `fadd` into one FMA, which
fastmath allows. Each iteration handles 16 doubles in 4 `ymm` registers:

```asm
.LBB0_7:
	vmulpd	-96(%rbx,%r15,8), %ymm1, %ymm6
	...                                          ; 3 more vmulpd
	vfmadd231pd	(%rcx,%r15,8), %ymm6, %ymm2
	...                                          ; 3 more vfmadd231pd
	addq	$16, %r15
	cmpq	%r15, %r11
	jne	.LBB0_7
```

Without fastmath (Baseline 1) the IR is a scalar `fadd double` chain that stores `w[i]` after every
element (`vaddsd`, then `vmovsd` to memory).

### 4- parallelism

Parallel rows (`prange` over `i`) are legal for S1 and S4, but not for S2 in its fast `ji` order:
with `j` outer, every thread adds into all of `x` (a race). So 4_parallel_rows runs S2 in the
strided order, and 4_parallel_inner keeps the fast order with `prange` on the inner loop, which
starts a parallel region per row. Neither beats serial Baseline 3 (7.9 and 3.3 vs 9.8 GFLOP/s). The
real limit is bandwidth: with every core the machine reads and writes `A` at 37.9 GB/s, hardly more
than the 36.4 GB/s of one core. <!-- 5900X: 4096 md, roofline -->

### 5- loop tiling (5-9, 15)

Baselines 5-9 port matmul's blocking (32x32 tiles, `np.dot` tiles, tile copies, two levels, no
temporaries); 15 adds a 4-row micro-kernel in each tile. All run at 7.9-8.4 GFLOP/s, below Baseline
3. <!-- 5900X: 4096 md --> Tiling pays off when a tile in cache is used many times. In matmul each
element of `A` is used `N` times; in GEMVER **once per stage**, so a tile has nothing to keep.

### 10- numpy

```python
A += np.outer(u1, v1) + np.outer(u2, v2)
x += beta * np.dot(A.T, y)
x += z
w += alpha * np.dot(A, x)
```

The `np.dot` calls are fast BLAS, but S1 builds three `N x N` temporaries. For a memory-bound kernel
that traffic costs more than the library saves: 1.4 GFLOP/s, below Baseline 1. <!-- 5900X: 4096 md -->

### 11- loop fusion (stages 1+2)

```python
@njit(fastmath=True)
def gemver_fused_11(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
    n = A.shape[0]
    for i in range(n):
        a1 = u1[i]
        a2 = u2[i]
        c = beta * y[i]
        for j in range(n):
            a = A[i, j] + a1 * v1[j] + a2 * v2[j]   # S1
            A[i, j] = a
            x[j] += c * a                           # S2 uses the new value right away
    ...                                             # S3, then S4 as a row sum
```

S2 for row `i` needs only row `i` of the new `A`, and its additions into `x[j]` can happen in any
row order. So S1 and S2 share one pass: 4 -> 3 passes, 1.27x over Baseline 3 at `N = 4096` (the
ideal is 4/3). S4 cannot join: it needs the final `x`. Time follows the passes: in the per-stage
breakdown ([figure](../gemver_breakdown_4096.png)) S1 takes 45% of Baseline 3's time, and fused
S1+S2 costs a little less than S1 alone. <!-- 5900X: 4096 md, 4096 breakdown -->

### 12- fusion + parallel

Every row adds into all of `x`, so each thread gets a **private partial `x`**
(`partial[t, j] += c * a`), and the copies are summed afterwards (privatization). At `N = 4096`
this is 1.47x serial 11 with 24 threads (18.3 vs 12.4 GFLOP/s), the fastest row of the table; the
thread sweep gives 22.0 GFLOP/s at 8 threads, because once memory is busy, more threads get in each
other's way. <!-- 5900X: 4096 md, 4096 threads -->

### 16- hoisting check

Baseline 11 without the hand hoisting runs at the same speed: LLVM hoists `u1[i]` and `beta*y[i]`
by itself (`asm` mode). So the un-hoisted code that Part 2 generates does not need it either.

### 17- micro-kernel on fused code (unroll-and-jam)

Baseline 11 with the **outer** loop unrolled by 4 and the copies merged ("jammed") into one inner
loop:

```python
for j in range(n):
    v1j = v1[j]                          # loaded once for 4 rows
    v2j = v2[j]
    r0 = A[i, j] + a10 * v1j + a20 * v2j
    ...                                  # r1, r2, r3 for rows i+1 .. i+3
    xout[j] += c0 * r0 + c1 * r1 + c2 * r2 + c3 * r3   # x[j] once per 4 rows
```

LLVM unrolls the inner loop itself but never merges rows. **17b** passes the start row as an
argument instead of the constant `0`: with a constant, LLVM hoists its run-time "do the 4 rows
overlap?" check out of the row loop, where it fails, and the scalar fallback runs every time. 17b
is the fastest serial version: 15.5 GFLOP/s, 96% of the 3-pass memory limit. <!-- 5900X: 4096 md -->

### 18- optimized baseline (BLAS)

The "`np.dot` of GEMVER": SciPy's OpenBLAS (one thread), in place, with no temporaries:

```python
At = A.T                                 # column-major view of A, no copy
blas.dgemm(1.0, V, U, beta=1.0, c=At, trans_b=1, overwrite_c=1)  # S1: A += [u1 u2][v1 v2]^T
blas.dgemv(beta, At, y, beta=1.0, y=x, overwrite_y=1)            # S2: x += beta A^T y
x += z                                                           # S3
blas.dgemv(alpha, At, x, beta=1.0, y=w, trans=1, overwrite_y=1)  # S4: w += alpha A x
```

Separate library calls cannot share a pass, so this is 4 passes: 7.2 GFLOP/s, below Baseline 3.
More BLAS threads do not help (bandwidth is the limit). The original PolyBench/C code compiled by
gcc or clang at `-O3 -march=native` runs at 1.3-1.5 GFLOP/s, the same as Numba on the same loops
(Baseline 1), so the speedups here come from the loop transformations, not from leaving Python.
<!-- 5900X: 4096 md, 4096 polybench_c -->

### 19- full fusion by column panels (+ micro-kernel)

Column `j` of S4 needs only `x[j]`, which is final once column `j` has been seen by every row. So
`A` can be walked in column panels: S1+S2 on a panel, S3 on its part of `x`, then S4 on the same
panel while it is still in L3. In theory this is **2 passes**. On this machine it stays below 17b
(19_mk: 11.5 GFLOP/s): cutting rows into short pieces slows the first pass, and the second is not
fully served from L3. <!-- 5900X: 4096 md -->

### Beyond the compiler: changing the data layout (20)

With `A` stored **by columns** (`np.asfortranarray`), a column is contiguous and all four stages
fuse per column:

```python
for j in range(n):
    for i in range(n):
        a = A[i, j] + u1[i] * v1[j] + u2[i] * v2[j]  # S1 on column j
        A[i, j] = a
        s += a * y[i]                                # S2: x[j] = dot product down the column
    xj = x[j] + beta * s + z[j]                      # S3: x[j] is final
    for i in range(n):
        w[i] += alpha * xj * A[i, j]                 # S4's share of column j, from L2
```

That is the 2-pass minimum (`A` is an output). 20_colmajor_mk reaches 21.4 GFLOP/s, the fastest in
this report. <!-- 5900X: 4096 md --> But it is **not a compiler transformation**: `A` belongs to the
caller, and a compiler cannot change its layout. Baseline 20 therefore stays out of the search
space, the scheduler and the "best manual" row. It shows what 2 passes are worth if you own the
layout.

### Summary

The progression ([Figure 1](../gemver_numba_bench_4096.png)): JIT compilation (1); a loop order
that reads `A` along rows in every stage (2), the biggest single gain; fastmath for SIMD sums (3);
parallel loops and tiling (4-9, 15), which do not help without reuse or spare bandwidth; fusion of
S1 and S2, 4 -> 3 passes (11), fastest with privatized threads (12); unroll-and-jam (17b); and
2-pass versions (19, 20), of which only the layout change pays off.

`python benchmarks/gemver_numba_bench.py 4096 md`: <!-- 5900X: 4096 md (rows 20_*: Dec 1 run) -->

| Baseline Implementation | GFLOP/s | Time (ms) | Abs Speedup | Rel Speedup | Passes over A | GB/s | % of peak | Correct |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0_python_naive               |      0.007 |  22638.088 |       1.00x |       1.00x |             4 |     0.0 |        0% | PASS    |
| 1_numba_naive                |      1.459 |    115.013 |     196.83x |     196.83x |             4 |     4.7 |       12% | PASS    |
| 2_order_ij_ij_ij             |      1.458 |    115.102 |     196.68x |       1.00x |             4 |     4.7 |       12% | PASS    |
| 2_order_ij_ji_ij             |      6.385 |     26.276 |     861.55x |       4.38x |             4 |    20.4 |       53% | PASS    |
| 2_order_ji_ji_ji             |      0.753 |    222.716 |     101.65x |       0.12x |             4 |     2.4 |        6% | PASS    |
| 2_order_ji_ij_ji             |      0.534 |    314.293 |      72.03x |       0.71x |             4 |     1.7 |        4% | PASS    |
| 3_fastmath_ij_ji_ij          |      9.794 |     17.131 |    1321.45x |      18.35x |             4 |    31.3 |       81% | PASS    |
| 4_parallel_rows              |      7.937 |     21.139 |    1070.94x |       0.81x |             4 |    25.4 |       65% | PASS    |
| 4_parallel_inner             |      3.270 |     51.309 |     441.21x |       0.41x |             4 |    10.5 |       27% | PASS    |
| 5_blocked_parallel           |      7.953 |     21.097 |    1073.07x |       2.43x |             4 |    25.4 |       65% | PASS    |
| 6_blocked_np_dot             |      8.167 |     20.544 |    1101.94x |       1.03x |             4 |    26.1 |       67% | PASS    |
| 7_blocked_temp_copy          |      7.943 |     21.122 |    1071.75x |       0.97x |             4 |    25.4 |       65% | PASS    |
| 8_two_level_blocked          |      8.354 |     20.084 |    1127.15x |       1.05x |             4 |    26.7 |       69% | PASS    |
| 9_blocked_zero_alloc         |      8.137 |     20.618 |    1097.96x |       0.97x |             4 |    26.0 |       67% | PASS    |
| 10_numpy                     |      1.382 |    121.364 |     186.53x |       0.17x |             4 |     4.4 |       11% | PASS    |
| 11_fused_fastmath            |     12.426 |     13.502 |    1676.66x |       8.99x |             3 |    29.8 |       77% | PASS    |
| 12_fused_parallel            |     18.299 |      9.169 |    2469.02x |       1.47x |             3 |    43.9 |      113% | PASS    |
| 15_tiled_microkernel         |      7.944 |     21.119 |    1071.93x |       0.43x |             4 |    25.4 |       65% | PASS    |
| 16_no_hoist                  |     12.491 |     13.432 |    1685.40x |       1.57x |             3 |    30.0 |       77% | PASS    |
| 17_fused_unroll_jam          |     13.461 |     12.464 |    1816.26x |       1.08x |             3 |    32.3 |       83% | PASS    |
| 17b_unroll_jam_runtime_start |     15.489 |     10.832 |    2089.93x |       1.15x |             3 |    37.2 |       96% | PASS    |
| 17_fused_unroll_jam_par      |     15.252 |     11.001 |    2057.91x |       0.98x |             3 |    36.6 |       94% | PASS    |
| 18_blas                      |      7.156 |     23.446 |     965.55x |       0.47x |             4 |    22.9 |       59% | PASS    |
| 19_fused_panel               |      8.420 |     19.925 |    1136.15x |       1.18x |             2 |    13.5 |       35% | PASS    |
| 19_fused_panel_mk            |     11.461 |     14.639 |    1546.43x |       1.36x |             2 |    18.3 |       47% | PASS    |
| 19_fused_panel_par           |     11.243 |     14.923 |    1517.04x |       0.98x |             2 |    18.0 |       46% | PASS    |
| 20_colmajor                  |     17.319 |      9.687 |    2336.86x |       1.54x |             2 |    27.7 |       71% | PASS    |
| 20_colmajor_mk               |     21.422 |      7.832 |    2890.48x |       1.24x |             2 |    34.3 |       88% | PASS    |
| 20_colmajor_par              |     19.802 |      8.473 |    2671.89x |       0.92x |             2 |    31.7 |       81% | PASS    |

At `N = 512` (`A` = 2 MB, in cache; all rows in [Figure 2](../gemver_numba_bench_512.png)):
<!-- 5900X: 512 md (rows 20_*: Dec 1 run) -->

| Baseline | GFLOP/s | Passes | Baseline | GFLOP/s | Passes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1_numba_naive | 3.26 | 4 | 12_fused_parallel | 31.80 | 3 |
| 2_order_ij_ji_ij | 11.24 | 4 | 17b_unroll_jam_runtime_start | 45.21 | 3 |
| 3_fastmath_ij_ji_ij | 27.54 | 4 | 18_blas | 12.99 | 4 |
| 11_fused_fastmath | 35.29 | 3 | 20_colmajor_mk | 48.02 | 2 |

"Passes over A" is the model count of full reads or writes of `A`. "GB/s" is that count x the size
of `A` / time; "% of peak" compares it with the measured stream bandwidth (38.9 GB/s).
Machine: Ryzen 9 5900X, 12 cores / 24 threads, AVX2, 512 KB L2 per core, 32 MB L3 per 6-core CCD;
Numba 0.67, OpenBLAS on one thread; one session, nothing else running. Times are medians of at
least 9 warm calls: the first call is checked against NumPy, the others repeat on the same arrays,
so `A` stays in cache whenever it fits. <!-- 5900X: 4096 md, session details -->

### Roofline

`python demos/run_roofline.py benchmarks/gemver_numba_bench.py --n 4096 --all`:

![Roofline](../gemver_roofline_4096.png)

Every version sits far left of the ridge point (1.85 FLOP/byte for one core). The roof depends on
the passes: 4, 3 and 2 passes give 11.4, 15.2 and 22.7 GFLOP/s at 36.4 GB/s. **Fusion raises the
roof itself**; 17b reaches 95% of its 3-pass roof. Baseline 12 sits above its roof because S4 only
reads `A`, and all cores read at 54.7 GB/s but read and write at only 37.9. <!-- 5900X: roofline -->

### Scalability

`python benchmarks/gemver_numba_bench.py scale` ([figure](../gemver_scale.png)): while `A` fits in
one CCD's L3 (`N <= 1536`), 17b runs at 34-44 GFLOP/s; from `N = 3072` on, `A` comes from DRAM and
17b runs at 12-18 GFLOP/s, still 1.3-1.8x ahead of Baseline 3. The parallel versions reach 122-144
GFLOP/s while `A` fits in both CCDs' L3, and 11-18 in DRAM: threads pay off in cache, much less in
DRAM. <!-- 5900X: scale -->

## Automation

### Search space

The choices behind Part 1 form a space of 7 knobs: loop order (8), fastmath (2), parallel loop
(none, outer, inner: 3), threads (8), panel width (8), rows per step (4) and fusion (none, S1+S2,
all four: 3). That is **36,864** points, and most break a dependence:

| Points at `N = 4096` | Count | Share |
| :--- | :--- | :--- |
| Illegal: S1 and S2 walk `A` in different orders (cannot fuse) | 12,288 | 33% |
| Illegal: parallel inner loop that is one sum | 5,120 | 14% |
| Illegal: column panels without `ij ji ij` | 4,608 | 13% |
| Illegal: parallel outer loop of S2/S4 `ji` (race) | 4,096 | 11% |
| Legal | 10,752 = 700 different programs | 29% |

A program ignores the knobs it does not use, so the legal points are only 700 programs, built from
the blocks of Baselines 2, 4, 11, 12, 17 and 19. `4096 random --budget 1000` times all of them
([figure](../gemver_random_search_4096.png)). The best is Baseline 12's loop with 8 threads
(19.7 GFLOP/s); the best serial one is 17b's loop. Only 3 programs are within 5% of the best.
<!-- 5900X: 4096 random --budget 1000 --> These legality rules are written by hand; the rest of
Part 2 derives them from the code.

### The provided transformations on GEMVER

A `swiftpack` scheduler returns a list of `(Transformation, kwargs)` steps, and
`TransformationPipeline` checks each step's legality before applying it to the AST.
`python benchmarks/gemver_automation.py 4096 passes` runs each provided pass alone on Baseline 0's
loops. Every program is checked in a child process with `NUMBA_BOUNDSCHECK=1` at `N = 129` and
`512`, so an out-of-bounds write raises (OOB) instead of silently corrupting memory.
<!-- 5900X: 4096 passes -->

| Pass | Description | Legality check | Result on GEMVER | GFLOP/s |
| :--- | :--- | :--- | :--- | :--- |
| none (Baseline 0's loops) | | | | TBD |
| `LoopExchange(i, j)` | swaps two nested loops | no DDG distance vector turns negative | legal, but swaps **every** nest: `ji ji ji`, the slow order | TBD |
| `LoopTiling(i or j, 32)` | strip-mines the loop | no negative distance on it | correct, but the iteration order is unchanged | TBD |
| `LoopUnrolling(i or j, 4)` | copies the body, step 4 | only that the loop exists | **OOB at N = 129** (no remainder loop) | - |
| `LoopParallelism(i)` | `range` -> `prange` | no DDG edge carried by the loop | correct, the only pass that helps | TBD |
| `LoopParallelism(j)` | | | refused (correct: the sums) | - |
| `LocalValueNumbering` | common subexpressions per block | needs the `lvn` directive | correct, no gain; blocks `LoopParallelism` (below) | TBD |
| Default scheduler | LVN, exchange `(j, k)`, tile `i`, unroll `j` by 32, parallel `k` | per step | **OOB at N = 129** | - |

The `search` mode tries every combination of the provided passes (fixed order: LVN, exchange, tile,
unroll, parallel): 252 schedules, 126 different programs. 42 programs pass, 70 are OOB (every
schedule with an unroll) and 14 do not compile (unroll `i`, then parallelize it: a `prange` with
step 4). 126 schedules have a refused step: every "parallel j", and every "parallel i" after LVN.
The best correct program parallelizes `i` and nothing else that matters: TBD GFLOP/s, below serial
Baseline 3. <!-- 5900X: 4096 search -->

Root causes:

1. **Passes select loops by name** across the function, so S2 cannot get its own order.
2. **`LoopUnrolling` has no remainder loop.** Without bounds checking the NumPy check can pass while
   the heap is corrupted: the default scheduler at `N = 129` aborts ("double free or corruption").
3. **`ddg.py` keys accesses by their text**, so `A[i, j]` and `A[j, i]` are unrelated: it misses
   S1 -> S2 and S3 -> S4, merges nests that reuse `i, j`, and has no WAR edges
   ([its graph](gemver_images/gemver_ddg_upstream.png)). For the same reason `x[i]` and `x[i - 1]`
   are unrelated, so `LoopParallelism` accepts a `prange` on a prefix sum (`x[i] += x[i - 1]`),
   which then gives wrong results.
4. **There is no fusion pass**, GEMVER's biggest structural gain.
5. **The scheduler is a fixed list tuned for matmul.**
6. **`LoopExchange` swaps loop names, not `range(...)` bounds:** wrong when the ranges differ.
7. **`LoopTiling` only strip-mines** (same order, so no locality gain); `LoopUnrolling` ignores
   the step.

Also, LVN rewrites every statement as `tmp = expr; target = tmp`, and `ddg.py` sees each scalar
`tmp` as carried by the outer loop. After LVN, `LoopParallelism` refuses every loop, although Numba
would make `tmp` private per thread. That is why the default scheduler, which starts with LVN,
can never parallelize.

### New transformations (`src/swiftpack/smart/`)

Our passes subclass upstream's `Transformation` and run in its pipeline unchanged; upstream's files
are not modified. 70 tests (`test/test_smart_*.py`) check them at odd `N` with bounds checking.

- **`deps.py`** parses each subscript as `loop variable + constant` and builds direction vectors
  (`<`, `=`, `>`) per nest; anything else is unknown, and the answer is then conservative. It gives
  the carried loops, interchange and fusion legality, and the stage graph above.
- **`OnNest`** runs one provided pass on **one** top-level nest: it wraps the nest in a temporary
  module and calls the pass's own `check_legality` and `apply`. So
  `(OnNest, {"pass_cls": LoopExchange, "nest": 1, "target_loops": ("i", "j")})` makes GEMVER
  `ij ji ij` with the provided pass (root cause 1). It is legal across nests because they still run
  in order. Our interchange check also refuses loops with different ranges (root cause 6).
- **`LoopFusion(nests=(k, k+1), depth)`** appends nest `k+1`'s body to nest `k`'s, renaming its loop
  variables by position, all at once. **Legality:** for every pair of accesses to one array (at
  least one a write), each subscript must be the same fused loop variable + a constant. Each fused
  level gets a direction (`<`, `=`, `>`, or `*` if neither access uses it); the first level that is
  not `=` must be `<`, so the second nest touches the element later. On GEMVER:
  - S1 + S2 **after** exchanging S2: `A[i, j]` vs `A[j, i]` renamed to `A[i, j]`, `(=, =)`: legal,
    and the result is Baseline 11's loop.
  - S1 + S2 **before** the exchange: `A[i, j]` vs `A[j, i]` pairs different variables: illegal.
  - S3 + S4: S4 reads `x[j]`, and `j` is not fused, so one iteration needs all of `x`: illegal.
- **`UnrollWithRemainder`** reuses the provided `LoopUnrolling` for a main loop ending at
  `stop - max(stop - start, 0) % factor`, then adds a remainder loop (root cause 2).
- **`smart_compile`** compiles with `njit(fastmath=True, parallel=<code has a prange>)` after
  scheduling; `@swiftpack` fixes its njit flags before the scheduler runs.

### Scheduler

Upstream's `AutoTileAndParallelizeScheduler` returns the same list for every kernel. On GEMVER its
exchange and parallel steps are refused (there is no `k`), tiling only strip-mines, and the unroll
by 32 has no remainder: the result is the serial PolyBench loops, out of bounds whenever
`N % 32 != 0`. Even on matmul its `LoopParallelism(k)` is refused. It never looks at the code.

Our **`SmartScheduler`** reads the nests and logs one reason per decision:

1. **Loop order:** the loop in the last subscript of the 2-D arrays goes innermost (stride-1).
2. **Fusion:** fuse adjacent nests that share an array when `LoopFusion` is legal.
3. **Parallelism:** `prange` on the **outermost** loop that carries nothing; never an inner loop
   (a fork/join per row, as in 4_parallel_inner), and not on 1-D nests over vectors.
4. **Tiling:** reuse is detected and logged, not tiled (`LoopTiling` only strip-mines).
5. **No AST unrolling:** LLVM already unrolls the stride-1 inner loop. **LVN last**, so it cannot
   block the `prange`.

Each step is checked by our analysis **and** by the pass's own `check_legality`, then applied to a
copy of the tree, so later decisions see the new code; upstream's pipeline re-checks every step, and
the run fails unless all are APPLIED. For GEMVER (`4096 smart`; full log with the generated code:
[smart_plan_gemver.txt](gemver_images/smart_plan_gemver.txt)):

```
[Smart] nest 1 (ij, writes x): A[j, i] has i in the last dimension -> make i innermost: ij -> ji by exchange (i, j)
[Smart] nest 0 (ij, writes A) + nest 1 (ji, writes x): fuse at depth 2, shared A is read once
[Smart] nest 0 (ij, writes A, x) + nest 1 (i, writes x): no fusion (x[j] / x[i]: j is not a fused loop ...)
[Smart] nest 0 (ij, writes A, x): serial, outer loop i carries x; an inner prange would fork/join once per row
[Smart] nest 2 (ij, writes w): prange over i (outer loop, carries no dependence)
Plan: exchange nest 1 (i, j); fuse nests 0 + 1 at depth 2; prange on nest 2 (i); LVN
```

That is Baseline 11's fused loop plus a parallel S4, found from the code, with the same legality as
the hand-written rules of the random search. Its loop is not hoisted by hand and does not need to be
(Baseline 16). The fused loop stays serial: its outer loop carries the `x` sum, and privatizing it
(Baseline 12) is a transformation `swiftpack` does not have.

On the professor's matmul (`512 matmul`, [log](gemver_images/smart_plan_matmul.txt)) it picks `ikj`,
`prange` over `i`, and logs that `A[i, k]` is reused across `j` but not tiled: TBD GFLOP/s, against
TBD for the default scheduler, which is also OOB at `N = 129`. <!-- 5900X: 512 matmul --> The tests
add PolyBench mvt (exchange and fusion), a row recurrence (stays serial) and loops with different
ranges (interchange refused).

### Performance evaluation

`python benchmarks/gemver_automation.py 4096 eval` (best manual = the fastest correct Numba
baseline except 10, 18 and 20): <!-- 5900X: 4096 eval -->

| Implementation | GFLOP/s | Time (ms) | Abs speedup | Passes over A | Correct |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Best manual: 12_fused_parallel | 18.30 | 9.169 | 2469x | 3 | PASS |
| `@swiftpack` default scheduler | TBD | TBD | TBD | 4 | no: OOB at N = 129 |
| `@swiftpack` best provided-pass schedule | TBD | TBD | TBD | 4 | PASS |
| `@swiftpack` SmartScheduler | TBD | TBD | TBD | 3 | PASS |
| Library: 18_blas | 7.16 | 23.446 | 966x | 4 | PASS |
| Library: 10_numpy | 1.38 | 121.364 | 187x | 4 | PASS |
| *Footnote: 20_colmajor_mk (data layout change, not a compiler transformation)* | 21.42 | 7.832 | 2890x | 2 | PASS |

The SmartScheduler reaches TBD of the best manual version and ranks TBD of the 700 random-search
programs. <!-- 5900X: 4096 eval, 4096 random --> The gap is two transformations it lacks:
privatization, to run the fused loop in parallel (12), and unroll-and-jam (17b). **The best plan
also depends on `N`.** Without fusion (`SmartScheduler(fuse=False)`, a row of the `smart` table), S1
gets its own `prange`: one more pass over `A`, which loses when `A` comes from DRAM but wins when it
stays in cache (`N = 512`), because S1 and S4 then split the rows the same way and each core keeps
its rows of `A` in its own L2. <!-- 5900X: check with 4096 smart and 512 smart --> No single plan is
optimal for every `N`, and this scheduler plans before `N` is known.

## Limitations and future work

- **Privatization**, so the fused S1+S2 loop can run in parallel (automatic Baseline 12).
- **Reduction-aware fusion:** our test is strict; S2 + S3 becomes legal once the `x` sum is treated
  as a reduction, and column panels (19) need fusion in cache-sized strips.
- **Real tiling:** strip-mining plus an interchange that also swaps the ranges.
- **Size-aware scheduling and autotuning** of fusion, threads and unroll factors.
- **Upstream fixes** (drafted as issues): a subscript-aware DDG, a remainder in `LoopUnrolling`,
  and a range-aware `LoopExchange`.

## How to reproduce

```bash
python benchmarks/gemver_numba_bench.py 4096 md          # Part 1 tables (also 512 md)
python benchmarks/gemver_numba_bench.py 4096 breakdown   # per-stage times
python benchmarks/gemver_numba_bench.py scale            # N = 256 ... 8192
python benchmarks/gemver_numba_bench.py 4096 random --budget 1000
python demos/run_roofline.py benchmarks/gemver_numba_bench.py --n 4096 --all
python benchmarks/gemver_automation.py graphs            # dependence graphs and CFG
python benchmarks/gemver_automation.py 512 ir            # LLVM IR vs assembly
python benchmarks/gemver_automation.py 4096 passes       # each provided pass
python benchmarks/gemver_automation.py 4096 search       # all 252 provided-pass schedules
python benchmarks/gemver_automation.py 4096 smart        # SmartScheduler (also 512 smart)
python benchmarks/gemver_automation.py 512 matmul        # SmartScheduler on matmul
python benchmarks/gemver_automation.py 4096 eval         # summary table (after md and search)
pytest -q test/test_smart_*.py
```
