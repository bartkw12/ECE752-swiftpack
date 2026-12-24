# GEMVER example

This report optimizes GEMVER, a dense linear-algebra kernel from PolyBench [3], on one multicore CPU.
It follows the structure of `matmul.md`: the first part optimizes the code by hand, one change at a
time, and the second part automates those changes with `swiftpack`.

The main finding is that GEMVER is limited by memory, not by arithmetic, so its run time is close to
the number of times the matrix `A` travels between DRAM and the core, multiplied by the cost of one
trip. Every version in this report is explained by that model. At `N = 4096`:

| Version | GFLOP/s | Time (ms) | What changed |
| :--- | :--- | :--- | :--- |
| 0 Python loops | 0.007 | 23,993 | reference |
| 1 Numba, same loops | 1.42 | 117.9 | compiled: 204x |
| 2 Loop exchange | 6.81 | 24.6 | `A` is read along rows in every stage: 4.8x |
| 3 `fastmath` | 9.87 | 17.0 | the sums use SIMD: 1.45x |
| 11 Loop fusion | 12.38 | 13.6 | 4 passes over `A` become 3: 1.25x |
| 17b Fusion + micro-kernel | 16.41 | 10.2 | 4 rows per step: 1.33x, 97% of the 3-pass limit |
| 12 Fusion + 24 threads | 17.75 | 9.5 | fastest version with `A` stored by rows |
| 20 `A` stored by columns | 22.36 | 7.5 | 3 passes become 2, on one core |
| `swiftpack` with the new SmartScheduler | 10.61 | 15.8 | generated automatically (default scheduler: 1.54) |

The baselines are in `../../benchmarks/gemver_numba_bench.py`, the automation in
`../../benchmarks/gemver_automation.py`, and the new passes in `../../src/swiftpack/smart/`. The slides of the
final presentation are in [gemver_slides.pdf](gemver_slides.pdf).

## The kernel

### What GEMVER is and where it is used

The name combines two BLAS routines: GEMV, the GEneral Matrix-Vector product, and ER, the rank-1 update of
BLAS GER. For an `N x N` matrix `A`, vectors `u1, v1, u2, v2, w, x, y, z` and scalars
`alpha` and `beta`, it runs four stages in order:

```
S1:  A = A + u1 v1^T + u2 v2^T      two rank-1 updates of A
S2:  x = x + beta * A^T y           matrix-vector product with A transposed
S3:  x = x + z                      vector addition
S4:  w = w + alpha * A x            matrix-vector product
```

GEMVER is a "BLAS 2.5" routine: it fuses several BLAS-2 operations on the same matrix into one call, so
that `A` does not have to be loaded once per operation. It was introduced by Howell et al. for reducing a
matrix to bidiagonal form [1], which is the first step of computing its singular value decomposition
(SVD), and it is part of the BLAS Technical Forum standard [2]. In their Algorithm I, eliminating one
column and one row of the matrix is one GEMVER call. OpenBLAS and MKL do not provide the routine, so in
practice it is composed from smaller calls (Baseline 18) or written by hand, as here.

Figure 1 shows the data flow. The scalars and the vectors in grey are only read. `A`, `x` and `w` are
updated in place, so they are both inputs and outputs.

![Data flow of GEMVER](gemver_images/gemver_dfg.png)

Figure 1. Data flow between the four stages. Grey: read only. Colored: updated by the kernel.

### Cost of each stage

| Stage | Operation | BLAS name | FLOPs | Bytes of `A` moved | FLOP/byte | Fast loop order | Needs first |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S1 | `A += u1 v1^T + u2 v2^T` | 2 x GER | 4N² | 16N² (read + write) | 0.25 | `ij` | nothing |
| S2 | `x += beta A^T y` | GEMV, transposed | 3N² | 8N² (read) | 0.375 | `ji` | the new `A`, element by element |
| S3 | `x += z` | AXPY | N | none | - | - | all of S2 |
| S4 | `w += alpha A x` | GEMV | 3N² | 8N² (read) | 0.375 | `ij` | all of the final `x` |
| Total | | | 10N² + N | 32N² = 4 passes | 0.31 | | |

One pass is one full read or write of `A`. The vectors (32 KB each at `N = 4096`) stay in cache and are not
counted.

### How fast can it be?

The machine is an AMD Ryzen 9 5900X: 12 cores in two groups (CCDs) of 6, AVX2, 512 KB of L2 per core,
32 MB of L3 per CCD, and dual-channel DDR4-3200. Four short calculations at `N = 4096` give the speed
limits used in the rest of the report.

```
compute peak, 1 core = 4.575 GHz x 4 doubles x 2 FLOPs x 2 FMA units = 73.2 GFLOP/s (67 measured)
memory peak          = 2 channels x 8 bytes x 3200 MT/s = 51.2 GB/s (40.4 measured)

work                 = 10 N² + N        = 167.8 million FLOPs per call
size of A            = N² x 8 bytes     = 134.2 MB (the L3 caches hold 64 MB, so A is in DRAM)
intensity            = 10 N² / 32 N²    = 0.31 FLOP/byte
one pass over A      = 134.2 MB / 40.4 GB/s = 3.3 ms
```

To keep one core busy, a kernel needs 67.3 / 36.4 = 1.85 FLOPs per byte (the ridge of the roofline below).
GEMVER has 0.31, six times less. It is memory-bound, and the number of passes sets the limit:

| Passes over `A` | Best possible time | Speed limit | Example |
| :--- | :--- | :--- | :--- |
| 4 (no fusion) | 13.3 ms | 12.6 GFLOP/s | Baselines 1-10 |
| 3 (S1 + S2 fused) | 10.0 ms | 16.8 GFLOP/s | Baselines 11, 12, 16, 17 |
| 2 (all stages fused) | 6.6 ms | 25.3 GFLOP/s | Baselines 19, 20 |

Two is the minimum. `A` is an output, so it has to be read once and written once. This leaves only two
ways to make GEMVER faster: make a pass run at full memory speed, or remove a pass. Each baseline
below is judged by which of the two it does.

### Dependences

The dependences decide which loops may be reordered, fused or run in parallel. Figure 2 was generated by the
analysis written for this project (`smart/deps.py`, see Automation).

![GEMVER stage dependence graph](gemver_images/gemver_ddg.png)

Figure 2. Dependences between the stages. Blue: allows fusion. Red: prevents fusion by rows.

- S1 to S2 (blue): S2 reads `A[j, i]`, which S1 has to update first. Only that one element is
  needed, not the whole matrix. If both stages walk `A` in the same order, S2 can use each element right
  after S1 writes it, so the two can share a pass.
- S3 to S4 (red): row `i` of S4 multiplies by every `x[j]`, and by rows `x` is complete only after
  the last row of S2. S4 therefore cannot join the other stages when `A` is walked by rows. This edge is
  the main obstacle of the kernel, and Baselines 19 and 20 are two ways around it.
- Self-edges: S2 and S4 are sums over `j`: all iterations of `j` add into the same `x[i]` or
  `w[i]`. A plain parallel loop over `j` would be a race, while a parallel loop over `i` is safe. S1
  carries no dependence at all.

The control flow is simple: four loop nests, one after the other, each with one basic block as its body
([gemver_cfg.png](gemver_images/gemver_cfg.png)).

### How the results were measured

Every version updates `A`, `x` and `w` in place and is compared with NumPy (`rtol = atol = 1e-5`) before
it is timed. A time is the median of at least 9 warm calls on an idle machine. "Warm" means that the
calls repeat on the same arrays, so a part of `A` can still be in cache when a call starts. The main
tables come from one session on December 21. Smaller experiments that explain why a version is fast or slow,
and some of the charts, come from sessions between November 18 and December 1 on the same machine. They are
marked with † and should only be compared with each other: most serial results vary by up to 10% between
sessions, and parallel results by 15% or more.

## Code optimization

### 0- naive baseline

The PolyBench loops, run by the Python interpreter:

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

One call takes 24 seconds at `N = 4096` (0.007 GFLOP/s), about half a microsecond per inner iteration.
Nearly all of it is interpreter overhead. This version defines the correct result and is the reference
for "Abs Speedup". Part 2 starts from the same loops.

### 1- numba optimized

```python
@njit
def gemver_numba_1(alpha, beta, A, u1, v1, u2, v2, w, x, y, z):
    ...                                      # the same loops as Baseline 0
```

Compiling the same loops with Numba is 204x faster: 1.42 GFLOP/s. That is still only 11% of the measured
memory bandwidth, for two reasons. S2 reads `A[j, i]` with `j` in the inner loop, so it walks down a
column of a matrix that is stored by rows. And S2 and S4 are floating-point sums, which the compiler may
not reorder, so they run one addition at a time. The next two baselines fix one problem each.

### 2- loop exchange

The transpose is the reason that loop exchange works for GEMVER. NumPy stores `A` row by row, and memory
is loaded in cache lines of 64 bytes, or 8 doubles. S1 and S4 read `A[i, j]` with `j` inside, so they move
along a row and use all 8 doubles of a line. S2 uses `A^T`. Its textbook loop reads `A[j, i]` with `j`
inside, so each step jumps over a whole row (32 KB), uses 1 double of the 8 it loads, and lands on a new
memory page.

![Row walk and column walk](gemver_images/gemver_row_vs_column.png)

Figure 3. The column walk of the textbook S2 (red) loads 8 cache lines for the 8 values that the row walk
(green) finds in one.

Exchanging the two loops of S2 turns the column walk into a row walk:

```python
for j in range(n):                       # S2 as ji: j picks the row, i moves along it
    for i in range(n):
        x[i] = x[i] + beta * A[j, i] * y[j]
```

The exchange is legal. Every iteration adds one term into some `x[i]`, and the exchange only changes the order
of the terms. For each `x[i]` they are still added in increasing `j`, so not even the rounding changes.

The speed rises from 1.42 to 6.81 GFLOP/s, or 4.8x, the largest gain of any single loop transformation in this
report. The exchange works as a free transpose: copying `A^T` into a second array first was slower, because the
copy is itself a column walk. The new inner loop also updates a different `x[i]` in each iteration, so LLVM can
vectorize it without permission to reorder sums.

Is this order optimal? S1, S2 and S4 have two orders each, so there are 8 combinations. All of them
were measured (`4096 search`, GFLOP/s):

| Order of S1 S2 S4 | fastmath off | fastmath on | Stages that read `A` along rows |
| :--- | :--- | :--- | :--- |
| `ij ji ij` | 6.81 | 10.10 | S1 S2 S4 |
| `ij ji ji` | 1.59 | 1.60 | S1 S2 |
| `ij ij ij` (PolyBench) | 1.44 | 1.53 | S1 S4 |
| `ji ij ji` | 0.57 | 0.55 | none |
| other 4 orders | 0.77-1.33 | 0.80-1.39 | one or two |

Only the order in which all three stages read along rows is fast. The stage times show why one bad stage
is enough to ruin the run†:

| Stage | Along rows | Down columns | Cost of the column walk |
| :--- | :--- | :--- | :--- |
| S1 | 8.2 ms | 126.5 ms | +118 ms |
| S2 | 5.1 ms | 96.3 ms | +91 ms |
| S4 | 11.4 ms | 91.8 ms | +80 ms |

These costs simply add up. The best order takes 26 ms, so the worst one should take 26 + 118 + 91 + 80 =
315 ms, and it was measured at 317 ms. The table also explains why `fastmath` does nothing for the slow
orders: they wait for memory, not for additions.

### 3- compiler flags

```python
@njit(fastmath=True)
def gemver_opt_flags_3(...):                 # the loops of Baseline 2, order ij ji ij
```

S4 computes `w[i]` as a long sum. Floating-point addition is not associative, because every addition
rounds: `(1e16 + 1) - 1e16` gives 0, while `(1e16 - 1e16) + 1` gives 1. Without permission, LLVM has to add
one term at a time and wait about 3 cycles for each result before it can start the next addition.
`fastmath=True` gives that permission. LLVM then keeps several partial sums in AVX2 registers and combines
multiplication and addition into one FMA instruction.

The speed rises from 6.81 to 9.87 GFLOP/s at `N = 4096` (1.45x), and from 11.6 to 29.6 GFLOP/s at `N = 512`
(2.6x), where `A` is in cache and arithmetic matters more. The gain at `N = 4096` may look surprising for a
memory-bound kernel. The reason is that S4's chain was slower than memory: 16.8 million dependent additions x 3
cycles at 4.5 GHz take about 11 ms (the table above shows 11.4 ms for S4), while one pass over `A` takes 3.3 ms.
With `fastmath`, S4 takes 4.4 ms†. The result still matches NumPy within the same tolerance.

The effect is visible in the generated code (`python benchmarks/gemver_automation.py 512 ir`, more in
[gemver_ir_excerpt.txt](gemver_images/gemver_ir_excerpt.txt)). For S4's inner loop, the IR holds four vectors of
four partial sums, with separate multiplications and additions:

```llvm
vector.body:
  %vec.phi = phi <4 x double> [ %10, %vector.ph ], [ %23, %vector.body ]   ; 1 of 4 partial sums
  %15 = fmul fast <4 x double> %wide.load, %broadcast.splat
  %19 = fmul fast <4 x double> %15, %wide.load13
  %23 = fadd fast <4 x double> %19, %vec.phi
```

The assembly has no separate addition. The backend contracted each `fmul` + `fadd` pair into one FMA, and
one iteration handles 16 doubles:

```asm
.LBB0_7:
	vmulpd	-96(%rbx,%r15,8), %ymm0, %ymm6
	...                                          ; 3 more vmulpd
	vfmadd231pd	(%rdx,%r15,8), %ymm6, %ymm1
	...                                          ; 3 more vfmadd231pd
	addq	$16, %r15
	cmpq	%r15, %rdi
	jne	.LBB0_7
```

Without `fastmath`, the IR is a chain of scalar `fadd double`, and the assembly is one `vaddsd` and one
store of `w[i]` per element.

Is it optimal? Baseline 3 uses 78% of the memory bandwidth, and even a perfect 4-pass version could not
exceed 12.6 GFLOP/s. To go further, a pass has to be removed.

### 4- parallelism

```python
@njit(parallel=True, fastmath=True)
def gemver_parallel_rows_4(...):
    for i in prange(n):                      # S1: each thread owns its rows of A
        for j in range(n):
            A[i, j] = A[i, j] + u1[i] * v1[j] + u2[i] * v2[j]
    for i in prange(n):                      # S2: back to the slow ij order
        for j in range(n):
            x[i] = x[i] + beta * A[j, i] * y[j]
    ...                                      # S3 and S4 also with prange over i
```

A parallel loop over `i` is legal in S1 and S4. It is a problem in S2: in the fast `ji` order
the outer loop is `j`, and every `j` adds into all of `x`, so two threads would update the same `x[i]`.
`4_parallel_rows` avoids the race by returning S2 to the slow column walk. `4_parallel_inner` keeps the fast
order and makes the inner loop parallel instead, which starts and stops a parallel region for each of the
4,096 rows.

Both versions lose to serial Baseline 3: 7.89 and 3.59 against 9.87 GFLOP/s. `4_parallel_rows` does scale, from
1.5 GFLOP/s on one thread to 8.1 on 24†, but good scaling from a slow start is still slow. More cores also cannot
help much in principle. All cores together read and write memory at 37.9 GB/s, and one core alone already reaches
36.4 GB/s†. Parallelism adds arithmetic, and GEMVER is short of memory bandwidth.

### 5- loop tiling (5-9, 15)

```python
for b in prange(num_blocks):                 # Baseline 5, S1: 32 x 32 tiles, as in matmul.md
    for j_block in range(0, n, bs):
        for i in range(i_block, i_end):
            for j in range(j_block, j_end):
                A[i, j] = A[i, j] + u1[i] * v1[j] + u2[i] * v2[j]
```

Baselines 5-9 port the tiling variants of `matmul.md`: 32 x 32 tiles, `np.dot` on tiles, copied tiles, two
tile levels, and a version without temporaries. Baseline 15 adds a 4-row micro-kernel inside the tiles.
All of them reach 7.5-8.3 GFLOP/s, below Baseline 3.

The reason is reuse. Tiling keeps a block of data in cache so that it can be used again. In matrix
multiplication each element of `A` is used `N` times, so a tile pays off many times over. In GEMVER each
stage uses each element once, and the tile is thrown away right after it is loaded. Tiling even does some
harm, because it cuts a 32 KB row into pieces of 256 bytes, which the prefetcher follows less well. No tile
size creates reuse. The only reuse in GEMVER is between the stages, and that is what fusion exploits.

### 10- numpy

```python
A += np.outer(u1, v1) + np.outer(u2, v2)
x += beta * np.dot(A.T, y)
x += z
w += alpha * np.dot(A, x)
```

This is the shortest version and one of the slowest: 1.88 GFLOP/s. The two `np.dot` calls are fast, but the
first line builds three temporary matrices of 134 MB each. For a memory-bound kernel, that extra traffic
costs more than the library saves.

### 11- loop fusion (stages 1+2)

Fusion is the central optimization of this report. The baselines so far made each pass faster. Fusion does
more work each time `A` is loaded, so that fewer passes are needed.

What can be fused? There are three possibilities (Figure 4):

1. S1 with S2, by rows. S2 needs only the new value of `A[i, j]`, which S1 has just computed. Fusing
   them removes S2's read of `A`: 4 passes become 3.
2. S3 with anything. S3 touches only vectors, so it never costs a pass.
3. S4 with the rest. By rows this is impossible, because row `i` of S4 needs all of `x`, and `x` is
   complete only after the last row. By columns it is possible: `x[j]` is complete at the bottom of
   column `j`, and the share of S4 that belongs to column `j` needs only `x[j]`. This would give 2 passes.

![Fusion by rows and by columns](gemver_images/gemver_fusion_rows_columns.png)

Figure 4. Walking `A` by rows, S4 has to wait for all of `x`. Walking it by columns, S4 can follow in the
same pass.

Baselines 11, 12, 16 and 17 use the first possibility, Baselines 19 and 20 the third.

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
            x[j] += c * a                           # S2, with the value still in a register
    ...                                             # S3, then S4 as a row sum
```

Seen from row `i`, S2 is `x[j] += beta * y[i] * A[i, j]`: one row of `A` adds a little to every `x[j]`.
This is the exchanged S2 of Baseline 2, so the loop exchange is what makes the fusion possible. With S2 in
its textbook order, the two stages would walk `A` in different directions.

The fusion is legal, because S1 writes `A[i, j]` and S2 reads the same element later in the same iteration, so the
dependence from S1 to S2 is kept. S2 never reads an element that S1 has not updated yet.

The speed rises from 9.87 to 12.38 GFLOP/s, or 1.25x. If time followed the passes exactly, the gain would be
4/3 = 1.33x, so the fusion delivers 94% of the ideal. The stage times show where it comes from†
([chart](../gemver_breakdown_4096.png)):

| Version | S1 | S2 | S4 | Sum | Passes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 3 unfused | 7.67 ms | 4.85 ms | 4.38 ms | 16.9 ms | 2 + 1 + 1 |
| 11 fused | 8.81 ms (S1 + S2) | | 4.82 ms | 13.6 ms | 2 + 1 |
| 17b fused, 4 rows per step | 7.13 ms (S1 + S2) | | 3.75 ms | 10.9 ms | 2 + 1 |

S1 takes about twice as long as S2 or S4, because it reads and writes `A`. Time follows the passes. After
the fusion, S1 and S2 together cost about as much as S1 alone did before: S2 has become almost free.

Is it optimal? For a walk by rows, 3 passes is the minimum. The passes are not at full speed yet, though:
Baseline 11 uses 74% of the bandwidth, which leaves room for the micro-kernel of Baseline 17.

### 12- fusion + parallel

Baseline 4 failed because the parallel version had to give up the fast loop order. The fused loop has the
same race, since every row adds into all of `x`. This time the race is removed instead of avoided. Each
thread adds into its own private copy of `x`, and the copies are summed at the end (privatization, or an
array reduction):

```python
partial = np.zeros((num_chunks, n))
for t in prange(num_chunks):                 # each thread owns a block of rows
    for i in range(row_start, row_end):
        ...                                  # a1, a2, c as in Baseline 11
        for j in range(n):
            a = A[i, j] + a1 * v1[j] + a2 * v2[j]
            A[i, j] = a
            partial[t, j] += c * a           # a private x: no race
for j in prange(n):                          # sum the private copies, then S3
    s = x[j]
    for t in range(num_chunks):
        s += partial[t, j]
    x[j] = s + z[j]
...                                          # S4 with prange over the same rows
```

This is legal. The rows of `A` are independent, and the additions into `x[j]` may be done in any grouping
under `fastmath`. The private copies cost 24 x 32 KB, which is negligible next to `A`.

With 24 threads it reaches 17.75 GFLOP/s, 1.43x serial Baseline 11. It is the fastest version that keeps `A`
stored by rows. Twelve cores give only 1.43x because the loop was already limited by memory, and more threads
can even hurt (Figure 5). The best result is at 6 to 8 threads: 18.8 and 18.5 GFLOP/s (medians of three runs†).
A single sweep on December 21 even reached 22.5 with 8 threads. Beyond about 10 threads the cores compete for
the two memory channels. The measured bandwidth falls from 37 GB/s with 2 threads to 23 GB/s with 24†.

![Thread sweep](gemver_images/gemver_threads_4096.png)

Figure 5. Speed of Baseline 12 and of Baseline 20 (introduced below) by number of threads†. The roofs use the
38.9 GB/s measured in that session.

Is it optimal? It runs slightly above the 3-pass limit, which looks impossible. "Above the roof" below explains
why it is not.

### 16- hoisting check

Baseline 11 keeps `u1[i]`, `u2[i]` and `beta * y[i]` in local variables. This baseline moves them back into
the inner loop, to find out whether the hand-written hoisting matters. It does not: 12.51 against 12.38
GFLOP/s. LLVM sees that the values do not change inside the loop and moves them out itself (loop-invariant
code motion). For Part 2 this means that a transformation does not have to clean up its output. What LLVM
never did, in any version of this report, is exchange or fuse the loops.

### 17- micro-kernel on fused code (unroll-and-jam)

The fused loop still loads and stores `x[j]`, and loads `v1[j]` and `v2[j]`, for every single row.
Unroll-and-jam handles four rows at once: the outer loop is unrolled by 4, and the four copies are merged
("jammed") into one inner loop.

```python
for j in range(n):
    v1j = v1[j]                              # loaded once for 4 rows
    v2j = v2[j]
    r0 = A[i, j]     + a10 * v1j + a20 * v2j
    r1 = A[i + 1, j] + a11 * v1j + a21 * v2j
    r2 = A[i + 2, j] + a12 * v1j + a22 * v2j
    r3 = A[i + 3, j] + a13 * v1j + a23 * v2j
    A[i, j] = r0; A[i + 1, j] = r1; A[i + 2, j] = r2; A[i + 3, j] = r3
    xout[j] += c0 * r0 + c1 * r1 + c2 * r2 + c3 * r3   # x[j] updated once per 4 rows
```

S4 is treated the same way and keeps four row sums in registers. The number of passes stays at 3, but
each pass has less to do per element. LLVM unrolls the inner loop by itself, but it does not merge rows.
Four rows were chosen by measurement: 8 rows need more registers and more memory streams and were slower
(12.5 against 15.3 GFLOP/s†).

At `N = 4096`, Baseline 17 improves on Baseline 11 only from 12.38 to 13.28 GFLOP/s. At `N = 512`
it was slower, 18.3 against 35.3 GFLOP/s†. A version that does less work and runs at half the speed needed
an explanation.

#### 17b: telling the compiler less made it faster

The four rows are written in the same iteration. Before LLVM can use SIMD, it has to be sure that they do
not overlap in memory. It adds a check at run time: if the rows overlap, run a scalar loop, otherwise run
the SIMD loop. The only difference between 17 and 17b is where the row loop starts:

```python
_fused_rows_4(beta, A, u1, v1, u2, v2, y, x, 0, n)           # 17:  the constant 0
_fused_rows_4(beta, A, u1, v1, u2, v2, y, x, row_start, n)   # 17b: an argument, called with 0
```

When LLVM knows that the start is 0, it moves the check out of the row loop and does it once for all rows
together. But "row `i`, for all `i`" and "row `i + 1`, for all `i`" are almost the same memory, so the check
reports an overlap and the scalar loop runs every time. When the start is an argument, the check stays
inside the row loop, compares only the four current rows, and passes.

![The overlap check in 17 and 17b](gemver_images/gemver_17b_alias_check.png)

Figure 6. The same check gives a different answer depending on where LLVM places it.

To confirm this, S1 + S2 were timed alone at `N = 512`†:

| Version | Time |
| :--- | :--- |
| start row is the constant 0 (17) | 124 µs |
| start row is an argument (17b) | 41 µs |
| constant 0, with LLVM's `-hoist-runtime-checks=false` | 37 µs |

Turning off that one LLVM optimization repairs Baseline 17 without touching its code, so the hoisted check
is the cause. The flag itself is not a solution, because it is an internal option of the whole compiler.

17b is the fastest serial version with `A` stored by rows: 16.41 GFLOP/s at `N = 4096`, and
42.4 at `N = 512`. The lesson is that more compile-time knowledge is not always better. A known constant
enabled an optimization that backfired.

Is it optimal? For 3 passes, yes: it uses 97% of the measured memory bandwidth. Threads do not improve
it (14.73 GFLOP/s with 24 threads), probably because 24 threads with 4 rows each open too many memory
streams at once. The next step has to be the third pass.

### 18- optimized baseline (BLAS)

`matmul.md` compares its results with `np.dot`. GEMVER has no such library routine, so the fair equivalent
is one BLAS call per stage, in place and without temporaries (SciPy's OpenBLAS, one thread):

```python
At = A.T                                 # column-major view of A, no copy
blas.dgemm(1.0, V, U, beta=1.0, c=At, trans_b=1, overwrite_c=1)  # S1: A += [u1 u2][v1 v2]^T
blas.dgemv(beta, At, y, beta=1.0, y=x, overwrite_y=1)            # S2: x += beta A^T y
x += z                                                           # S3
blas.dgemv(alpha, At, x, beta=1.0, y=w, trans=1, overwrite_y=1)  # S4: w += alpha A x
```

It reaches 7.11 GFLOP/s, below Baseline 3, and more BLAS threads do not help. Each call is well optimized,
but separate calls cannot share a pass, so this is a 4-pass version by construction. Baseline 17b is 2.3x
faster. This is exactly the argument for a fused BLAS 2.5 routine [1].

Is the speed only a matter of leaving Python? No. The original PolyBench/C code, timed in the same run as
the Numba versions†, reaches 1.26 GFLOP/s with clang and 1.41 with gcc (`-O3 -march=native`), the same as Numba
on the same loops (1.45). With `-ffast-math` and `restrict`, gcc reaches 3.83. MSVC does best with 4.42,
because it is the only compiler that exchanges the loops of S2 on its own. None of them fuses the stages, and
Baseline 17b (13.53 in that run) is 3.1x faster than the best C build. The speed comes from the loop
transformations, not from the language.

### 19- full fusion by column panels (+ micro-kernel)

This baseline goes after the third pass, with the idea on the right of Figure 4. Walking single columns
of a row-major matrix would bring back the slow column walk of Baseline 1. The compromise is a panel of
512 columns: inside a panel, each row piece is still contiguous. All four stages are completed on one
panel before the next one starts. Howell et al. describe the same scheme for GEMVER [1].

```python
for jb in range(0, n, pw):                   # one panel of pw columns at a time
    je = min(jb + pw, n)
    for i in range(n):                       # sweep 1: S1 + S2, the panel comes from DRAM
        for j in range(jb, je):
            A[i, j] += u1[i] * v1[j] + u2[i] * v2[j]
            x[j] += beta * y[i] * A[i, j]
    for j in range(jb, je):                  # S3: x[jb:je] is final now
        x[j] += z[j]
    for i in range(n):                       # sweep 2: S4, the panel should come from L3
        for j in range(jb, je):
            w[i] += alpha * A[i, j] * x[j]
```

The code is simplified. The measured version, `19_fused_panel_mk`, also handles 4 rows per step, as in Baseline 17.

S4 now runs on a panel before S1 to S3 have finished the rest of the matrix. That is allowed
because this part of S4 reads only the columns of `A` and the entries of `x` that belong to the panel, and
both are final. The terms of `w[i]` are added panel by panel, still in increasing `j`.

The expected gain is large. `A` crosses the memory bus twice instead of three times, so the limit rises from
16.8 to 25.3 GFLOP/s. A panel takes 4096 x 512 x 8 bytes = 16.8 MB, which is half of one L3 cache, so
sweep 2 should not need DRAM at all.

The result is 11.17 GFLOP/s, far below 17b (16.41). In time, the ideal is 6.6 ms and the measurement is
15.0 ms. The panel width was then varied to find out why†:

| Panel width (columns) | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 = no panels |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GFLOP/s | 6.9 | 9.6 | 10.2 | 10.4 | 10.2 | 12.3 | 12.7 | 15.3 |

Wider panels are faster, and the best "panel" is the whole matrix, which is Baseline 17b again. So the fusion
works, but it costs more than it saves. First, a panel cuts every row into pieces of 4 KB, and the prefetcher
has to start again on each piece: sweep 1 takes 11.0 ms on the pieces and 9.3 ms on full rows†. Second, reading
16.8 MB from L3 is not free, and part of the panel has probably been evicted by then.

Is it optimal? No. It has the right number of passes, but each pass is slow. The obstacle is not the
idea but the way `A` is stored: the algorithm wants columns, and the matrix is laid out in rows.

### Beyond the compiler: changing the data layout (20)

Baseline 2 fixed a mismatch between the loop and the data by changing the loop. Baseline 20 fixes the
remaining mismatch the other way around: it changes the data. If `A` is stored by columns (Fortran order,
the layout that LAPACK uses), a single column is one contiguous block of 32 KB, and panels are not needed:

```python
for j in range(n):                                   # one column at a time
    s = 0.0
    for i in range(n):                               # sweep 1: down column j, from DRAM
        a = A[i, j] + u1[i] * v1[j] + u2[i] * v2[j]  # S1
        A[i, j] = a
        s += a * y[i]                                # S2: x[j] is a dot product down the column
    xj = x[j] + beta * s + z[j]                      # S3: x[j] is final
    x[j] = xj
    for i in range(n):                               # sweep 2: the same column, from L2
        w[i] += alpha * xj * A[i, j]                 # S4's share of column j
```

![Baseline 20 on a column-major matrix](gemver_images/gemver_column_major.png)

Figure 7. One column fits in L2 (512 KB), so S4 reads it again from there and not from DRAM.

The problems of the panels disappear. Every access is to neighboring memory, and the second sweep reads 32 KB
from L2 instead of 16.8 MB from L3. The simple version above reaches 17.58 GFLOP/s. With 4 columns per step
(`20_colmajor_mk`, and the run-time start index learned from 17b) it reaches 22.36 GFLOP/s, or 7.5 ms, 1.36x
faster than 17b.

This is one core, and it beats Baseline 12 with 24 threads. (Baseline 12's best run with 8 threads, 22.5, is
level with it, but only because part of `A` was still in L3, see "Above the roof".) The explanation is again the
traffic. Three passes move 403 MB, and even at the theoretical 51.2 GB/s of the memory this takes 7.9 ms. Two
passes move 268 MB. Adding cores cannot create bandwidth, but moving fewer bytes makes better use of it. For the
same reason two threads are enough to get the best result, 22.1 GFLOP/s against 19.8 with one†, and more threads
make it slower again (Figure 5).

There is a catch. The time above assumes that `A` is already stored by columns. If it is not, it has to be
converted first†:

| Conversion of a 4096 x 4096 matrix | Time | Calls until it pays off (against Baseline 12 with 8 threads) |
| :--- | :--- | :--- |
| `np.asfortranarray` | 102 ms | 36 |
| tiled, parallel transpose | 35.5 ms | 12 |

For a single call the conversion is a clear loss. For an algorithm that calls GEMVER repeatedly on the
same matrix, such as the bidiagonalization it was designed for, or for code that already uses the LAPACK
layout, it is a clear gain.

Baseline 20 is reported separately for this reason. `A` belongs to the caller, and a compiler that sees only
this function cannot change how it is stored. The layout is therefore not part of the search space, the
scheduler, or the "best manual" row in Part 2.

Is it optimal? Nearly. Two passes are the minimum, and it uses 89% of the measured bandwidth.

### Summary

The progression can be summarized as:

1. compilation, which removes the interpreter (1),
2. a loop order that reads `A` along rows in every stage (2), the largest single gain,
3. `fastmath`, which allows SIMD in the sums (3),
4. parallel loops and tiling, which do not help without spare bandwidth or reuse (4-9, 15),
5. fusion of S1 and S2, from 4 passes to 3 (11), and threads with a private `x` (12),
6. a micro-kernel that brings the 3 passes to full speed (17b), and
7. fusion of all stages, from 3 passes to 2, which pays off only with a different data layout (19, 20).

![All baselines at N = 4096](../gemver_numba_bench_4096.png)

Figure 8. All baselines at `N = 4096`, colored by the number of passes over `A`. The dashed lines are the limits
from the beginning of the report.

All results at `N = 4096` (`python benchmarks/gemver_numba_bench.py 4096 md`):

| Baseline Implementation | GFLOP/s | Time (ms) | Abs Speedup | Rel Speedup | Passes over A | GB/s | % of peak | Correct |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0_python_naive               |      0.007 |  23992.735 |       1.00x |       1.00x |             4 |     0.0 |        0% | PASS    |
| 1_numba_naive                |      1.424 |    117.861 |     203.57x |     203.57x |             4 |     4.6 |       11% | PASS    |
| 2_order_ij_ij_ij             |      1.436 |    116.835 |     205.36x |       1.01x |             4 |     4.6 |       11% | PASS    |
| 2_order_ij_ji_ij             |      6.807 |     24.646 |     973.49x |       4.74x |             4 |    21.8 |       54% | PASS    |
| 2_order_ji_ji_ji             |      0.814 |    206.056 |     116.44x |       0.12x |             4 |     2.6 |        6% | PASS    |
| 2_order_ji_ij_ji             |      0.565 |    296.754 |      80.85x |       0.69x |             4 |     1.8 |        4% | PASS    |
| 3_fastmath_ij_ji_ij          |      9.865 |     17.008 |    1410.70x |      17.45x |             4 |    31.6 |       78% | PASS    |
| 4_parallel_rows              |      7.888 |     21.269 |    1128.09x |       0.80x |             4 |    25.2 |       62% | PASS    |
| 4_parallel_inner             |      3.592 |     46.704 |     513.72x |       0.46x |             4 |    11.5 |       28% | PASS    |
| 5_blocked_parallel           |      8.071 |     20.787 |    1154.22x |       2.25x |             4 |    25.8 |       64% | PASS    |
| 6_blocked_np_dot             |      8.179 |     20.512 |    1169.70x |       1.01x |             4 |    26.2 |       65% | PASS    |
| 7_blocked_temp_copy          |      7.711 |     21.759 |    1102.66x |       0.94x |             4 |    24.7 |       61% | PASS    |
| 8_two_level_blocked          |      8.315 |     20.177 |    1189.10x |       1.08x |             4 |    26.6 |       66% | PASS    |
| 9_blocked_zero_alloc         |      8.052 |     20.837 |    1151.46x |       0.97x |             4 |    25.8 |       64% | PASS    |
| 10_numpy                     |      1.881 |     89.180 |     269.04x |       0.23x |             4 |     6.0 |       15% | PASS    |
| 11_fused_fastmath            |     12.376 |     13.556 |    1769.86x |       6.58x |             3 |    29.7 |       74% | PASS    |
| 12_fused_parallel            |     17.754 |      9.450 |    2538.87x |       1.43x |             3 |    42.6 |      105% | PASS    |
| 15_tiled_microkernel         |      7.514 |     22.327 |    1074.60x |       0.42x |             4 |    24.0 |       60% | PASS    |
| 16_no_hoist                  |     12.514 |     13.407 |    1789.61x |       1.67x |             3 |    30.0 |       74% | PASS    |
| 17_fused_unroll_jam          |     13.284 |     12.630 |    1899.62x |       1.06x |             3 |    31.9 |       79% | PASS    |
| 17b_unroll_jam_runtime_start |     16.405 |     10.227 |    2346.04x |       1.24x |             3 |    39.4 |       97% | PASS    |
| 17_fused_unroll_jam_par      |     14.733 |     11.388 |    2106.83x |       0.90x |             3 |    35.4 |       88% | PASS    |
| 18_blas                      |      7.111 |     23.593 |    1016.93x |       0.48x |             4 |    22.8 |       56% | PASS    |
| 19_fused_panel               |      8.619 |     19.467 |    1232.51x |       1.21x |             2 |    13.8 |       34% | PASS    |
| 19_fused_panel_mk            |     11.165 |     15.027 |    1596.64x |       1.30x |             2 |    17.9 |       44% | PASS    |
| 19_fused_panel_par           |     11.862 |     14.144 |    1696.30x |       1.06x |             2 |    19.0 |       47% | PASS    |
| 20_colmajor                  |     17.580 |      9.543 |    2514.07x |       1.48x |             2 |    28.1 |       70% | PASS    |
| 20_colmajor_mk               |     22.356 |      7.505 |    3197.03x |       1.27x |             2 |    35.8 |       89% | PASS    |
| 20_colmajor_par              |     20.915 |      8.022 |    2990.94x |       0.94x |             2 |    33.5 |       83% | PASS    |

"Passes over A" is the model count from the stage table. "GB/s" is that count times the size of `A`, divided
by the time, and "% of peak" compares it with the measured stream bandwidth of 40.4 GB/s. Software: Numba
0.67, OpenBLAS on one thread.

At `N = 512`, `A` takes 2 MB and stays in cache. SIMD and the micro-kernel then matter more, and threads matter
less, because one call takes less than 0.1 ms ([chart](../gemver_numba_bench_512.png)†). In GFLOP/s:
20_colmajor_mk 48.8, 17b 42.4, Baseline 11 34.2, Baseline 12 29.8, Baseline 3 29.6, BLAS 13.0, Baseline 1 3.3.

### Roofline

The roofline model [4] plots the speed of each version against its FLOPs per byte. The calculation is part of
this repository (`python demos/run_roofline.py benchmarks/gemver_numba_bench.py --n 4096 --all --remeasure
--l3-mb 32`):

![Roofline](../gemver_roofline_4096.png)

Figure 9. Roofline at `N = 4096`†. The slanted lines are the memory limits, the flat lines the compute limits.

All versions are far to the left of the ridge at 1.85 FLOP/byte, so all of them are memory-bound. The
optimizations of this report move a version in two different directions. Loop exchange, `fastmath` and the
micro-kernel move it up, towards the roof. Fusion moves it to the right, where the roof is higher: 11.4, 15.2 and
22.7 GFLOP/s for 4, 3 and 2 passes. 17b reaches its 3-pass roof (102%), and `20_colmajor_mk` reaches 94% of the
2-pass roof. The tool measured 36.4 GB/s for one core, less than the 40.4 GB/s used in the table above, which is
why its percentages are a little higher.

#### Above the roof

Baseline 12 is drawn at 117% of its roof. DRAM delivers at most 51.2 GB/s, so three passes from DRAM cannot
exceed 21.3 GFLOP/s, and a more realistic estimate is much lower. With 8 threads, the machine reads and
writes at 30.7 GB/s and only reads at 44.6 GB/s (measured on arrays of 1 GB, far larger than any cache†):

```
S1 + S2: 2 x 134.2 MB / 30.7 GB/s = 8.7 ms
S4:          134.2 MB / 44.6 GB/s = 3.0 ms
total:       11.7 ms -> 14.3 GFLOP/s expected, 17.9 measured
```

The difference comes from the L3 cache. `A` takes 134 MB and the two L3 caches hold 64 MB, so almost half
of `A` can still be there when the next pass starts. Those bytes do not come from DRAM, although the model
counts them. Two experiments support this†. When the L3 is flushed before every pass, Baseline 12 drops from
17.9 to 12.0 GFLOP/s. And the advantage over the flushed version disappears as the matrix grows:

| `N` | 3072 | 4096 | 6144 | 8192 |
| :--- | :--- | :--- | :--- | :--- |
| Part of `A` that fits in L3 | 85% | 48% | 21% | 12% |
| Gain from leaving the L3 warm | +184% | +49% | +14% | +8% |

So Baseline 12 does not beat the memory system. The 3-pass model overestimates how much of its traffic
reaches DRAM.

### Scalability

`python benchmarks/gemver_numba_bench.py scale` repeats the measurements for `N` from 256 to 8192:

![Scalability](../gemver_scale.png)

Figure 10. Speed by matrix size, with the caches that can hold `A`†.

There are two regimes. While `A` fits in cache, one core runs `20_colmajor_mk` at 38-47 GFLOP/s and 17b at 32-41.
Threads pay off here, because each core brings its own cache bandwidth: `20_colmajor_par` reaches 132-279 GFLOP/s
between `N = 1024` and `N = 2048`. Only the smallest sizes are an exception, because starting the threads takes
longer than the work. From `N = 3072` on, `A` comes from DRAM, which all cores share, and the advantage of the
threads disappears. There, `20_colmajor_mk` is the fastest serial version, 1.1 to 1.6 times faster than 17b, and
from `N = 4096` on it is the fastest of all. The ranking at `N = 4096` is therefore not an accident of one size.

### Is it optimal?

The answer has two parts: is each pass at full speed, and is the number of passes minimal?

| `A` stored by | Speed of a pass | Number of passes | Verdict |
| :--- | :--- | :--- | :--- |
| rows | 97% of the bandwidth (17b) | 3 | Each pass is optimal. A third pass remains, because panels (19) cost more than they save. |
| columns | 89% of the bandwidth (20) | 2, the minimum | Close to optimal, if the caller already uses this layout. |

## Automation

### Search space

Apart from the 2-D tiles and the library calls, every version of Part 1 that keeps `A` by rows is one setting of
seven choices. This is the search space of `matmul.md` (order, parallelism, tiling, flags) extended with
fusion and the micro-kernel:

| Knob | Values | Count | Matching `swiftpack` pass |
| :--- | :--- | :--- | :--- |
| Loop order of S1, S2, S4 | `ij` or `ji` each | 8 | `LoopExchange` |
| `fastmath` | off, on | 2 | flag of `@swiftpack` |
| Parallel loop | none, outer, inner | 3 | `LoopParallelism` |
| Threads | 1 to 24 | 8 | none |
| Panel width | 32 to 2048, or `N` | 8 | `LoopTiling` |
| Rows per step | 1, 2, 4, 8 | 4 | `LoopUnrolling`, but without the jam |
| Fusion | none, S1+S2, all four | 3 | none: written for this report |

This gives 8 x 2 x 3 x 8 x 8 x 4 x 3 = 36,864 points. Most of them would compute wrong results. The
dependences of Figure 2 rule them out before anything is compiled, which is safer than testing, because a
race can pass a test by luck:

| Points | Count | Share |
| :--- | :--- | :--- |
| Illegal: fusion while S1 and S2 walk `A` in different orders | 12,288 | 33% |
| Illegal: parallel inner loop that is a single sum | 5,120 | 14% |
| Illegal: column panels without the order `ij ji ij` | 4,608 | 13% |
| Illegal: parallel outer loop in S2 or S4 with order `ji` (race) | 4,096 | 11% |
| Legal | 10,752 | 29% |

Many legal points produce the same code. For example, a serial program ignores the number of threads. Only
700 different programs remain, few enough to time all of them (`4096 random --budget 1000`,
[chart](../gemver_random_search_4096.png)†). This was done twice, in November and on December 21, with the same
winners. The best program is the loop of Baseline 12 with 8 threads (19.7 and 22.6 GFLOP/s), and the best serial
program is the loop of 17b. The search did not find anything better than the hand-written versions. It also shows
that good programs are rare: in the first run 3 of the 700 came within 5% of the best, in the second only the
winner itself. A random search that may time 50 programs typically reaches 88% of the best, and one with 200
programs 96%†. An automatic tool therefore needs either a budget for searching or a scheduler that understands the
code. The rest of this part builds the second.

### The provided transformations on GEMVER

A `swiftpack` scheduler returns a list of transformations. The pipeline checks whether each one is legal
and then applies it to the syntax tree of the kernel. The table shows each provided pass alone on the loops
of Baseline 0 (`python benchmarks/gemver_automation.py 4096 passes`). Every program is checked at `N = 129`
and `N = 512` with bounds checking on, so that a write outside an array raises an error (OOB) instead of
silently corrupting memory.

| Pass | What it does | Legality check | Result on GEMVER | GFLOP/s |
| :--- | :--- | :--- | :--- | :--- |
| none | | | the PolyBench loops | 1.51 |
| `LoopExchange(i, j)` | swaps two nested loops | no dependence distance turns negative | correct, but swaps every nest: `ji ji ji` | 0.81 |
| `LoopTiling(i or j, 32)` | splits a loop into strips | no negative distance | correct, same iteration order | 1.53 / 1.73 |
| `LoopUnrolling(i or j, 4)` | copies the body 4 times | only that the loop exists | OOB at `N = 129`: no remainder loop | (1.53 / 1.59) |
| `LoopParallelism(i)` | `range` becomes `prange` | no dependence carried by the loop | correct, the only pass that helps | 7.61 |
| `LoopParallelism(j)` | | | refused, correctly: `j` carries the sums | - |
| `LocalValueNumbering` | reuses common subexpressions | needs the `lvn` directive | correct, no gain | 1.53 |
| Default scheduler | all of the above, fixed parameters | per step | OOB at `N = 129` | (1.54) |

In parentheses: programs that are only correct when `N` is a multiple of the unroll factor.

Combining the passes does not help. The `search` mode tries all 252 schedules that can be built from them.
The best correct one ("tile `j` by 64, parallel `i`") reaches 7.84 GFLOP/s, below serial Baseline 3. The two
transformations that matter most for GEMVER, an exchange of only S2 and a fusion, cannot be expressed. The
causes are:

| Limitation of the provided passes | Consequence for GEMVER | Added in this report |
| :--- | :--- | :--- |
| Loops are selected by name in the whole function | S2 cannot get its own loop order | `OnNest` |
| There is no fusion pass | the number of passes stays at 4 | `LoopFusion` |
| `ddg.py` compares subscripts as text, so `A[i, j]` and `A[j, i]` are unrelated | the edges S1 to S2 and S3 to S4 are missing ([its graph](gemver_images/gemver_ddg_upstream.png)) | `deps.py` |
| `LoopUnrolling` has no remainder loop | writes outside the arrays when `N % 4 != 0` | `UnrollWithRemainder` |
| `LoopExchange` swaps the names of the loops, not their ranges | wrong for loops of different length | an extra legality check |
| The default scheduler is a fixed list for matmul | nothing useful is applied | `SmartScheduler` |

The order of the passes matters too. After `LocalValueNumbering`, `LoopParallelism` refuses every loop, because
the temporary variables of LVN look like dependences, so LVN has to run last. Comparing subscripts as text can
also be unsafe: `LoopParallelism` accepts the prefix sum `x[i] += x[i - 1]`, which then gives wrong results.

### New transformations (`src/swiftpack/smart/`)

The new passes are subclasses of `swiftpack`'s `Transformation` and run in its unchanged pipeline. No
existing file was modified. 70 tests (`test/test_smart_*.py`) check them, with bounds checking and with odd
values of `N`.

The dependence analysis (`deps.py`) is the basis of the other passes. Each subscript is read as "loop variable +
constant", and each pair of accesses to the same array gets a direction (`<`, `=` or `>`) per loop. Anything
that does not fit this form is unknown and treated as a dependence. The analysis answers three questions: which
loops carry a dependence, whether two loops may be exchanged, and whether two nests may be fused. It also
produced Figure 2.

`OnNest` applies an existing pass to a single loop nest. The nest is placed in a temporary module, and the
pass's own legality check and transformation run on it. The exchange that Baseline 2 needs becomes one step with
the existing `LoopExchange`:

```python
(OnNest, {"pass_cls": LoopExchange, "nest": 1, "target_loops": ("i", "j")})    # ij ij ij -> ij ji ij
```

This is legal as long as the exchange is legal inside the nest, because the nests still run in the same
order.

`LoopFusion` is the transformation that GEMVER needs most. It appends the body of one nest to the body of the
previous nest and renames the loop variables to match. Fusion is legal if, for each array that both nests access
and at least one writes, the second nest must touch every element in the same iteration as the first nest, or in
a later one. On GEMVER the check gives three different answers:

| Candidate | Accesses | Answer |
| :--- | :--- | :--- |
| S1 + S2, S2 in its original order | `A[i, j]` and `A[j, i]` | illegal: S2 would read elements that S1 has not updated yet |
| S1 + S2, after exchanging S2 | `A[i, j]` and `A[i, j]` (renamed) | legal: same element, same iteration |
| S3 + S4 | `x[i]` and `x[j]` | illegal: one iteration of S4 needs all of `x` |

These are the same conclusions as in the hand analysis of Baseline 11, and the second row produces its loop.

`UnrollWithRemainder` runs the provided `LoopUnrolling` up to the largest multiple of
the unroll factor and adds a loop for the remaining iterations.

### Scheduler

The default scheduler of `swiftpack` returns the same list for every kernel: LVN, exchange `(j, k)`, tile
`i`, unroll `j` by 32, parallel `k`. GEMVER has no loop `k`, so the exchange and the parallel loop are refused.
Tiling does not change the order, and unrolling without a remainder writes outside the arrays whenever `N`
is not a multiple of 32. What remains is the slow PolyBench code. Even for matmul, its `LoopParallelism(k)`
is refused. The scheduler never looks at the code that it schedules.

The new `SmartScheduler` reads the loop nests first and then chooses the passes. Its rules are the lessons
of Part 1:

| Rule | Decision | Lesson from |
| :--- | :--- | :--- |
| 1. Loop order | the loop in the last subscript of the matrix goes inside, so that accesses are contiguous | Baseline 2 |
| 2. Fusion | neighboring nests that share an array are fused when it is legal | Baseline 11 |
| 3. Parallelism | `prange` on the outermost loop if it carries no dependence, never on an inner loop | Baseline 4 |
| 4. Tiling | reuse is detected and reported, but not tiled, because `LoopTiling` does not change the order | Baselines 5-9 |
| 5. Unrolling, LVN | no unrolling of the inner loop, since LLVM does it already; LVN last | Baselines 16 and 17 |

After each decision the pass is applied to a copy of the code, so that the next rule sees the current state.
Every step has to pass both the new analysis and the legality check of the pass itself. For GEMVER, the
scheduler explains its plan as follows (shortened, full log in
[smart_plan_gemver.txt](gemver_images/smart_plan_gemver.txt)):

```
nest 1 (ij, writes x): A[j, i] has i in the last dimension -> make i innermost: ij -> ji
nest 0 (ij, writes A) + nest 1 (ji, writes x): fuse at depth 2, shared A is read once
nest 0 (ij, writes A, x) + nest 1 (i, writes x): no fusion (one fused iteration touches all of the j range)
nest 0 (ij, writes A, x): serial, outer loop i carries x
nest 2 (ij, writes w): prange over i (outer loop, carries no dependence)
Plan: exchange nest 1 (i, j); fuse nests 0 + 1 at depth 2; prange on nest 2 (i); LVN
```

This is the fused loop of Baseline 11, found from the code alone, followed by a parallel S4. The fused loop itself
stays serial because it carries the sum into `x`. Making it parallel needs the private copies of Baseline 12, a
transformation that `swiftpack` does not have.

The scheduler is not specific to GEMVER. For the matmul kernel of `matmul.md` it chooses the order `ikj` with a
parallel `i` loop, which is the loop of the hand-written `4_parallel_i`. At `N = 512` this gives 263 GFLOP/s,
against 4.4 for the default scheduler ([log](gemver_images/smart_plan_matmul.txt)). The tests also cover
PolyBench `mvt` (exchange and fusion), a recurrence over the rows (correctly left serial), and loops of
different length (exchange refused).

### Performance evaluation

`python benchmarks/gemver_automation.py 4096 eval` compares the best hand-written version, the code
generated by `@swiftpack`, and the best library version. "Best manual" is the fastest Numba baseline that
keeps the data layout.

| Implementation | GFLOP/s | Time (ms) | Abs speedup | Passes over A | Correct |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Best manual: `12_fused_parallel` | 18.06 | 9.29 | 2582x | 3 | PASS |
| `@swiftpack`, default scheduler | 1.54 | 108.61 | 221x | 4 | no: OOB at `N = 129` |
| `@swiftpack`, best schedule of the provided passes | 7.84 | 21.41 | 1121x | 4 | PASS |
| `@swiftpack`, SmartScheduler | 10.61 | 15.81 | 1518x | 3 | PASS |
| Library: `18_blas` | 7.28 | 23.04 | 1041x | 4 | PASS |
| Library: `10_numpy` | 1.82 | 91.97 | 261x | 4 | PASS |
| For reference: `20_colmajor_mk` (different data layout) | 22.88 | 7.33 | 3272x | 2 | PASS |

The SmartScheduler is 6.9 times faster than the default scheduler, 1.35 times faster than the best of all 252
schedules of the provided passes, and 1.46 times faster than BLAS. It reaches 59% of the best manual version. Two
transformations are missing to close the gap: privatization, which lets the fused loop run in parallel (Baseline
12), and unroll-and-jam (Baseline 17b).

Is the plan optimal? No. It is slower than serial Baseline 11 (12.38 GFLOP/s), although it contains the same
fused loop. The difference is the parallel S4. An ablation shows its effect (GFLOP/s, `gemver_automation.py
smart`):

| Plan | Passes | `N = 4096` | `N = 512` |
| :--- | :--- | :--- | :--- |
| SmartScheduler: fused, S4 parallel | 3 | 10.6 | 9.4 |
| the same plan without the `prange` | 3 | 12.6 | 34.8 |
| the same rules without fusion: S1 and S4 parallel | 4 | 10.3 | 14.2 |
| Baseline 11, written by hand | 3 | 12.5 | 35.8 |

The `prange` is legal and the result is correct, but the plan is faster without it. Timed stage by stage, the
parallel S4 saves 0.9 ms, while the serial S1 + S2 of the next call becomes 3.9 ms slower. The likely reason is that
the threads of S4 leave their rows of `A` in the caches of their own cores, and the serial loop then has to collect
every line from there. Baseline 12 does not have this problem, because all of its stages split the rows in the same
way.

This is a limitation of rule 3. The rule looks at one nest at a time and asks only whether a `prange` is legal. It
should also ask whether the other nests that use the same matrix split its rows in the same way. For GEMVER the
improved rule would leave S4 serial, which is the second row of the table. I did not change the rule for
this report, because a new rule has to be measured again, on GEMVER and on other kernels.

The third row shows a second limitation: the scheduler decides before `N` is known. When `A` comes from DRAM, the
extra pass of the unfused plan cancels the gain of its second parallel stage. When `A` fits in cache, the unfused
plan is 1.5 times faster than the plan of the SmartScheduler.

## Conclusion

GEMVER performs only 0.31 floating-point operations per byte of matrix data, so its speed is decided by how
often `A` crosses the memory bus. That model explains the whole progression. Loop exchange gave the largest
single gain because it made every pass read memory in order. Parallel loops and tiling, which work well for
matrix multiplication, did not help, because GEMVER has neither spare bandwidth nor reuse inside a stage.
Fusion raised the limit itself. Together, the changes reduced one call from 24 seconds in Python to 10.2 ms on
one core, 2.3 times faster than BLAS, and to 7.5 ms with a different data layout.

Three lessons go beyond this kernel:

- Transformations depend on each other. The exchange of S2 is what makes the fusion legal, and the data
  layout decides whether the second fusion pays off.
- More information or more threads can hurt. A constant loop start disabled SIMD (17b), and a legal parallel loop
  slowed down the serial loop next to it (SmartScheduler).
- Legality is not enough for a scheduler. 29% of the search space is legal, but only a few programs in it are fast.
  A scheduler has to look at the code. Five simple rules were enough to find the main fusion automatically, and the
  one rule that considered only legality is the one that cost performance.

Three extensions would help most. The first is the improved rule 3, which decides about threads for all nests that
share a matrix together. The second is a privatization pass, which would turn the plan into Baseline 12. The third
is a scheduler that takes `N` and the cache sizes into account. Real tiling, with an exchange that also swaps the
loop ranges, would matter for other kernels.

## How to reproduce

```bash
python benchmarks/gemver_numba_bench.py 4096 md          # main table (also 512 md)
python benchmarks/gemver_numba_bench.py 4096 search      # all 8 loop orders
python benchmarks/gemver_numba_bench.py 4096 breakdown   # time per stage
python benchmarks/gemver_numba_bench.py 4096 threads     # thread sweep
python benchmarks/gemver_numba_bench.py scale            # N = 256 ... 8192
python benchmarks/gemver_numba_bench.py 4096 polybench_c md
python benchmarks/gemver_numba_bench.py 4096 random --budget 1000
python demos/run_roofline.py benchmarks/gemver_numba_bench.py --n 4096 --all --remeasure --l3-mb 32
python benchmarks/gemver_automation.py graphs            # dependence graphs and CFG
python benchmarks/gemver_automation.py 512 ir            # LLVM IR and assembly
python benchmarks/gemver_automation.py 4096 passes       # each provided pass
python benchmarks/gemver_automation.py 4096 search       # all 252 schedules of the provided passes
python benchmarks/gemver_automation.py 4096 smart        # SmartScheduler and ablations (also 512 smart)
python benchmarks/gemver_automation.py 512 matmul        # SmartScheduler on matmul
python benchmarks/gemver_automation.py 4096 eval         # final comparison (after md and search)
pytest -q test/test_smart_*.py
```

## References

1. G. W. Howell, J. W. Demmel, C. T. Fulton, S. Hammarling, and K. Marmol, "Cache efficient
   bidiagonalization using BLAS 2.5 operators," ACM Transactions on Mathematical Software, vol. 34,
   no. 3, 2008. [doi:10.1145/1356052.1356055](https://doi.org/10.1145/1356052.1356055)
2. Basic Linear Algebra Subprograms Technical (BLAST) Forum Standard, 2001.
   [netlib.org/blas/blast-forum](https://www.netlib.org/blas/blast-forum/)
3. L.-N. Pouchet, PolyBench/C: the Polyhedral Benchmark suite, version 4.2.1.
   [web page](https://www.cs.colostate.edu/~pouchet/software/polybench/)
4. S. Williams, A. Waterman, and D. Patterson, "Roofline: an insightful visual performance model for multicore
   architectures," Communications of the ACM, vol. 52, no. 4, pp. 65-76, 2009.
