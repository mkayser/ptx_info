# wgmma.mma_async

**Introduced in**: Hopper (SM 9.0). Available on Blackwell (SM 10.0+).

`wgmma.mma_async` is the warpgroup-level asynchronous matrix multiply-accumulate
instruction. It operates across all 128 threads of a warpgroup (4 consecutive warps)
and dispatches computation to the Tensor Core units asynchronously — the warpgroup
can issue subsequent `wgmma` calls before earlier ones complete, enabling a
sustained pipeline of in-flight operations. The result accumulates into a set of
registers distributed across the 128 threads.

This is the primary FLOP-generating instruction for transformer kernels on Hopper.
On H100, a single SM can sustain ~1000 TFLOP/s of fp16 through `wgmma`; getting
close to that number requires pipelining it with TMA loads via `mbarrier` so the
Tensor Cores are never waiting for data.

---

## Virtual Machine Model

### Warpgroup execution model

A warpgroup is a group of **4 consecutive warps** (128 threads) that must be
**converged** (all executing the same instruction) when `wgmma.mma_async` is issued.
The SM dispatches the operation to the Tensor Core units as a unit; the 128 threads
do not each perform independent multiplications. If any thread in the warpgroup
diverges (e.g. due to a conditional branch), the result is undefined.

All 128 threads must call `wgmma.mma_async` with identical arguments, except for
the accumulator registers (which are per-thread fragments of the output tile).

### Instruction syntax

```ptx
wgmma.mma_async.sync.aligned.mMnNkK.dtype.atype.btype
    d_regs,          // accumulator: output registers (in-out, per thread fragment)
    a_desc_or_regs,  // A operand: shared memory descriptor OR register array
    b_desc,          // B operand: shared memory descriptor (always smem)
    scale_d,         // 1 = accumulate into d_regs; 0 = overwrite
    scale_a,         // input scale (1 or -1)
    scale_b,         // input scale (1 or -1)
    trans_a,         // 0 = no transpose, 1 = transpose A (register path only)
    trans_b;         // 0 = no transpose, 1 = transpose B
```

### Shape encoding

The shape `mMnNkK` specifies the tile dimensions. For fp16/bf16 accumulating to fp32,
the supported shapes include:

| Shape | M | N | K | Notes |
|---|---|---|---|---|
| `m64n64k16` | 64 | 64 | 16 | Smallest N |
| `m64n128k16` | 64 | 128 | 16 | Common in attention |
| `m64n256k16` | 64 | 256 | 16 | Largest N |

M is always 64 for fp16/bf16. K is 16 for fp16/bf16 (32 for tf32, 64 for int8).

### Accumulator register layout

For shape `m64n128k16` with fp32 accumulators:
- Output tile: 64 × 128 = 8192 elements
- Per thread: 8192 / 128 threads = **64 fp32 registers**

These 64 registers are distributed in a specific pattern across the 128 threads.
You never directly address them by index — they are held in named register groups
in PTX (e.g. `{%acc0, %acc1, ..., %acc63}`). The pattern is defined by the PTX ISA
for each shape and matches what `wgmma` expects when accumulating.

!!! warning "Register pressure"
    For `m64n128k16`, 64 fp32 accumulator registers per thread is substantial.
    A warpgroup also needs registers for loop indices, addresses, and predicate
    values. This is why `setmaxnreg` is used in practice: the consumer warpgroup
    calls `setmaxnreg.inc 232` to claim the register budget it needs, and the
    producer warpgroup calls `setmaxnreg.dec 40` to release what it doesn't use.

### Operand sources

**A operand**: either
- A **shared memory descriptor** (`.a_desc`) — the warpgroup reads the A tile from
  shared memory via the descriptor. This is the typical Hopper path.
- A **register array** — each thread provides a fragment of A from its registers.
  Used when A is computed (e.g. from a previous `wgmma`) rather than loaded.

**B operand**: always a **shared memory descriptor**. B must always come from shared
memory. The descriptor encodes the address, dimensions, and swizzle pattern.

### Asynchronous execution and commit/wait

`wgmma.mma_async` returns immediately in the issuing warpgroup — the computation
may still be in progress. To ensure a set of operations has completed before reading
accumulators:

```ptx
wgmma.commit_group.sync.aligned;    // commit all in-flight wgmma ops as a group
wgmma.wait_group.sync.aligned  N;   // wait until at most N groups are still in flight
```

`wgmma.wait_group 0` waits for all committed groups to complete. This is analogous
to `cp.async.commit_group` / `wait_group` for TMA loads.

!!! note "Reading accumulators"
    You may not read accumulator registers until after a `wgmma.wait_group` that
    covers the operations that wrote them. Reading accumulators while a `wgmma`
    is in flight produces undefined results.

---

## Motivating Use Cases

### FlashAttention-3: QK^T and PV on H100

FlashAttention's inner loop performs two matrix multiplications per KV block:
1. `scores = Q × K^T` — a (seqlen_q_tile × head_dim) × (head_dim × seqlen_k_tile) multiply
2. `output += softmax(scores) × V` — a (seqlen_q_tile × seqlen_k_tile) × (seqlen_k_tile × head_dim) multiply

On Hopper, both are executed as `wgmma.mma_async`. The key to high performance
is that `wgmma` is async: the consumer warpgroup can have the next tile's `wgmma`
instruction in flight while waiting for the current tile's `mbarrier` to signal
TMA completion. The Tensor Cores are never idle.

FA3 achieves >75% of H100's theoretical FLOP/s for large sequence lengths precisely
because the TMA load latency is fully hidden behind `wgmma` computation.

### Why not use `mma.sync` on Hopper?

`mma.sync` is warp-level (32 threads) and synchronous. On Hopper, it still works,
but `wgmma.mma_async` is strictly better for large tiles:

- **4× the throughput** per instruction issue (128 vs 32 threads)
- **Async**: the warpgroup is not blocked waiting for completion
- **Smem operands**: A and B come from shared memory via descriptors, matching
  the TMA pipeline model. With `mma.sync`, you must manually distribute operands
  using `ldmatrix`, which requires explicit register layout management.

The trade-off is that `wgmma` requires full warpgroup convergence and more register
budget — simpler kernels on Hopper still use `mma.sync`.

---

## Related Commands and Flow

`wgmma.mma_async` is the compute kernel of the Hopper tile pipeline. It always
appears within a larger sequence:

```
Each loop iteration (one K tile):
─────────────────────────────────────────────────────────────────────
  [Producer warpgroup]            [Consumer warpgroup]
  elect.sync → pick lead thread
  mbarrier.arrive.expect_tx       ← phase token passed to consumer
  cp.async.bulk.tensor            ← TMA issues async DMA
                                  mbarrier.wait   ← wait for TMA to finish
  (already issuing next tile)     wgmma.mma_async ← compute on loaded tile
                                  wgmma.mma_async ← may chain multiple K steps
                                  wgmma.commit_group
  (next tile TMA lands)           wgmma.wait_group 0
                                  (read accumulators: softmax, rescale, etc.)
─────────────────────────────────────────────────────────────────────
```

**[`mbarrier`](mbarrier.md)**: the synchronization primitive the consumer uses to
know TMA has finished writing shared memory. `mbarrier.wait` must complete before
`wgmma.mma_async` reads from the smem descriptor.

**[`cp.async.bulk.tensor` (TMA)](cp_async_bulk.md)**: populates the shared memory
tile that `wgmma` consumes. The B (and sometimes A) descriptors passed to `wgmma`
point to this tile.

**[`elect.sync`](elect_sync.md)**: selects the single producer thread that issues
the TMA instruction, since `cp.async.bulk.tensor` is a singleton operation.

**[`setmaxnreg`](setmaxnreg.md)**: called at kernel startup by each warpgroup to
carve out the register budget appropriate for its role (producer: few; consumer: many).

**[`wgmma.commit_group` / `wgmma.wait_group`]**: the async pipeline control for
`wgmma` itself, analogous to `cp.async.commit_group` / `wait_group` for TMA.

---

## Code Snippet

The following shows the consumer warpgroup's inner loop for one sequence of KV
tiles in a FlashAttention-style kernel. It assumes the producer warpgroup has
already issued TMA loads and passed the phase tokens via shared memory.

```ptx
// ─────────────────────────────────────────────────────────────────
// Register declarations (consumer warpgroup)
// ─────────────────────────────────────────────────────────────────

// Accumulator registers for QK^T output tile (m64n128k16, fp32 accum).
// 64 fp32 registers per thread, distributed across 128 threads.
// Named as a contiguous group — wgmma reads and writes these atomically.
.reg .f32  %acc<64>;

// Phase tokens from the producer warpgroup, one per pipeline stage.
// In a double-buffered kernel, stage 0 and stage 1 alternate.
.reg .b64  %phase_token;

// Shared memory descriptors for K and V tiles (encoding smem address + layout).
.reg .b64  %k_desc, %v_desc;

// ─────────────────────────────────────────────────────────────────
// Step 1: Initialize accumulators to zero before the K-tile loop.
//
// scale_d = 0 on the first call overwrites accumulators.
// On subsequent calls, scale_d = 1 accumulates into them.
// ─────────────────────────────────────────────────────────────────
// (accumulators are zero-initialized implicitly via scale_d=0 on first wgmma)

// ─────────────────────────────────────────────────────────────────
// K-tile loop body (one iteration shown; typically ~8–16 iterations)
// ─────────────────────────────────────────────────────────────────

// Wait for the TMA load of the K tile (stage 0) to complete.
// %phase_token was captured by the producer before the TMA issue
// and written to shared memory for the consumer to read.
mbarrier.wait.shared::cta.b64  [mbar_k_stage0], %phase_token;

// Issue wgmma for QK^T: D = Q (from registers) × K^T (from smem).
//
// Arguments:
//   {%acc0,...,%acc63} — accumulator (output + input for accumulation)
//   [%q_regs]         — A = Q tile, from registers (the Q tile is kept
//                       in registers across the entire K-tile loop)
//   [%k_desc]         — B = K tile, from shared memory via descriptor
//   1,                — scale_d: 1 = accumulate (0 would overwrite)
//   1, 1,             — scale_a, scale_b: no negation
//   0, 1;             — trans_a=0 (Q not transposed),
//                       trans_b=1 (K is transposed for QK^T)
//
// This call returns immediately. Tensor Cores are now working.
wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16
    {%acc0, %acc1, %acc2,  %acc3,  %acc4,  %acc5,  %acc6,  %acc7,
     %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15,
     // ... 64 registers total, truncated for readability
     %acc48, %acc49, %acc50, %acc51, %acc52, %acc53, %acc54, %acc55,
     %acc56, %acc57, %acc58, %acc59, %acc60, %acc61, %acc62, %acc63},
    [%q_regs],
    [%k_desc],
    1, 1, 1, 0, 1;

// While Tensor Cores are computing QK^T, we can prepare descriptors
// for the next stage, update loop counters, etc. The warpgroup is not stalled.

// Commit this wgmma operation as a group, then wait for it to finish.
// In a multi-stage pipeline, we would issue multiple wgmma calls
// before committing and waiting (wgmma.wait_group 1 to keep one in flight).
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned  0;

// ─────────────────────────────────────────────────────────────────
// Accumulators now hold the QK^T tile for this K-tile iteration.
//
// Each thread's %acc0..%acc63 collectively form the 64×128 output
// tile, partitioned by the wgmma fragment layout.
//
// Next steps (not shown):
//   1. Online softmax: reduce the row-max across the accumulator
//      fragment using shfl.sync, then rescale old accumulators
//      and exponentiate the new scores.
//   2. Repeat with wgmma for PV: multiply softmax output by V tile.
//   3. After all K-tile iterations, write output to global memory.
// ─────────────────────────────────────────────────────────────────
```

The key insight the snippet illustrates: `wgmma.mma_async` returns **before the
Tensor Cores have finished**, and `wgmma.commit_group` / `wait_group` are the
mechanism to synchronize on completion. In a real pipelined kernel, the `wait_group`
call is deferred as long as possible — ideally until just before the accumulators
are needed for the next stage of computation (e.g. the online softmax rescaling) —
giving the Tensor Cores maximum time to operate in the background.

---

## FAQ

**1. What does "warpgroup convergence" actually mean, and what breaks if it isn't met?**

All 128 threads in the warpgroup must be executing the same `wgmma.mma_async`
instruction at the same time. The SM's scheduling hardware dispatches the operation
as a single unit across all 4 warps. If any warp is doing something else (e.g.
took a branch before the `wgmma`), the hardware behavior is undefined — in practice
this typically produces silently wrong accumulator values or hangs. CUDA's warpgroup
programming model requires that all code paths either all execute or all skip a
given `wgmma`, without exception. This is why `elect.sync` (not `setp.eq %tid.x, 0`)
is used for singleton operations in the producer: you cannot branch some warps away
from the warpgroup's main execution path.

**2. Can I read an accumulator register while a `wgmma` is in flight?**

No. The accumulator registers are physically held in the Tensor Core's register
file while an operation is in progress, and reading them before `wgmma.wait_group`
produces undefined results. This is different from `mma.sync`, which is synchronous —
with `mma.sync`, registers are immediately readable after the instruction completes.
The benefit is that `wgmma` can pipeline: a second `wgmma` call using the same
accumulator registers can be issued before the first finishes, with the hardware
chaining the results.

**3. What is the smem descriptor and how is it constructed?**

The descriptor is a 64-bit value encoding the shared memory base address, the tile
dimensions, the leading dimension stride, and the swizzle mode (how addresses are
scrambled to avoid shared memory bank conflicts). It is constructed using the
`mma.desc` instruction or precomputed at kernel launch and passed as a parameter.
The swizzle mode must match how the TMA loaded the tile — a mismatch produces
silently wrong results. In CUTLASS, this is handled by the `smem_desc` abstraction;
in hand-written PTX, it requires careful alignment between TMA descriptor
construction and `wgmma` descriptor construction.

**4. How many `wgmma` operations can be in flight simultaneously?**

The hardware has a limited number of in-flight `wgmma` slots (implementation-defined,
typically 2–4). `wgmma.commit_group` creates a fence between groups, and
`wgmma.wait_group N` waits until at most N groups are still in-flight. In a double-
buffered kernel, `wgmma.wait_group 1` keeps one group in flight while preparing the
next, maximizing Tensor Core utilization.

**5. How does `wgmma` interact with `mma.sync` — can I mix them in the same kernel?**

They can coexist in the same kernel but should not be mixed within the same warpgroup's
critical path. `mma.sync` is warp-level and synchronous; `wgmma.mma_async` is
warpgroup-level and async. Using both for the same accumulator would require careful
synchronization and provides no benefit. The typical pattern is: use `wgmma` for the
main compute-intensive loops, and `mma.sync` only if a specific sub-operation (e.g.
a small auxiliary computation) genuinely cannot use the warpgroup model.
