# cp.async

**Introduced in**: Ampere (SM 8.0). Available on all later architectures.

`cp.async` copies 4, 8, or 16 bytes from global memory directly to shared memory
without involving the calling thread's registers. The issuing warp submits the copy
to the SM's async copy engine and continues executing; the data arrives in shared
memory some time later. Pipelining `cp.async` loads with computation is the primary
technique for hiding global memory latency in Ampere kernels, and is the direct
predecessor to TMA (`cp.async.bulk`) on Hopper.

---

## Virtual Machine Model

### Async copy engine

Each SM has a dedicated async copy engine. When a warp issues `cp.async`, the
instruction is enqueued in the engine's queue and the warp immediately proceeds to
the next instruction. The copy runs in the background — in parallel with warp
execution, with no registers in the calling thread tied up.

This contrasts with a regular `ld.global` followed by `st.shared`:
- `ld.global` blocks the issuing warp for ~200 cycles (L2 hit) to ~500+ cycles (DRAM)
- `cp.async` does not block; the warp is free immediately

The trade-off: you cannot read the destination shared memory location until the copy
has been explicitly waited on via `cp.async.wait_group` or `cp.async.wait_all`.

### Instruction syntax

```ptx
cp.async.{ca|cg}.shared{::cta}.b8  [dst_smem], [src_global], size;
cp.async.{ca|cg}.shared{::cta}.b8  [dst_smem], [src_global], size, src_size;
```

| Parameter | Description |
|---|---|
| `.ca` | Cache the load at all levels (L1 + L2). Use when the source data may be reused. |
| `.cg` | Cache at L2 only, bypass L1. Use for streaming access where L1 reuse is unlikely. |
| `[dst_smem]` | Destination address in shared memory. Must be 4-byte aligned (16-byte aligned for size=16). |
| `[src_global]` | Source address in global memory. Must be naturally aligned to `size` bytes. |
| `size` | Transfer size in bytes: 4, 8, or 16. Encoded as `.b32`, `.b64`, `.b128` in the ISA. |
| `src_size` | Optional: actual number of bytes to copy (≤ `size`). Remaining bytes are zero-filled. Useful for padding at tile edges. |

!!! note "No register intermediary"
    Unlike `ld.global` + `st.shared`, `cp.async` does not involve any of the thread's
    registers. The data path goes directly from L2/DRAM to the shared memory bank.
    This is why it cannot apply arithmetic transformations — it is a pure copy.

### Async copy groups: commit and wait

In-flight `cp.async` operations are organized into **groups** using two instructions:

```ptx
cp.async.commit_group;          // close the current group; start a new one
cp.async.wait_group  N;         // wait until at most N groups are still in flight
cp.async.wait_all;              // wait for all groups (equivalent to wait_group 0)
```

Think of groups as pipeline stages:

- Each `cp.async` issued since the last `commit_group` belongs to the **current group**
- `commit_group` seals the current group and opens a new one
- `wait_group N` blocks the calling warp until all but the N most recently committed
  groups have completed

This is the mechanism for a **multi-stage software pipeline**: issue stage 0 copies,
commit, issue stage 1 copies, commit, then wait on stage 0, compute on stage 0 data,
issue stage 2 copies, commit, wait on stage 1, etc.

After `cp.async.wait_group N` returns, all completed groups' data is **coherent** in
shared memory and ready to be read.

### Memory ordering

`cp.async.wait_group` also acts as a memory fence for the completed copies: all
shared memory writes from those copies are visible to subsequent shared memory reads
in the calling thread. No additional `bar.sync` is needed between `wait_group` and
reading the destination — but you **do** need `bar.sync` if other threads in the CTA
(not just the issuing warp) need to see the data.

---

## Motivating Use Cases

### Ampere tiled GEMM: hiding global memory latency

In a tiled matrix multiply, the inner loop loads a K-dimension tile of A and B from
global memory into shared memory, then computes `mma.sync` on those tiles. The
tiles are typically 128×32 or 64×32 elements of fp16, fitting in a few KB of shared
memory each.

Without `cp.async`, the load sequence is:
1. `ld.global` for all elements of the A tile — warp stalls for each cache miss
2. Write registers to shared memory via `st.shared`
3. `bar.sync` — wait for all threads
4. `mma.sync` computation

With `cp.async` and double buffering:
1. Pre-issue `cp.async` for tile `i+1` into buffer 1
2. `bar.sync` — wait for tile `i` (in buffer 0) to be ready
3. `mma.sync` on tile `i` from buffer 0 — while the global memory fetch for `i+1` runs in parallel
4. Swap buffers and repeat

The global memory latency for tile `i+1` is hidden behind the computation on tile
`i`. On A100, this is the difference between achieving 50% and 85%+ of peak FLOP/s.

### FlashAttention on Ampere

FlashAttention's K and V tile loads are the primary candidate for `cp.async`. The Q
tile is small enough to keep in registers (or reload cheaply), but K and V tiles
(e.g. 64×64 fp16 = 8KB each) benefit significantly from async prefetching. The
pattern is identical to GEMM double buffering: load the next K/V tile asynchronously
while computing attention scores on the current tile.

### Why `cp.async.cg` (bypass L1) for K/V loads?

K and V tiles are typically accessed once per query step — there is no temporal
reuse within the L1 cache. Using `.cg` (cache at L2, bypass L1) avoids polluting
the L1 with data that will not be reused, preserving L1 capacity for the Q tile and
the partial sums that do benefit from caching.

---

## Related Commands and Flow

`cp.async` is part of a four-instruction pipeline on Ampere:

```
Iteration i:
  cp.async (issue tile i+1 into buffer (i+1)%stages)
  cp.async.commit_group
         │
         │ (global memory fetch in flight)
         │
  cp.async.wait_group (N_stages - 1)   ← wait for tile (i-N+1) to land
         │
  bar.sync  0                           ← ensure all threads see the data
  (if needed; depends on whether other warps also need this tile)
         │
  ldmatrix    ← distribute tile from smem into mma.sync register fragments
         │
  mma.sync    ← compute on the just-loaded tile
         │
  (back to top: issue next cp.async)
```

**[`ldmatrix`](ldmatrix.md)**: distributes the tile from shared memory into the
specific register layout that `mma.sync` expects. It is the natural consumer of
`cp.async`-loaded tiles on Ampere.

**[`mma.sync`](mma_sync.md)**: the compute instruction that runs while `cp.async`
is loading the next tile. Together they form the Ampere pipeline.

**[`bar.sync`](bar_sync.md)**: needed after `cp.async.wait_group` if multiple warps
in the CTA will read the loaded tile (all warps need to wait before the first reads).

**[`cp.async.bulk` (TMA)](cp_async_bulk.md)**: the Hopper successor. TMA operates at
tile granularity rather than cache-line granularity, is issued by a single thread
rather than all threads, and signals completion via `mbarrier` rather than the
commit/wait_group mechanism. On Hopper, prefer TMA for new kernels.

---

## Code Snippet

The following shows a double-buffered tile load for an Ampere GEMM kernel. Two
shared memory buffers (`buf[0]` and `buf[1]`) alternate: while `mma.sync` computes
on one buffer, `cp.async` fills the other.

```ptx
// ─────────────────────────────────────────────────────────────────
// Shared memory: two buffers for A tile, two for B tile.
// Each buffer holds a 64×32 fp16 tile = 4096 bytes.
// ─────────────────────────────────────────────────────────────────
.shared .align 16  .b16  smem_a[2][2048];   // 2 buffers × 64×32 fp16
.shared .align 16  .b16  smem_b[2][2048];   // 2 buffers × 32×32 fp16

// ─────────────────────────────────────────────────────────────────
// Prologue: issue the first tile's cp.async before entering the loop.
//
// Each thread is responsible for a subset of the tile elements.
// %src_a and %src_b are per-thread global memory pointers to the
// first tile's rows/columns.
// ─────────────────────────────────────────────────────────────────
cp.async.cg.shared::cta.b128  [smem_a[0] + %a_offset], [%src_a], 16;
cp.async.cg.shared::cta.b128  [smem_b[0] + %b_offset], [%src_b], 16;
cp.async.commit_group;   // group 0: tile 0

// ─────────────────────────────────────────────────────────────────
// Main K-tile loop.
// %k_iter counts from 0 to (K/tile_k - 1).
// %cur  = k_iter & 1  (current compute buffer)
// %next = 1 - %cur    (next prefetch buffer)
// ─────────────────────────────────────────────────────────────────
LOOP:

// Step 1: Issue cp.async for tile (k_iter + 1) into the NEXT buffer.
// This runs in the background while we compute on the current buffer.
// Advance global pointers by one tile's worth of elements.
add.u64   %src_a, %src_a, %tile_stride_a;
add.u64   %src_b, %src_b, %tile_stride_b;

cp.async.cg.shared::cta.b128  [smem_a[%next] + %a_offset], [%src_a], 16;
cp.async.cg.shared::cta.b128  [smem_b[%next] + %b_offset], [%src_b], 16;
cp.async.commit_group;   // group (k_iter+1): tile (k_iter+1)

// Step 2: Wait for tile k_iter (current group) to land.
// wait_group 1 means: wait until at most 1 group is still in flight.
// The "1 in flight" is the group we just committed (tile k_iter+1).
// This returns once tile k_iter has been written to smem_a/b[%cur].
cp.async.wait_group  1;

// Step 3: Ensure all threads in the CTA see the completed writes.
// Required because other warps in the CTA will also read smem_a/b[%cur].
bar.sync  0;

// Step 4: Load register fragments from the current smem buffer.
// ldmatrix distributes the 64×32 A tile across the warp's registers
// in exactly the layout that mma.sync expects for its A operand.
ldmatrix.sync.aligned.x4.m8n8.shared::cta.b16
    {%ra0, %ra1, %ra2, %ra3},       // 4 × 8×8 fragments → 4 registers
    [smem_a[%cur] + %a_offset];

ldmatrix.sync.aligned.x4.trans.m8n8.shared::cta.b16
    {%rb0, %rb1, %rb2, %rb3},       // B fragment, transposed on load
    [smem_b[%cur] + %b_offset];

// Step 5: Compute mma.sync on the loaded fragments.
// This runs while cp.async is loading tile (k_iter+1) in the background.
// The overlap between steps 2–5 and the background copy is the pipeline.
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
    {%acc0, %acc1, %acc2, %acc3},   // D = A×B + C (accumulate into %acc)
    {%ra0, %ra1, %ra2, %ra3},       // A fragment
    {%rb0, %rb1},                   // B fragment
    {%acc0, %acc1, %acc2, %acc3};   // C (same as D: accumulate in-place)

// Swap current/next buffer, advance loop counter, repeat.
xor.b32  %cur, %cur, 1;
xor.b32  %next, %next, 1;
sub.u32  %k_remaining, %k_remaining, 1;
setp.gt.u32  %p, %k_remaining, 0;
@%p  bra  LOOP;

// ─────────────────────────────────────────────────────────────────
// Epilogue: wait for the last in-flight group and drain the pipeline.
// ─────────────────────────────────────────────────────────────────
cp.async.wait_all;
bar.sync  0;
// Final mma.sync for the last tile (not shown — mirrors the loop body).
```

The key structure to observe: `cp.async.commit_group` is called **before**
`cp.async.wait_group` within the same iteration. This means:

- At `wait_group 1`: groups in flight are `{tile k_iter+1}` (the one we just
  committed) and possibly `{tile k_iter}` (from the previous iteration's commit).
  `wait_group 1` waits until only 1 remains — i.e. tile `k_iter` has landed.
- While `ldmatrix` + `mma.sync` run, tile `k_iter+1`'s `cp.async` is in flight.

This is the canonical double-buffer (2-stage) pipeline. A 3-stage pipeline would
issue two tiles ahead and use `wait_group 2`, giving the async engine more time to
hide latency at the cost of 3× the shared memory for tile buffers.

---

## FAQ

**1. Why can't I just use `ld.global` into registers and then `st.shared`?**

Two costs: (1) the warp stalls for the full global memory latency (~200–500 cycles),
tying up the warp and its registers until the load returns; (2) the data must pass
through the warp's register file, consuming register pressure. `cp.async` avoids
both: no stall, no register involvement. The SM's async copy engine handles the
transfer independently.

**2. Can every thread in a warp issue its own `cp.async`, or do they need to be coordinated?**

Each thread issues its own `cp.async` independently. In a typical tile-load pattern,
32 threads each issue one or more `cp.async` instructions to cover their portion of
the tile, with each thread computing its own `dst` and `src` pointers. They all belong
to the same group (sealed by the next `commit_group`), so `wait_group` waits for all
of them collectively.

**3. What is the zero-fill (`src_size`) argument for?**

The second size argument specifies how many bytes to actually copy; remaining bytes
in the `size`-byte transfer are zero-filled. This is useful at tile boundaries: if
the last tile of a matrix dimension is smaller than the tile size, you can still issue
the same `cp.async` instruction and have the padding automatically zeroed. Without
this, you'd need a predicated branch to skip out-of-bounds loads.

**4. How does `cp.async` interact with L1 cache — when should I use `.ca` vs `.cg`?**

`.ca` (cache at all levels) allocates the loaded data in both L1 and L2. Use this
when the source data will be reused within the kernel — for example, if the same
global memory tile is accessed multiple times across different warps.
`.cg` (cache at L2 only, bypass L1) is better for streaming patterns where the data
is read once, loaded into shared memory, and not accessed from global memory again.
For K/V tile loads in attention, `.cg` is the right choice: it avoids polluting L1
with data that won't be reused from global memory, preserving L1 for addresses that do.

**5. How does `cp.async` relate to TMA (`cp.async.bulk`) on Hopper — should I use both?**

`cp.async` and TMA solve the same problem (async global→shared transfer) but at
different levels of abstraction. `cp.async` is issued per-thread at cache-line
granularity (4/8/16 bytes); TMA is issued once per warpgroup for an entire
multi-dimensional tile, with hardware managing addressing and swizzle. On Hopper,
TMA is strictly more capable: lower instruction overhead, no per-thread addressing
arithmetic, `mbarrier` integration, and support for multi-dimensional layouts.
For new Hopper kernels, TMA is the preferred path. `cp.async` remains relevant
on Ampere, and may appear in Hopper kernels that need backward compatibility or
fine-grained control over individual loads.
