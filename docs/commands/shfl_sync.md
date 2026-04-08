# shfl.sync

**Introduced in**: Volta (SM 7.0) for the `.sync` form (the earlier `shfl` without
a mask argument was deprecated at Volta and removed at Ampere). Available on all
later architectures.

`shfl.sync` reads a 32-bit register value from any other lane (thread) in the same
warp, identified by lane index. Four variants address which lane is the source: `idx`
(arbitrary lane), `up` (relative to current lane, clamped), `down` (relative, clamped),
and `bfly` (XOR of lane index — the butterfly pattern). It is the primitive building
block for warp reductions, prefix scans, and broadcasts — all without touching shared
memory or issuing any load/store instructions.

---

## Virtual Machine Model

### Lanes and the warp

A warp has 32 threads, numbered lane 0 through lane 31. Each lane has an independent
register file. `shfl.sync` reads a register from a source lane and writes the result
to a destination register in the calling lane. The source and destination may be in
different lanes.

**No memory is involved.** The transfer happens entirely within the SM's register
file routing network. This makes `shfl.sync` the fastest possible inter-thread
communication within a warp.

### Instruction syntax

```ptx
shfl.sync.mode.b32  dst, src, sel, clamp_seg, membermask;
```

| Parameter | Description |
|---|---|
| `dst` | Destination register (in the calling thread) that receives the source lane's value |
| `src` | Source register (from the **target** lane's register file) |
| `sel` | Selection operand; meaning depends on `mode` |
| `clamp_seg` | Upper half: segment size for `up`/`down`; lower half: clamp value. For full-warp ops: `0x1f` (clamp = 31, segment = 0) |
| `membermask` | 32-bit mask of which lanes participate. All masked lanes must execute the instruction together. Typically `0xffffffff` for a full warp. |

`shfl.sync` is `.b32` only — it transfers exactly 32 bits. For 64-bit values (e.g.
`f64` or `b64`), issue two separate `shfl.sync` instructions on the low and high 32
bits.

### The four modes

#### `idx` — read from an arbitrary lane

```ptx
shfl.sync.idx.b32  dst, src, lane_idx, 0x1f, membermask;
```

Every participating lane reads from lane number `lane_idx`. Used for broadcasts
(all lanes reading from lane 0) and gather operations.

**Source lane**: `lane_idx & 0x1f` (masked to 5 bits).

#### `up` — read from a lower-numbered lane

```ptx
shfl.sync.up.b32  dst, src, delta, clamp, membermask;
```

Each lane reads from lane `max(current_lane - delta, first_lane_in_segment)`.
Used for prefix scans (each lane needs the result from the lane below it).

**Source lane**: `current_lane - delta`, clamped to `clamp` (typically `0`).

#### `down` — read from a higher-numbered lane

```ptx
shfl.sync.down.b32  dst, src, delta, clamp, membermask;
```

Each lane reads from lane `min(current_lane + delta, last_lane_in_segment)`.
Symmetric to `up`; used in suffix scans.

**Source lane**: `current_lane + delta`, clamped to `clamp` (typically `31`).

#### `bfly` — XOR lane index (butterfly)

```ptx
shfl.sync.bfly.b32  dst, src, xor_mask, 0x1f, membermask;
```

Each lane reads from lane `current_lane XOR xor_mask`. This is the key instruction
for butterfly reduction trees: with `xor_mask = 16, 8, 4, 2, 1` in five successive
calls, every pair of lanes exchanges values at each "stage" of a tree reduction.

**Source lane**: `current_lane ^ xor_mask`.

### Predicate output (optional)

A second output operand `dst_p` can be declared to receive a predicate indicating
whether the source lane was in-bounds (i.e., whether the shuffle actually reached
a valid lane). This is useful with `up`/`down` when lanes at the boundary read from
themselves rather than a neighbor:

```ptx
shfl.sync.up.b32  dst|dst_p, src, delta, 0x1f, 0xffffffff;
```

### Sync guarantee

The `.sync` suffix means: before any lane reads a source register, all lanes in
`membermask` must have reached this instruction. This prevents a fast lane from
reading stale data from a lane that hasn't yet written its source register.

---

## Motivating Use Cases

### Softmax: warp-level max and sum reduction

The softmax computation over a row of attention scores requires two warp reductions:
first a **max** (for numerical stability), then a **sum** (for normalization). Both
can be done with `shfl.sync.bfly` in 5 steps (log₂(32)), without touching shared
memory.

On Hopper, this is the heart of the online softmax in FlashAttention: as each K tile
completes its `wgmma` computation, each thread holds a fragment of the 64×128 score
tile. A warp reduction across the N dimension gives each thread the row-wise max and
sum it needs to rescale the accumulators.

### All-reduce within a warp for gradient accumulation

In a backward-pass kernel where each thread computes a partial gradient and all
threads need the full sum, `shfl.bfly` gives the all-reduce in 5 steps — vastly
cheaper than writing to shared memory and doing a `bar.sync`.

### Warp-level prefix sum for work scheduling

In a sparse attention kernel that skips zero-valued blocks, a `shfl.sync.up`-based
prefix scan across the warp tells each lane how many blocks its "branch" is
responsible for — used to partition work without per-thread global atomics.

### Broadcast from lane 0

When one thread computes a scalar result (e.g. the denominator in softmax) that all
other threads need, `shfl.sync.idx` with `lane_idx = 0` broadcasts it to all lanes
in a single instruction.

---

## Related Commands and Flow

`shfl.sync` handles the intra-warp level of a reduction. Real kernels typically
compose it with instructions at coarser granularity:

```
Thread-local accumulation
        │
        ▼
shfl.sync.bfly  (5 rounds → warp-level result on lane 0)
        │
  ┌─────┴──────────────────┐
  │ Result needed only      │ Result needed by all warps in CTA
  │ within this warp?       │
  ▼                         ▼
  Done                  lane 0 writes to shared memory
                             │
                         bar.sync  (all warps done writing)
                             │
                        one warp does final shfl.sync reduction
                        across the per-warp values in smem
                             │
                         atom.global.add  (if result needed across CTAs)
```

**[`vote.sync`](vote_sync.md)**: complement to `shfl.sync` for predicate-valued
data — `vote.ballot_sync` is the warp-reduce for booleans.

**[`bar.sync`](bar_sync.md)**: required when the warp-reduce result in lane 0 needs
to be shared across warps via shared memory.

**[`atom.global`](atom_global.md)**: handles the cross-CTA level when the total
across all warps and CTAs is needed (e.g. global gradient accumulation).

**[`mma.sync`](mma_sync.md) / [`wgmma.mma_async`](wgmma_mma_async.md)**: the
instructions that produce the per-thread values that `shfl.sync` reduces. In FA3,
the online softmax warp-reduce over `wgmma` accumulators is one of the most
performance-critical uses of `shfl.sync`.

---

## Code Snippet

The following shows a warp-level max-then-sum reduction, the exact pattern used in
FlashAttention's online softmax. Each thread enters with a local value `%local_max`
or `%local_sum`; all threads exit with the warp-wide result.

```ptx
// ─────────────────────────────────────────────────────────────────
// Warp-level maximum reduction using butterfly shuffle
//
// Context: each of the 32 lanes holds one element of a row of
// attention scores (post-wgmma). We need the row-maximum for
// the numerical stability shift: scores -= max(scores).
// ─────────────────────────────────────────────────────────────────
.reg .f32  %val, %other;
// ... %val is initialized to this thread's local score fragment

// Round 1: each lane exchanges with the lane XOR'd by 16.
// After this round, each lane holds max(lane, lane^16).
shfl.sync.bfly.b32  %other, %val, 16, 0x1f, 0xffffffff;
max.f32             %val, %val, %other;

// Round 2: XOR by 8. Each lane now holds the max of 4 lanes.
shfl.sync.bfly.b32  %other, %val, 8, 0x1f, 0xffffffff;
max.f32             %val, %val, %other;

// Round 3: XOR by 4. Max of 8 lanes.
shfl.sync.bfly.b32  %other, %val, 4, 0x1f, 0xffffffff;
max.f32             %val, %val, %other;

// Round 4: XOR by 2. Max of 16 lanes.
shfl.sync.bfly.b32  %other, %val, 2, 0x1f, 0xffffffff;
max.f32             %val, %val, %other;

// Round 5: XOR by 1. Max of all 32 lanes.
shfl.sync.bfly.b32  %other, %val, 1, 0x1f, 0xffffffff;
max.f32             %val, %val, %other;

// All 32 lanes now hold the warp-wide maximum in %val.
// This is the key property of butterfly reduction: every lane
// gets the final result, not just lane 0.
// No shared memory write, no bar.sync — ~5 cycles total.

// ─────────────────────────────────────────────────────────────────
// Apply the stability shift and compute exp() for sum reduction.
//
// Each lane subtracts the row max and exponentiates its local score.
// This is the numerically stable softmax transformation.
// ─────────────────────────────────────────────────────────────────
sub.f32   %score, %score, %val;   // score -= row_max
ex2.approx.f32  %exp_score, %score;  // exp2(score * log2(e)) ≈ exp(score)
                                      // PTX uses ex2 (base-2 exp); multiply
                                      // score by log2(e) beforehand for exp.

// ─────────────────────────────────────────────────────────────────
// Sum reduction: identical butterfly pattern, using add instead of max.
//
// Each lane enters with %exp_score; all lanes exit with the warp sum.
// ─────────────────────────────────────────────────────────────────
mov.f32   %sum, %exp_score;

shfl.sync.bfly.b32  %other, %sum, 16, 0x1f, 0xffffffff;
add.f32             %sum, %sum, %other;
shfl.sync.bfly.b32  %other, %sum, 8,  0x1f, 0xffffffff;
add.f32             %sum, %sum, %other;
shfl.sync.bfly.b32  %other, %sum, 4,  0x1f, 0xffffffff;
add.f32             %sum, %sum, %other;
shfl.sync.bfly.b32  %other, %sum, 2,  0x1f, 0xffffffff;
add.f32             %sum, %sum, %other;
shfl.sync.bfly.b32  %other, %sum, 1,  0x1f, 0xffffffff;
add.f32             %sum, %sum, %other;

// All lanes now hold the warp-wide sum of exp(scores) in %sum.

// ─────────────────────────────────────────────────────────────────
// Normalize to get softmax output.
//
// Each lane divides its exp(score) by the warp-wide sum.
// rcp.approx gives a fast reciprocal; full division would use div.f32.
// ─────────────────────────────────────────────────────────────────
rcp.approx.f32  %inv_sum, %sum;
mul.f32         %softmax_out, %exp_score, %inv_sum;
```

The code illustrates the central advantage of `shfl.sync.bfly` for reductions:
**all lanes get the final result**, not just lane 0. This is essential for softmax
because every thread needs to normalize its own output — a broadcast-from-lane-0
approach would require an extra `shfl.sync.idx` step and is strictly slower.

The five-round structure (halving the XOR mask each round: 16 → 8 → 4 → 2 → 1)
is the canonical binary tree over 32 elements. Each round halves the "unseen"
portion of the warp; after 5 rounds, every lane has communicated with every other.

---

## FAQ

**1. Why is `shfl.sync` restricted to 32-bit values?**

The SM's register routing network operates at 32-bit granularity — registers are
physically 32 bits wide in the hardware. For 64-bit types, you issue two `shfl.sync`
instructions on the `.lo` and `.hi` halves. CUDA's `__shfl_sync` intrinsic handles
this automatically for `double`; in PTX you do it manually.

**2. What happens if a lane's source is out-of-range (e.g. `down` from lane 31)?**

For `up` and `down`, out-of-range lanes are clamped: the source wraps to the lane
itself (i.e., the lane reads its own register). The optional predicate output `dst_p`
tells you whether the source was in-bounds (1) or clamped (0). For `bfly` and `idx`,
the source is always in-bounds by construction (XOR and modular lane index always
produce a valid lane 0–31).

**3. What's the `membermask` and when would I use something other than `0xffffffff`?**

`membermask` specifies which lanes are participating. All lanes with their bit set
must execute the instruction; lanes without their bit set may not. Using a subset
(e.g. `0x0000ffff` for lanes 0–15) is necessary when warps are not fully occupied
— for example, when a CTA has 16 threads rather than 32. For full-warp operations in
LLM kernels, `0xffffffff` is almost always correct.

**4. Is there a 64-bit variant or an atomic version of `shfl.sync`?**

No. `shfl.sync` is strictly `.b32` and non-atomic. It is a pure register routing
operation — atomicity is not meaningful since each lane owns its own destination
register. For 64-bit, split manually. For atomic cross-lane operations (unusual),
the correct tool is shared memory plus `bar.sync` or `atom.shared`.

**5. How many cycles does a warp reduction with `shfl.sync` take?**

On Hopper, a `shfl.sync` has a latency of ~4 cycles when the source lane's value is
ready. Five rounds with a dependent `max.f32` or `add.f32` in between cost roughly
5 × (4 + 4) = ~40 cycles total for the full reduction. Compared to a shared-memory
reduction (write → `bar.sync` → read: ~100–200 cycles depending on occupancy),
`shfl.sync` is substantially faster and uses no shared memory bandwidth.
