# mbarrier

**Introduced in**: Hopper (SM 9.0). Available on Blackwell (SM 10.0+).

`mbarrier` is a family of instructions operating on a phase-based barrier object
stored in shared memory. It is the synchronization primitive that makes Hopper's
producer/consumer pipeline model possible: unlike `bar.sync`, an `mbarrier` can
receive completion signals directly from hardware async engines (TMA, wgmma),
not just from threads. This allows a consumer warpgroup to wait for a DMA transfer
to land without any producer thread needing to poll or explicitly signal.

---

## Virtual Machine Model

### The barrier object

An `mbarrier` object is an opaque **8-byte value in shared memory**, aligned to 8
bytes. You should treat it as a black box with the following logical fields:

```
┌───────────────────────────────────────────────────────────┐
│  expected_count   │  pending_count  │  phase (1 bit)      │
└───────────────────────────────────────────────────────────┘
```

| Field | Meaning |
|---|---|
| `expected_count` | Set at `mbarrier.init` time; the total number of arrive events needed to complete one phase |
| `pending_count` | Countdown. Starts at `expected_count`; decremented by each `arrive`. When it reaches 0, one phase completes. |
| `phase` | Alternates 0 → 1 → 0 each time `pending_count` reaches 0. This is what callers of `mbarrier.wait` are waiting for. |

When a phase completes, the barrier automatically resets: `pending_count` is
restored to `expected_count` and `phase` flips. The object is immediately ready
for the next iteration — no re-initialization needed.

!!! warning "Thread safety"
    All `mbarrier` operations on a single object are **atomic** — concurrent arrives
    from multiple threads and from hardware async engines are safe. However,
    `mbarrier.init` must be called by exactly **one thread**, and all threads must
    observe the initialized state before issuing any other operation (use `bar.sync`
    after init).

### Instructions

#### `mbarrier.init`

```ptx
mbarrier.init.shared::cta.b64  [addr], count;
```

Initializes the barrier at `[addr]` with `expected_count = count`.
`count` is the total number of arrive events expected per phase. This includes
both thread arrives (from `mbarrier.arrive`) and async transaction bytes
(registered via `mbarrier.arrive.expect_tx`, decremented by TMA on completion).

Call this from exactly one thread, then `bar.sync` before any other thread uses
the barrier.

#### `mbarrier.arrive`

```ptx
mbarrier.arrive.shared::cta.b64  state, [addr];
```

Atomically decrements `pending_count` by 1. Returns a `state` token encoding
the **current phase** (before this arrive might have caused a completion).
This token is what you later pass to `mbarrier.wait`. The calling thread is **not
blocked** — it continues executing immediately.

#### `mbarrier.arrive.expect_tx`

```ptx
mbarrier.arrive.expect_tx.shared::cta.b64  state, [addr], tx_bytes;
```

A combined operation, used in TMA-based pipelines:

1. Decrements `pending_count` by 1 (thread arrive, same as `mbarrier.arrive`)
2. Adds `tx_bytes` to the pending count (tells the barrier to also wait for `tx_bytes`
   of async transaction completions)

Returns the phase token in `state`. Typically called by the producer thread just
before issuing the TMA copy.

#### TMA integration

When a `cp.async.bulk.tensor` instruction is issued with the
`mbarrier::complete_tx::bytes [addr], N` qualifier, the TMA hardware atomically
decrements `pending_count` at `[addr]` by `N` when the DMA transfer completes.
This is the mechanism by which hardware "arrives" at the barrier without any
thread involvement.

#### `mbarrier.wait`

```ptx
mbarrier.wait.shared::cta.b64  [addr], state;
```

Spins until the barrier at `[addr]` has completed the phase encoded in `state`.
Completion means: the phase encoded in `state` is no longer the current phase
(i.e., it has already flipped). All threads in the warpgroup typically call this
together; they resume only when the barrier releases.

#### `mbarrier.test_wait`

```ptx
mbarrier.test_wait.shared::cta.b64  ready, [addr], state;
```

Non-blocking version: returns 1 in `ready` if the phase in `state` has already
completed, 0 otherwise. Useful when you have other work to do while waiting.

### State encoding of the phase token

The token returned by `mbarrier.arrive` (and `arrive.expect_tx`) encodes which
phase was **current** at the time of the arrive. Passing this token to
`mbarrier.wait` asks: "has the barrier finished the phase that was active when I
called arrive?" This is always the thing you want: wait for *this* tile's load to
finish, not some future tile's.

!!! danger "Capture the token before arriving"
    You must save the token returned by `mbarrier.arrive` **before** the barrier
    might complete (which could happen immediately if you are the last arriver).
    Once the phase flips, the token from a new `arrive` encodes the next phase.
    Passing the wrong phase token to `mbarrier.wait` causes a hang.

---

## Motivating Use Cases

### FlashAttention-3 on Hopper: TMA-pipelined QK^T

FlashAttention computes attention scores in tiles, iterating over K and V blocks.
On Hopper, FA3 uses a **warpgroup split**:

- **Producer warpgroup**: issues TMA loads for the next K tile into shared memory
- **Consumer warpgroup**: runs `wgmma.mma_async` on the current K tile

These two groups overlap in time. The question is: how does the consumer know when
the producer's TMA load has landed?

`bar.sync` is insufficient because:

1. TMA is a hardware DMA engine, not a thread. `bar.sync` counts thread arrivals;
   it has no mechanism to count hardware completions.
2. The producer warpgroup does not "wait" for TMA — it issues the copy and moves on.
   There is no producer thread sitting around ready to call `bar.sync` when the copy
   finishes.

`mbarrier` solves this: the producer calls `mbarrier.arrive.expect_tx` (registering
that TMA bytes are incoming), issues the TMA copy (which will decrement the barrier
when done), and returns the phase token to the consumer. The consumer calls
`mbarrier.wait` with that token and blocks until TMA hardware has finished writing
shared memory — with no thread involvement on the producer side after the issue.

### Double-buffered K/V tile loading

In a multi-stage pipeline (2 or more buffers), each buffer slot has its own
`mbarrier` object. The producer cycles through barriers issuing loads; the consumer
cycles through them waiting. The phase mechanism ensures that if the consumer laps
the producer (unlikely, but protected against), it does not falsely see an old
barrier as complete.

### Gradient accumulation synchronization

In backward-pass kernels, `mbarrier` can synchronize between a thread computing
partial gradients and another writing them out asynchronously — the same
producer/consumer pattern applied to writes rather than reads.

---

## Related Commands and Flow

`mbarrier` does not stand alone. In a typical Hopper attention kernel, the full
pipeline involves four instructions working in concert:

```
Producer warpgroup                    Consumer warpgroup
──────────────────────────────────    ──────────────────────────────────
elect.sync  (pick one lead thread)
  │
  ▼
mbarrier.arrive.expect_tx             (save token for consumer to use)
  │
  ▼
cp.async.bulk.tensor ──────────────────────────────────┐
  │                  (TMA issues async DMA)            │
  │                                                    ▼
  │                                              mbarrier.wait
  │                                              (spins until TMA done)
  │ (TMA completion) ─────────────────────────► mbarrier decremented
  │                                                    │
  ▼                                                    ▼
  (free to issue next tile's TMA)               wgmma.mma_async
                                                (compute on loaded tile)
```

**`elect.sync`** (Hopper+): used by the producer warpgroup to elect a single
thread to issue the singleton TMA instruction. See [elect.sync](elect_sync.md).

**`cp.async.bulk.tensor` (TMA)**: the instruction that actually moves data. The
mbarrier address is embedded in the instruction; TMA hardware decrements the
barrier on completion. See [cp.async.bulk (TMA)](cp_async_bulk.md).

**`wgmma.mma_async`**: the consumer computation that follows the `mbarrier.wait`.
It reads from the shared memory tile that TMA just wrote. See
[wgmma.mma_async](wgmma_mma_async.md).

**`bar.sync`**: still used for the simpler init synchronization (ensure all threads
see the initialized barrier before any arrive). See [bar.sync](bar_sync.md).

**`setmaxnreg`**: on Hopper, producer and consumer warpgroups often call
`setmaxnreg` to redistribute register file space between them, since TMA-issuing
producers need fewer registers than wgmma-computing consumers. See
[setmaxnreg](setmaxnreg.md).

---

## Code Snippet

The following illustrates a single-buffered load-then-compute cycle, the simplest
case of the mbarrier pattern. A double-buffered version (where loads and computes
overlap in time) extends this by maintaining two barrier objects and two tile buffers.

```ptx
// ─────────────────────────────────────────────────────────────────
// Shared memory layout
// ─────────────────────────────────────────────────────────────────
.shared .align 8  .b64  mbar;            // mbarrier object (8 bytes)
.shared .align 16 .b16  tile_k[4096];    // 64×64 half-precision K tile

// ─────────────────────────────────────────────────────────────────
// Register declarations
// ─────────────────────────────────────────────────────────────────
.reg .pred   %is_lead;       // true for the one elected producer thread
.reg .b64    %phase_token;   // phase token returned by arrive; passed to wait
.reg .b32    %tx_bytes;      // byte count of one tile = 64*64*2 = 8192
mov.u32      %tx_bytes, 8192;

// ─────────────────────────────────────────────────────────────────
// Step 1: Initialization
//
// One thread initializes the barrier. `expected_count = 1` because
// exactly one thread (the lead) will call arrive.expect_tx below.
// TMA bytes are *not* counted here; they are added dynamically by
// arrive.expect_tx.
// ─────────────────────────────────────────────────────────────────
setp.eq.u32  %is_lead, %tid.x, 0;
@%is_lead    mbarrier.init.shared::cta.b64 [mbar], 1;
bar.sync     0;    // all threads must see the initialized barrier

// ─────────────────────────────────────────────────────────────────
// Step 2: Producer — register expected TX bytes and issue TMA load
//
// arrive.expect_tx does two things in one atomic operation:
//   (a) decrements pending_count by 1  [fulfills the thread-arrive count]
//   (b) adds tx_bytes to pending_count [TMA must decrement this upon completion]
//
// The returned %phase_token encodes phase 0. We will pass it to mbarrier.wait
// so consumers wake up exactly when *this* tile's load is done, not a future one.
//
// After this line, pending_count = tx_bytes = 8192.
// After TMA completes:  pending_count = 0  →  phase flips 0→1  →  wait releases.
// ─────────────────────────────────────────────────────────────────
@%is_lead    mbarrier.arrive.expect_tx.shared::cta.b64 %phase_token, [mbar], 8192;

// Broadcast phase_token from thread 0 to all threads via shared memory.
// (In practice this is a shfl.sync or a shared-memory write+bar.sync;
//  omitted here for brevity.)

// Issue the TMA copy. The `mbarrier::complete_tx::bytes` qualifier embeds
// [mbar] as the completion target: TMA hardware decrements [mbar]'s
// pending_count by 8192 when the DMA write to tile_k[] finishes.
@%is_lead    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes
                 [tile_k],              // destination in shared memory
                 [%tma_k_desc, {%row, 0}],  // TMA descriptor + tile coordinates
                 [mbar],               // barrier to signal on completion
                 8192;                 // byte count (must match arrive.expect_tx)

// The lead thread is now free. Neither it nor any other thread blocks here.
// TMA operates independently on the SM's DMA engine.

// ─────────────────────────────────────────────────────────────────
// Step 3: Consumer — wait for TMA to complete
//
// All threads (including the lead) call mbarrier.wait. They spin here
// until TMA signals completion by decrementing pending_count to 0,
// which flips the barrier phase from 0 to 1.
//
// mbarrier.wait returns when the phase encoded in %phase_token (phase 0)
// is no longer the current phase — i.e., when phase 0 has *completed*.
//
// At this point tile_k[] is fully written and coherent for all threads.
// ─────────────────────────────────────────────────────────────────
mbarrier.wait.shared::cta.b64  [mbar], %phase_token;

// ─────────────────────────────────────────────────────────────────
// Step 4: Compute — the tile is ready
//
// The barrier has now reset internally:
//   pending_count = 1 (ready for the next arrive.expect_tx)
//   phase         = 1 (the next wait must use a token encoding phase 1)
//
// wgmma reads tile_k[] from shared memory via a descriptor.
// ─────────────────────────────────────────────────────────────────
// wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16
//     {%acc0, ..., %acc7},   // accumulator registers (distributed across warpgroup)
//     [%smem_a_desc],        // A tile (Q) from shared memory
//     [%smem_b_desc],        // B tile (K) — the tile we just loaded into tile_k[]
//     1, 1, 1;               // scale A, scale B, scale accum

// ─────────────────────────────────────────────────────────────────
// Next iteration:
// Re-issue arrive.expect_tx (lead thread), get a new %phase_token
// (which now encodes phase 1), issue next TMA, wait with the new token.
// The phase alternates automatically; no re-init needed.
// ─────────────────────────────────────────────────────────────────
```

The critical insight the snippet illustrates: **the gap between the TMA issue (step 2)
and `mbarrier.wait` (step 3) is where double-buffering lives**. In a real pipelined
kernel, the consumer is computing on the *previous* tile during that gap, and only
calls `mbarrier.wait` on the *next* barrier right before it needs the new tile.
The `cp.async.bulk` issue and the `wgmma` compute overlap in time.

---

## FAQ

**1. What's the difference between `mbarrier` and `bar.sync`?**

`bar.sync` is a thread-counting barrier: it blocks all participating threads until
a specified number of threads call it, then releases them all. It has no concept of
async hardware completions. `mbarrier` extends this in two ways: (a) it lives in
shared memory so you can have multiple independent barriers per CTA, and (b) it can
receive completion tokens from hardware async engines (TMA, wgmma) in addition to
thread arrivals. This makes it the only mechanism that can synchronize a thread with
a TMA DMA transfer.

**2. What is the "phase" and why does it exist?**

The phase is a single bit that flips each time the barrier completes a round. Without
it, consider a fast consumer that finishes computing and loops back to call `mbarrier.wait`
on the same barrier object before the producer has re-issued the next TMA. The barrier
has already reset and has a fresh `pending_count`. Without the phase, the consumer would
immediately see the barrier as "not yet complete" — but on the *next* completion it would
wake up, having waited for the wrong tile. The phase makes each completion event distinct:
the consumer passes the token encoding phase 0, and only a phase-0 completion will wake it,
not a phase-1 completion from a future iteration.

**3. How many tokens do I initialize the barrier with?**

The init count is the number of **thread arrives** expected per phase. TMA bytes are
*not* part of the init count — they are added dynamically via `arrive.expect_tx`. In the
common TMA-only pattern where one thread calls `arrive.expect_tx`, the init count is 1.
If your producer warpgroup has 128 threads all calling `arrive.expect_tx`, the init count
is 128. Getting this wrong causes either a permanent hang (count never reaches 0) or a
spurious release (count reaches 0 before TMA finishes).

**4. Why must I capture the phase token before the barrier might complete?**

`mbarrier.arrive` (and `arrive.expect_tx`) returns the phase that was active at the
moment of the atomic arrive. If you are the last thread to arrive, the barrier completes
*as part of your arrive call* — the phase has already flipped by the time you read the
return value. This is fine: the return value correctly encodes the phase that just completed,
which is exactly what you want to pass to `mbarrier.wait`. The danger is calling a second
`mbarrier.arrive` after the phase has flipped and using the old token — you would then wait
on the next phase, not this one.

**5. Can I avoid re-initializing the barrier each iteration?**

Yes — and you should. The phase mechanism is specifically designed for reuse. After
completion, the barrier resets its `pending_count` and flips its phase automatically.
The next `arrive.expect_tx` call will return a token encoding the new phase, and
`mbarrier.wait` with that token will wait on the new completion. Re-calling `mbarrier.init`
inside a loop is both unnecessary and a race condition (other threads may be mid-wait).
