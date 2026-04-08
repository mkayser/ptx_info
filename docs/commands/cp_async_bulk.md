# cp.async.bulk / TMA

**Introduced in**: Hopper (SM 9.0). Available on Blackwell (SM 10.0+).

The Tensor Memory Accelerator (TMA) is a hardware DMA engine that moves large,
multi-dimensional tiles between global and shared memory. Unlike `cp.async`, which
operates at cache-line granularity and is issued per-thread, TMA is issued by a
single thread with a descriptor encoding the full tensor layout (dimensions, strides,
swizzling), and can transfer an entire tile in one instruction. Completion is
signaled via an `mbarrier` object — no polling thread required.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written. Key concepts: TMA descriptor construction, `im2col` vs tile modes,
swizzle modes, the `cp.async.bulk.tensor` instruction family.*

---

## Motivating Use Cases

Key use case: **FlashAttention-3 on Hopper** — TMA loads entire Q, K, V tiles
(e.g. 64×128 float16) in one instruction issued by the producer warpgroup's lead
thread, freeing all other threads to compute.

*Full content coming soon.*

---

## Related Commands and Flow

- `mbarrier` — the synchronization primitive TMA signals upon completion
- `elect.sync` — used to pick the single lead thread that issues the TMA instruction
- `wgmma.mma_async` — the consumer compute instruction that follows the TMA load

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
