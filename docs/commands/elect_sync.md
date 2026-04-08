# elect.sync

**Introduced in**: Hopper (SM 9.0). Available on Blackwell (SM 10.0+).

`elect.sync` elects exactly one thread from a set of converged threads as the
leader, returning a predicate that is true for that thread and false for all
others. On Hopper, it is the standard way for a producer warpgroup to designate
the single thread that will issue a singleton instruction such as a TMA load —
without requiring a `setp.eq.u32 %is_lead, %tid.x, 0` convention and without
relying on thread 0 always being active.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written. Key concepts: returns 1 in exactly one thread's output register
(which one is implementation-defined but consistent within a warp); the mask
argument; relationship to `vote.ballot_sync`.*

---

## Motivating Use Cases

Key use case: **Hopper TMA producer warpgroup** — out of 128 threads in the
warpgroup, only one can issue `cp.async.bulk.tensor`. `elect.sync` cleanly
designates that thread without hardcoding `%tid.x == 0`.

*Full content coming soon.*

---

## Related Commands and Flow

- `cp.async.bulk.tensor` (TMA) — the singleton instruction typically gated by `elect.sync`
- `mbarrier.arrive.expect_tx` — also issued only by the elected thread in a TMA pipeline

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
