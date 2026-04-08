# bar.sync

**Introduced in**: Pre-Volta (available throughout CUDA history in named-barrier
form). The named multi-barrier form (`bar.sync N, count`) has been available since
Fermi (SM 2.0).

`bar.sync` is a named CTA-level barrier. All threads that participate block until
the specified number of threads have arrived, then all resume simultaneously. It is
the fundamental intra-CTA synchronization primitive and the predecessor to `mbarrier`
for use cases that do not require async hardware completion signals.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written. Key concepts: up to 16 named barriers (0–15) per CTA; the count
parameter allows subsets of threads to synchronize; memory ordering semantics
(acts as an acquire/release fence for shared memory); relationship to `__syncthreads()`
in CUDA C++.*

---

## Motivating Use Cases

Key use cases: **any tiled kernel** — used after `mbarrier.init` to ensure all
threads see the initialized barrier; after `cp.async.wait_group 0` in Ampere
pipelines; after writing partial results to shared memory before a reduction step.

*Full content coming soon.*

---

## Related Commands and Flow

- `mbarrier` — the Hopper successor for async-capable synchronization
- `cp.async.wait_group` — often paired with `bar.sync` in Ampere pipelines
- `shfl.sync` — an alternative for warp-level synchronization without shared memory

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
