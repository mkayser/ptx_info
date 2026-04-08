# setmaxnreg

**Introduced in**: Hopper (SM 9.0). Available on Blackwell (SM 10.0+).

`setmaxnreg` dynamically adjusts the maximum number of registers available to
the calling warpgroup. On Hopper, a CTA's total register file is shared among its
warpgroups, and `setmaxnreg` allows producer and consumer warpgroups to trade
register space at runtime — the TMA-issuing producer needs very few registers, so
it can give up register space to the wgmma-computing consumer, which needs many.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written. Key concepts: the SM register file is partitioned per warpgroup;
`setmaxnreg.inc` increases and `setmaxnreg.dec` decreases the limit; must be
called before register-heavy computation begins; interaction with occupancy.*

---

## Motivating Use Cases

Key use case: **Hopper FlashAttention warpgroup split** — the consumer warpgroup
calls `setmaxnreg.inc 232` to claim more registers for its accumulator tiles;
the producer warpgroup calls `setmaxnreg.dec 40` to release registers it doesn't
need. This allows the consumer to keep all accumulator registers live without
spilling to local memory.

*Full content coming soon.*

---

## Related Commands and Flow

- `wgmma.mma_async` — the consumer instruction that benefits from more registers
- `cp.async.bulk.tensor` (TMA) — the producer instruction that needs few registers
- `mbarrier` — the synchronization point between producer and consumer warpgroups

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
