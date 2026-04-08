# atom.global

**Introduced in**: Pre-Volta (available throughout CUDA history). Ampere (SM 8.0)
extended atomics with new operations and `.relaxed` / `.acquire` / `.release`
memory ordering semantics; Hopper (SM 9.0) further extended with additional types.

`atom.global` performs an atomic read-modify-write on a global memory location.
The operation is guaranteed to be indivisible even when concurrent threads or CTAs
access the same address. Supported operations include `add`, `exch` (exchange),
`cas` (compare-and-swap), `min`, `max`, `and`, `or`, `xor`, and on Hopper `fadd`
for half-precision.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written. Key concepts: atomicity scope (`.gpu`, `.sys`); memory ordering
modifiers (`.relaxed`, `.acquire`, `.release`, `.acq_rel`); return value (old value
before the operation); the difference between `atom` (returns old value) and `red`
(no return); performance implications of atomic contention.*

---

## Motivating Use Cases

Key use cases: **gradient accumulation** — multiple CTAs atomically add partial
gradients to the same weight tensor using `atom.global.add.f32`; **all-reduce**
— ring or tree all-reduce implementations use atomics for final accumulation;
**work queues** — `atom.global.add` on a counter to claim the next tile of work
in a persistent kernel.

*Full content coming soon.*

---

## Related Commands and Flow

- `shfl.sync` — warp-level reduction before hitting global atomics (reduces atomic pressure)
- `bar.sync` — CTA-level reduction step before a single thread issues the global atomic
- `ld.global` — non-atomic read; use `atom.cas` when you need a conditional update

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
