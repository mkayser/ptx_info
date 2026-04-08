# ld.global cache modifiers

**Introduced in**: Various. Core cache modifiers (`.ca`, `.cg`, `.cs`, `.nc`) date
to Fermi; eviction priority hints (`.L1::evict_first`, `.L1::evict_last`,
`.L1::no_allocate`) were introduced or refined on Ampere (SM 8.0) and Hopper (SM 9.0).

`ld.global` accepts optional cache hint modifiers that control how a load interacts
with the L1 and L2 caches. The right modifier can significantly affect achieved
memory bandwidth, particularly for streaming access patterns where cache pollution
is a concern.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written. Key modifiers: `.ca` (cache at all levels, default), `.cg`
(cache at L2 only, bypass L1), `.cs` (cache streaming — low eviction priority),
`.nc` (non-coherent / read-only cache, uses texture cache path), and the Ampere/Hopper
eviction priority hints.*

---

## Motivating Use Cases

Key use cases: **FlashAttention Q load** — Q fits in L1 and is reused across K/V
tiles, so `.ca` is appropriate; **K/V streaming loads** — K and V are accessed once
per query, so `.cs` or `.cg` avoids polluting L1 with data that won't be reused;
**read-only weight loads** — `.nc` uses the read-only/texture path for extra bandwidth.

*Full content coming soon.*

---

## Related Commands and Flow

- `cp.async` / `cp.async.bulk` — async alternatives that also have cache control semantics
- `st.global` cache hints — symmetric modifiers on stores (`.wb`, `.cs`, `.wt`)

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
