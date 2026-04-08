# ldmatrix

**Introduced in**: Ampere (SM 8.0). Available on all later architectures.

`ldmatrix` is a warp-cooperative instruction that loads one or more 8×8 matrix
fragments from shared memory into the register layout expected by `mma.sync`.
Each thread in the warp provides a shared memory pointer to a row of the matrix,
and the instruction distributes the loaded values across registers following the
exact fragment layout that `mma.sync` requires. Without `ldmatrix`, loading
`mma.sync` operands from shared memory requires manual computation of per-thread
indices — error-prone and often slower.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written. Key concepts: each thread contributes a pointer (8-byte aligned
row address in shared memory); fragments of 1, 2, or 4 matrices can be loaded;
the `.trans` variant transposes on load; result lands directly in the register
layout for `mma.sync` A or B operands.*

---

## Motivating Use Cases

Key use case: **Ampere GEMM inner loop** — `ldmatrix` bridges the gap between
the tile stored in shared memory (in a bank-conflict-free layout) and the
register fragments expected by `mma.sync`. Typically called once per tile per
warp, immediately before the `mma.sync` loop over the K dimension.

*Full content coming soon.*

---

## Related Commands and Flow

- `mma.sync` — consumes the registers loaded by `ldmatrix`
- `cp.async` — loads the tile into shared memory that `ldmatrix` then distributes
- `bar.sync` — ensures `cp.async` has completed before `ldmatrix` reads from shared memory

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
