# mma.sync

**Introduced in**: Volta (SM 7.0) for initial tensor core support; significantly
expanded on Ampere (SM 8.0) with new shapes (m16n8k16, etc.) and data types (bf16,
tf32, int8).

`mma.sync` is the warp-level synchronous matrix multiply-accumulate instruction.
All 32 threads in a warp participate and collectively hold a fragment of the A, B,
and accumulator (D) matrices distributed across their registers. The result is:
`D = A × B + C`.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written. Key concepts: fragment layout (how the matrix tiles are distributed
across 32 registers), supported shapes (m16n8k8, m16n8k16, m16n8k32 for various
dtypes), data type combinations, the synchronous execution model.*

---

## Motivating Use Cases

Key use cases: **Ampere matmul and attention** — the innermost compute instruction
in tiled GEMM kernels. Also the foundation for understanding `wgmma.mma_async`
(Hopper's evolution of this instruction).

*Full content coming soon.*

---

## Related Commands and Flow

- `ldmatrix` — loads a matrix fragment from shared memory into the register layout
  expected by `mma.sync`
- `cp.async` — async pipeline instruction for loading the next tile while `mma.sync`
  computes on the current one
- `wgmma.mma_async` — Hopper's warpgroup-level successor to `mma.sync`

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
