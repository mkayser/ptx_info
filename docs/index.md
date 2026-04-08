# PTX Reference for LLM Kernels

This site is a deep reference for PTX instructions used in modern GPU kernels,
with a focus on **Ampere**, **Hopper**, and **Blackwell** architectures and on
workloads from **LLM training and inference**: matrix multiplication, FlashAttention,
softmax reductions, KV-cache operations, and collective communication.

Each page gives you a virtual machine model of the instruction — enough to mentally
simulate what a kernel is doing when you read PTX code — along with concrete use cases,
an annotated code snippet, and a targeted FAQ.

---

## Architecture Key

| Badge | Architecture | SM Version |
|---|---|---|
| `Volta+` | Volta and later | SM 7.0+ |
| `Ampere+` | Ampere and later | SM 8.0+ |
| `Hopper+` | Hopper and later | SM 9.0+ |
| `Blackwell+` | Blackwell and later | SM 10.0+ |

---

## Async Memory

Instructions for moving data between global memory and shared memory without
blocking the issuing thread. Essential for hiding memory latency in tile-based kernels.

| Command | Introduced | Description |
|---|---|---|
| [cp.async](commands/cp_async.md) | `Ampere+` | Copy a cache line from global to shared memory asynchronously; the issuing warp continues immediately |
| [cp.async.bulk / TMA](commands/cp_async_bulk.md) | `Hopper+` | Tensor Memory Accelerator: hardware-managed bulk DMA with support for multi-dimensional tensor layouts and mbarrier signaling |

---

## Tensor Core MMA

Instructions that drive the Tensor Core units. These are the instructions responsible
for the bulk of FLOP/s in transformer kernels.

| Command | Introduced | Description |
|---|---|---|
| [mma.sync](commands/mma_sync.md) | `Volta+` | Warp-level synchronous matrix multiply-accumulate on Tensor Cores; all 32 threads participate and hold a fragment of the result |
| [wgmma.mma_async](commands/wgmma_mma_async.md) | `Hopper+` | Warpgroup-level (128-thread) async MMA; decouples issue from completion and feeds the TMA pipeline |
| [ldmatrix](commands/ldmatrix.md) | `Ampere+` | Cooperative load of a matrix fragment from shared memory into the register layout expected by `mma.sync` |

---

## Barriers & Pipelining

Instructions for synchronizing threads and for building software pipelines that
overlap data movement with computation.

| Command | Introduced | Description |
|---|---|---|
| [bar.sync](commands/bar_sync.md) | `Pre-Ampere` | Named CTA barrier; all participating threads block until the expected count arrives |
| [mbarrier](commands/mbarrier.md) | `Hopper+` | Phase-based shared-memory barrier that accepts async completion tokens from TMA and wgmma, enabling producer/consumer pipelines without thread-level polling |

!!! note "Pipelining primitives"
    `cp.async.commit_group` and `cp.async.wait_group` (Ampere's pipelining
    primitives for `cp.async`) are covered on the [cp.async](commands/cp_async.md) page.

---

## Warp-Level Ops

Instructions that operate within a warp's 32 threads, enabling efficient reductions,
broadcasts, and coordination without shared memory.

| Command | Introduced | Description |
|---|---|---|
| [shfl.sync](commands/shfl_sync.md) | `Volta+` | Shuffle a value between lanes within a warp; the primitive building block for warp reductions and broadcasts |
| [vote.sync / match.sync](commands/vote_sync.md) | `Volta+` | Warp-wide predicate reduction (`any`, `all`, `ballot`) and lane-matching; useful for divergence analysis and conditional execution |
| [elect.sync](commands/elect_sync.md) | `Hopper+` | Elect a single leader thread from a set of converged threads; used in producer warpgroups to issue singleton operations like TMA |

---

## Load/Store Cache Hints

Modifiers on `ld` and `st` instructions that control L1/L2 cache behavior.
Choosing the right hint can significantly affect bandwidth utilization.

| Command | Introduced | Description |
|---|---|---|
| [ld.global cache modifiers](commands/ld_global_cache.md) | `Ampere+` | `.ca`, `.cg`, `.cs`, `.nc`, and eviction priority hints that control whether a load allocates in L1, bypasses it, or evicts-first; critical for streaming access patterns in attention |

---

## Hopper-Specific Control

Instructions for managing warpgroup register allocation and grid-level
synchronization, key to Hopper's persistent kernel model.

| Command | Introduced | Description |
|---|---|---|
| [setmaxnreg](commands/setmaxnreg.md) | `Hopper+` | Dynamically increase or decrease the maximum register count for a warpgroup; enables producer/consumer warpgroups to trade register file space |
| [griddepcontrol](commands/griddepcontrol.md) | `Hopper+` | Signal grid-level dependencies in persistent kernels; allows a CTA to indicate it has finished one "wave" of work and is starting the next |

---

## Atomics

| Command | Introduced | Description |
|---|---|---|
| [atom.global](commands/atom_global.md) | `Pre-Ampere` | Atomic read-modify-write on global memory; supports add, exchange, CAS, min/max, and bitwise ops; indispensable for gradient accumulation and all-reduce |
