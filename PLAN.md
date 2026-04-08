# PTX Learning Resource — Project Plan

## Goal

A local static website serving as a deep reference for PTX instructions relevant to Ampere, Hopper, and Blackwell GPUs. The primary audience is someone learning PTX in the context of LLM training and inference kernels (matmul, FlashAttention, reductions, etc.).

The site should give the reader a **virtual machine model** of each command — enough understanding to mentally simulate what a kernel is doing when they read PTX code.

---

## Site Generation

**Stack**: MkDocs + Material theme  
- Content: Markdown files, one per command  
- Config: `mkdocs.yml`  
- Serve locally: `mkdocs serve`  
- Build static HTML: `mkdocs build`  
- Setup: `pip install mkdocs-material`  

A `README.md` at the repo root describes installation and how to generate/serve the site.

---

## Site Structure

```
docs/
  index.md              # Master page: categorized overview of all commands
  commands/
    cp_async.md
    cp_async_bulk.md    # TMA
    mma_sync.md
    wgmma_mma_async.md
    ldmatrix.md
    mbarrier.md
    bar_sync.md
    cp_async_pipeline.md  # commit_group / wait_group
    shfl_sync.md
    vote_sync.md
    elect_sync.md
    ld_global_cache.md  # cache hint modifiers
    setmaxnreg.md
    griddepcontrol.md
    atom_global.md
mkdocs.yml
README.md
PLAN.md                 # this file
```

---

## Command Coverage

Organized by category:

| Category | Commands |
|---|---|
| Async global→shared copy | `cp.async`, `cp.async.bulk` (TMA) |
| Tensor core MMA | `mma.sync`, `wgmma.mma_async`, `ldmatrix` |
| Barriers & pipelining | `bar.sync`, `mbarrier` (init/arrive/wait/arrive_drop/test_wait), `cp.async.commit_group` / `wait_group` |
| Warp-level ops | `shfl.sync`, `vote.sync`, `match.sync`, `elect.sync` |
| Load/store cache hints | `ld.global.{nc,ca,cg,cs}`, eviction priority hints |
| Hopper-specific control | `setmaxnreg`, `griddepcontrol` |
| Atomics | `atom.global` (add, exch, CAS, min/max) |

---

## Per-Command Page Structure

Each command page contains the following sections, in order:

### 1. Summary
One paragraph: what the instruction does, which architectures support it (Ampere / Hopper / Blackwell), and the one-sentence reason it exists.

### 2. Virtual Machine Model
The mental model needed to simulate this instruction's effect on GPU state:
- Syntax and all arguments with types and constraints
- What state is read, what state is written
- Any layout or alignment requirements (register files, shared memory, warpgroup convergence, etc.)
- Any implicit state (e.g. async queues, barrier counters, phase bits)
- Failure modes / undefined behavior conditions

### 3. Motivating Use Cases
Concrete examples drawn from LLM training and inference:
- Where exactly this instruction appears in a matmul, FlashAttention, reduction, or similar kernel
- Why naive alternatives (e.g. synchronous loads, `bar.sync`) are insufficient for this use case
- Performance intuition: what latency or throughput property this exploits

### 4. Related Commands and Flow
How this command is typically used together with other commands:
- What must happen before this command (setup, preconditions)
- What typically follows (the consumer side, the wait, the computation)
- Diagram or pseudocode showing the producer/consumer or pipelining flow where applicable
- Cross-links to related command pages

### 5. Code Snippet
A realistic PTX (inline or `.ptx` style) snippet showing the command in context. Requirements:
- Must be plausible code, not a toy `hello world`
- Must be annotated (comments or surrounding prose) explaining what each relevant line does
- Must connect back to the motivating use case from Section 3

### 6. FAQ
4–5 canonical questions targeting:
- Non-obvious conceptual distinctions (e.g. phase in `mbarrier`)
- Common gotchas (e.g. capturing the phase token before arriving)
- "Why not just use X instead?" comparisons
- Practical sizing/initialization questions

---

## Style Notes

- Motivating use cases should be drawn **primarily from LLM training and inference**: matmul, FlashAttention (v2/v3), softmax reductions, KV-cache operations, all-reduce.
- Code snippets are **required** on every command page.
- Depth over breadth: a reader should finish a page with enough understanding to follow real kernel code using that instruction.
- The index page groups commands by category with one-line descriptions; it is an orientation tool, not a tutorial.

## Architecture Introduction Tagging

Every command must be clearly tagged with the architecture in which it was introduced. This applies in two places:

1. **Index page**: Each command entry includes a badge or parenthetical, e.g. `(Ampere+)`, `(Hopper+)`, `(Blackwell+)`.
2. **Command page**: The Summary section leads with an explicit line, e.g.:  
   > **Introduced in**: Hopper (SM 9.0) — also available on Blackwell (SM 10.0).

Reference SM version numbers for tagging:
- Ampere: SM 8.0 / 8.6 / 8.9
- Hopper: SM 9.0
- Ada Lovelace: SM 8.9 (consumer Ampere variant — note where relevant)
- Blackwell: SM 10.0

If a command exists in earlier architectures but gained significant new capabilities in a later one, note both: the original introduction and the enhancement.
