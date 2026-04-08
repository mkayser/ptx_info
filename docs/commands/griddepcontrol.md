# griddepcontrol

**Introduced in**: Hopper (SM 9.0). Available on Blackwell (SM 10.0+).

`griddepcontrol` enables grid-level dependency management in persistent kernels.
A persistent kernel processes multiple "waves" of work within a single kernel
launch. `griddepcontrol.launch_dependents` signals that the current CTA has
finished the portion of work that downstream grids depend on, allowing a
dependent grid to begin executing before this kernel fully completes.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written. Key concepts: the persistent kernel model; grid dependencies
declared via CUDA graph or `cudaLaunchKernelEx`; when the signal takes effect;
relationship to stream ordering.*

---

## Motivating Use Cases

Key use case: **fused attention + softmax in persistent kernels** — the attention
score computation CTA signals completion via `griddepcontrol` so that a dependent
softmax normalization kernel can begin processing early rows while later rows are
still being computed.

*Full content coming soon.*

---

## Related Commands and Flow

- `mbarrier` — CTA-level synchronization that `griddepcontrol` complements at grid level
- `setmaxnreg` — often used alongside in persistent Hopper kernels

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
