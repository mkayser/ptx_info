# PTX Reference for LLM Kernels

A deep reference for PTX instructions on Ampere, Hopper, and Blackwell GPUs,
grounded in LLM training and inference use cases (matmul, FlashAttention,
reductions, KV-cache, all-reduce).

Each command page covers:
- A virtual machine model precise enough to mentally simulate kernel execution
- Concrete motivating use cases drawn from real LLM workloads
- How the command interacts with related instructions (the flow)
- An annotated code snippet
- A targeted FAQ

## Setup

**Requirements**: [uv](https://github.com/astral-sh/uv)

```bash
uv sync
```

## Serving locally (recommended for development)

```bash
uv run mkdocs serve
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.
The site live-reloads when you edit any Markdown file.

## Building static HTML

```bash
uv run mkdocs build
```

Output is written to `site/`. Open `site/index.html` directly in a browser,
or serve the directory with any static file server:

```bash
python -m http.server --directory site 8080
```

## Project layout

```
mkdocs.yml          # Site configuration and navigation
README.md           # This file
PLAN.md             # Design document for the site
docs/
  index.md          # Master index of all commands
  commands/         # One Markdown file per command
    mbarrier.md
    cp_async.md
    ...
```
