# vote.sync / match.sync

**Introduced in**: Volta (SM 7.0) for the `.sync` forms. Available on all later
architectures.

`vote.sync` reduces a predicate across a masked set of warp lanes: `all` returns
true if all masked lanes have the predicate set; `any` if at least one does;
`ballot` returns a 32-bit bitmask of which lanes have it set. `match.sync`
returns a bitmask of which other lanes hold the same value as the calling lane.
These are used for warp-cooperative conditional logic and for building efficient
warp-level data structures.

!!! note "Coming soon"
    Full content for this page is in progress. The sections below are placeholders.

---

## Virtual Machine Model

*To be written.*

---

## Motivating Use Cases

Key use cases: **early exit in attention** — `vote.all_sync` to check whether all
lanes have computed scores below a threshold (sparse attention pruning); **divergence
detection** — `vote.ballot_sync` to inspect which threads took a branch.

*Full content coming soon.*

---

## Related Commands and Flow

- `shfl.sync` — often used together for warp-cooperative reductions
- `elect.sync` — related leader-election primitive on Hopper

*Full content coming soon.*

---

## Code Snippet

*Coming soon.*

---

## FAQ

*Coming soon.*
