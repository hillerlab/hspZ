# The score gate: drop the seed hits that cannot reach the threshold

<!-- @source: src/gpu/kernels.rs::mark_score_survivors -->
<!-- @source: src/gpu/kernels.rs::count_survivors -->
<!-- @source: src/gpu/kernels.rs::emit_survivors -->
<!-- @source: src/gpu/mod.rs::seed_and_filter -->
<!-- @source: src/gpu/mod.rs::keep_threshold -->
<!-- @source: src/gpu/kernels.rs::bucket_scatter -->
<!-- @source: src/gpu/kernels.rs::mark_score_survivors_reordered -->
<!-- @source: src/gpu/kernels.rs::sort_survivors -->
<!-- @source: src/gpu/sieve.rs::classes -->
<!-- @source: src/gpu/sieve.rs::bound_words -->
<!-- @source: src/gpu/kernels.rs::pack_planes -->
<!-- @source: src/gpu/kernels.rs::mark_score_survivors_sieve -->
<!-- @source: src/gpu/kernels.rs::count_bits -->
<!-- @source: src/gpu/kernels.rs::emit_bits_plain -->

## D.1 Give a warp 32 seed hits at a time
<!-- @id: d-coalesced-anchors -->
IN SHORT: A warp loads 32 seed hits that lie next to each other in memory and scores them one after another.
WHAT GOES IN: The seed hits of a chunk, in KegAlign's order. Each is a pair of positions, one in the reference and one in the query, just behind the seed.
WHAT HAPPENS: The warp reads 32 neighbouring hits in one load. It then hands one hit at a time to all of its lanes.
WHAT COMES OUT: For each hit, its reference position and the bases of the query around it, ready to be scored. Hits at the same query position share those bases.
INVARIANT: Which hits there are, and their order, does not depend on how the warp reads memory.

```mermaid
sequenceDiagram
    participant A as Seed hits
    participant W as Warp
    participant Q as Query bases
    participant S as Scoring
    A->>W: 32 neighbouring hits
    W->>Q: reuse equal query positions
    W-->>S: one hit at a time
```

## D.2 Reject most hits with a quick upper limit
<!-- @id: d-sieve -->
IN SHORT: Before the exact scoring, each lane works out the most its hit could score, and rejects the hit when even that is below the threshold.
WHAT GOES IN: The warp's 32 hits. A copy of the reference and of the query strand with two bits per base. Three scores taken from the scoring matrix: one for a match, one for a transition and one for any other pair.
WHAT HAPPENS: Each lane takes one hit. In groups of eight bases it counts matches and transitions over 64 bases to the right and 96 to the left, and from the counts it gets an upper limit for the score on each side. A side is settled once its limit has fallen by more than X-drop. A side that is not settled is carried on, 32 bases at a time, up to 128 bases to the right and 160 to the left. A base that is not an uppercase A, C, G or T is stored as a filler base and treated like any other. With `HSPZ_GATE_SIEVE_MASK=1` the lane stops at the first such base of the query. A hit is rejected when both sides are settled and their limits together stay below the threshold. One vote of the warp collects the hits that are left.
WHAT COMES OUT: One bit per hit, 32 per warp. Between human and mouse about 0.04% of the hits are left, and only those go on to D.3.
INVARIANT: The upper limit is never below the exact score, so every rejected hit would have failed D.3 too, and the result is the same. When a scoring matrix or an X-drop makes that untrue, the host turns this step off for the run and prints the reason.

```mermaid
sequenceDiagram
    participant H as Host
    participant P as Two-bit copies
    participant L as Lane
    participant W as Warp vote
    participant S as Exact scoring
    H->>P: pack reference and query on the GPU
    H->>L: three scores from the matrix, or off
    P->>L: six reference words, seven query words
    L-->>W: surely below the threshold, or still open
    W-->>S: only the hits still open
```

## D.3 Score what is left exactly
<!-- @id: d-score-only -->
IN SHORT: The remaining hits are extended to both sides with the real scoring matrix, but only the score is kept.
WHAT GOES IN: One hit, the two sequences in the scoring alphabet (A.3), the scoring matrix, X-drop, and the keep threshold that the host worked out from K.
WHAT HAPPENS: To the right and to the left, each lane scores four bases, and the lanes together cover the side until the first X-drop or the end of the sequence. One vote marks the lanes in which the score dropped by more than X-drop. Each side takes the best score before its first drop from the first such lane, or from its last lane when nothing dropped. Only the sum of the two sides is kept.
WHAT COMES OUT: The score of the best ungapped stretch through the hit, and the decision to keep the hit or not.
INVARIANT: KegAlign compares the score with the threshold after rounding to single precision. The host works out, once per reference block on a GPU, the lowest whole-number score that passes that comparison. One comparison of whole numbers on the GPU then decides exactly as KegAlign does, and the output is identical.

```mermaid
sequenceDiagram
    participant H as Host
    participant A as Seed hit
    participant R as Right side
    participant L as Left side
    participant G as Comparison
    H->>G: keep threshold, worked out once
    A->>R: score until X-drop or the end
    A->>L: score until X-drop or the end
    R-->>G: best score before the first drop
    L-->>G: best score before the first drop
    G->>G: sum of both sides against the threshold
```

## D.4 Write one bit per hit
<!-- @id: d-flags -->
IN SHORT: Every hit gets one bit that says whether it goes on.
WHAT GOES IN: For each hit that reached D.3, its score and the keep threshold.
WHAT HAPPENS: Lane 0 collects the decisions as bits and stores one 32-bit word for 32 hits. A hit that D.2 rejected is a zero bit that nobody has to store. With D.2 off, the plain kernel writes one byte per hit.
WHAT COMES OUT: A row of bits that lines up with the array of hits that the score gate read.
INVARIANT: A rejected hit never becomes an HSP, and every word in use is written before it is read again.

```mermaid
sequenceDiagram
    participant G as Comparison
    participant F as Bits
    participant R as Rejected
    participant K as Kept
    G->>R: sum below the keep threshold
    R-->>F: 0
    G->>K: sum at or above the keep threshold
    K-->>F: 1
```

## D.5 Collect the hits that passed, in their order
<!-- @id: d-compact -->
IN SHORT: The few hits that passed are gathered into a short list without changing their order.
WHAT GOES IN: One bit per hit, or one byte with D.2 off.
WHAT HAPPENS: The GPU counts the set bits in groups. The host makes the running sum over the counts of the groups only. Each hit that passed then gets its place from its group's start and its rank inside the group.
WHAT COMES OUT: A short, ascending list with the numbers of the hits that passed, for the extension.
INVARIANT: The order of the hits is kept exactly, also when a small `--max-hits` forces many chunks.

```mermaid
sequenceDiagram
    participant F as Bits
    participant C as Counts per block
    participant H as Host
    participant E as Placing
    participant S as Hits that passed
    F->>C: count the set bits
    C-->>H: one count per block
    H-->>E: where each block starts
    E-->>S: hit numbers, in order
```

## D.6 Or go through the hits by reference window
<!-- @id: d-ref-buckets -->
IN SHORT: Hits that point into the same stretch of the reference are handled together, so the reads of the reference stay in the GPU's cache.
WHAT GOES IN: The seed hits of one chunk, when the sorting by reference window is on (`HSPZ_REF_BUCKETS`).
WHAT HAPPENS: With D.2 on and at most eight windows, the hits arrive already in window order, because C.6 wrote them that way (since 0.1.0), and this step only runs the score gate on them. Otherwise a counting sort that keeps the order of equal hits groups them into at most 32 reference windows, so warps that follow each other read from one cached window. A warp learns which of its lanes share a window from one instruction that compares the values of all lanes (since 0.1.0). The score gate then writes one bit per hit. With D.2 on, a window is as long as its two-bit copies fit into half of the L2 cache, which is 64 Mbp on an A100, and the sorting runs whenever such a window exists. With D.2 off, a window is sized so that its bytes fit into three quarters of the L2 cache, and `auto` times both ways before it chooses.
WHAT COMES OUT: The hits that passed, as places in the sorted array and in window order, which is where the extension reads them (since 0.1.0). With `HSPZ_SURVIVOR_ORDER=raw` they are mapped back through each hit's original number and sorted into the original order.
INVARIANT: The extension gets the same hits either way. The host sorts the HSPs of a chunk by every field of an HSP, so the HSPs and the files are the same in whatever order the hits arrive.

```mermaid
sequenceDiagram
    participant A as Seed hits
    participant B as Sort by window
    participant G as Score gate
    participant S as Hits that passed
    A->>B: window of each hit
    B->>G: hits by window, with original number
    G-->>S: bits, mapped to hit numbers
    S->>S: back to the original order, if asked
```
