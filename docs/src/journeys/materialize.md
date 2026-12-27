# Extension: grow each remaining seed hit into an HSP

<!-- @source: src/gpu/kernels.rs::find_hsps -->
<!-- @source: src/hsp.rs::SegmentPair -->

## E.1 Fetch each hit that passed
<!-- @id: e-restore-anchor -->
IN SHORT: Each hit that passed the score gate gets a warp of its own.
WHAT GOES IN: The numbers of the hits that passed (D.5), the array of seed hits, and the two sequences in the scoring alphabet.
WHAT HAPPENS: A warp turns the number of its hit back into the hit's positions in the reference and the query. Since 0.1.2 a launch has one warp per hit that passed, up to its usual size, so a chunk with few such hits starts no warps that have nothing to do.
WHAT COMES OUT: The hits to extend, in order.
INVARIANT: The extension sees the same positions as the score gate, in the same order relative to each other.

```mermaid
sequenceDiagram
    participant S as Hits that passed
    participant A as Seed hits
    participant W as Warp
    S->>A: number of the hit
    A-->>W: position in reference and query
```

## E.2 Extend to the right, 32 bases at a time
<!-- @id: e-right-xdrop -->
IN SHORT: The warp scores base after base to the right and stops when the score has fallen more than X-drop below its best.
WHAT GOES IN: One seed hit, the scoring matrix, and X-drop.
WHAT HAPPENS: The 32 lanes score 32 bases that follow one another. A running sum gives the score at each base, and a running maximum the best score so far. One vote finds the first lane where the score is more than X-drop below the best. If there is none, the warp takes the next 32 bases.
WHAT COMES OUT: The best score to the right, and the first position where it is reached.
INVARIANT: When the same best score comes again further on, the first position still counts.

```mermaid
sequenceDiagram
    participant A as Seed hit
    participant T as 32 bases
    participant P as Running sums
    participant B as X-drop vote
    participant M as Best to the right
    A->>T: the next 32 bases to the right
    T->>P: score of each pair
    P->>B: score so far, and best so far
    B-->>M: first drop, or end of the sequence
```

## E.3 Extend to the left by the same X-drop rule
<!-- @id: e-left-xdrop -->
IN SHORT: The same is done to the left of the hit.
WHAT GOES IN: The same hit, with the scores set back to zero for the left side.
WHAT HAPPENS: The lanes go over the bases in front of the hit, 32 at a time, until the first X-drop or the start of the sequence.
WHAT COMES OUT: The best score to the left, and the earliest position at which it is reached, which is how far the HSP reaches on that side.
INVARIANT: The X-drop rule is the same on both sides. How a position is counted differs between right and left, as in KegAlign, which writes that out once for each direction.

```mermaid
sequenceDiagram
    participant A as Seed hit
    participant T as 32 bases
    participant P as Running sums
    participant B as X-drop vote
    participant M as Best to the left
    A->>T: the next 32 bases to the left
    T->>P: scores, counted backwards
    P->>B: score so far, and best so far
    B-->>M: first drop, or start of the sequence
```

## E.4 Work out where the HSP starts and ends
<!-- @id: e-interval -->
IN SHORT: The two reaches and the place of the hit give the start, the length and the score of the HSP.
WHAT GOES IN: The positions of the hit, and how far the best score reaches to the left and to the right.
WHAT HAPPENS: The reach to the left moves both starts, in the reference and in the query. Both reaches together give one length.
WHAT COMES OUT: A possible HSP: `ref_start`, `query_start`, `len` and the score.
INVARIANT: `len` in `SegmentPair` is the distance from the first base to the last, so the HSP covers `start` to `start + len`, both included.

```mermaid
sequenceDiagram
    participant A as Seed hit
    participant L as Reach to the left
    participant R as Reach to the right
    participant H as SegmentPair
    A->>H: positions of the hit
    L->>H: move both starts
    R->>H: last base, included
```

## E.5 Store the HSPs that are accepted
<!-- @id: e-store -->
IN SHORT: An HSP is stored only if its score reaches the threshold after the entropy check.
WHAT GOES IN: The possible HSP, its score, and the decision of the entropy step (page F).
WHAT HAPPENS: Lane 0 writes one `SegmentPair` of 16 bytes and a flag that says done, or it writes that the HSP was rejected.
WHAT COMES OUT: An array of HSPs and an array of flags, from which the accepted HSPs are collected in their order.
INVARIANT: Every place in use is written completely before the host or another kernel reads it.

```mermaid
sequenceDiagram
    participant H as Possible HSP
    participant E as Entropy decision
    participant S as HSP array
    participant D as Flags
    H->>E: score, start and length
    E-->>S: accepted: 16 bytes
    E-->>D: 1 accepted, 0 rejected
```
