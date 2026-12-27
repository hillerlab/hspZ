# Entropy: a lower score for HSPs made of few different bases

<!-- @source: src/gpu/kernels.rs::find_hsps -->
<!-- @source: src/gpu/mod.rs::LOG4 -->

## F.1 Decide which HSPs need the check
<!-- @id: f-band -->
IN SHORT: Only an HSP that scores between the threshold and three times the threshold gets the entropy check, because that is the only range where the check can change the decision.
WHAT GOES IN: The score of the extended hit, the threshold K (`--hspthresh`), and whether `--noentropy` was given.
WHAT HAPPENS: A score below K is rejected and a score above 3K is accepted, both without the check. A score from K to 3K goes on to F.2. With `--noentropy` nothing goes on.
WHAT COMES OUT: A decision, or one HSP whose bases have to be counted.
INVARIANT: K and 3K themselves are inside the range, as in KegAlign.

```mermaid
sequenceDiagram
    participant S as Score
    participant B as Range check
    participant A as Decided at once
    participant E as Base count
    S->>B: score, K, --noentropy
    B-->>A: below K, or above 3K
    B-->>E: from K to 3K
```

## F.2 Count the matching bases
<!-- @id: f-recount -->
IN SHORT: hspZ goes over the HSP once more and counts how many of its matching pairs are A, C, G and T.
WHAT GOES IN: The first and last base of the HSP, as the extension found them (E.4).
WHAT HAPPENS: The warp walks the HSP again and counts the positions where reference and query hold the same base, separately for A, C, G and T. The four counts travel together in one 64-bit word.
WHAT COMES OUT: Four counts and their sum.
INVARIANT: A mismatch, an N or another ambiguity code, a soft-masked base and anything outside the HSP are not counted.

```mermaid
sequenceDiagram
    participant H as HSP
    participant W as Warp
    participant C as Counts of A, C, G, T
    H->>W: first base to last base
    W->>W: keep equal pairs of A, C, G or T
    W-->>C: four counts in one word
```

## F.3 Scale the score and compare it with the threshold
<!-- @id: f-threshold -->
IN SHORT: The score is multiplied by a number between 0 and 1 that is small when the HSP is made of few different bases, and the HSP is kept only if the result still reaches the threshold.
WHAT GOES IN: The score, the four counts, and the single-precision value of ln 4 widened to double precision.
WHAT HAPPENS: With 20 or more counted bases, the entropy is the sum of −p ln p over the four bases, divided by that ln 4, where p is a base's count divided by the length of the HSP. The score times the entropy is compared with K, with the number conversions in the places where KegAlign has them. With fewer than 20 counted bases the score stands as it is.
WHAT COMES OUT: An HSP with its adjusted score, or a rejection.
INVARIANT: A mathematically cleaner ln 4, or conversions in other places, can flip a case that sits right at the threshold, so both stay as KegAlign has them.

```mermaid
sequenceDiagram
    participant C as Counts
    participant E as Entropy
    participant S as Scaled score
    participant K as Threshold K
    C->>E: sum of −p ln p, divided by ln 4
    E->>S: score × entropy
    S->>K: convert as KegAlign does, then compare
```
