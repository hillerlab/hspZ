# The join: seed hits found from two lists, and most of them dropped at once

<!-- @source: src/gpu/join.rs::Engine::join_table -->
<!-- @source: src/gpu/join.rs::Engine::join_range_hits -->
<!-- @source: src/gpu/join.rs::Engine::without_join -->
<!-- @source: src/gpu/join.rs::Engine::join_plan -->
<!-- @source: src/gpu/kernels.rs::proof_fill -->
<!-- @source: src/gpu/kernels.rs::proof_join_two -->
<!-- @source: src/gpu/proof.rs::care_score -->
<!-- @source: src/gpu/proof.rs::still_undecided -->
<!-- @source: src/gpu/join.rs::Engine::join_extend -->
<!-- @source: src/gpu/join.rs::StrandHsps::deal -->

## I.1 List the seeds of the query strand too
<!-- @id: i-table -->
IN SHORT: The query strand gets a seed table like the reference's, and both tables keep the bases around every seed position next to the entry.
WHAT GOES IN: One strand of a query block, and the seed table of the reference block (page B).
WHAT HAPPENS: On the GPU, the seed words of the strand are counted and put into lists, one list per seed word, as for the reference. Next to every entry of both tables, 128 bases around the seed position are stored in four words of 64 bits. A word holds 32 bases in two bits each. The first word has the positions of the seed that are not compared and the bases right next to the seed, the second the next 16 bases on either side, and the other two the 32 bases beyond those on either side. A soft-masked base is stored as the base it is.
WHAT COMES OUT: Two tables in the order of the seed words. With the compared bases, which the seed word itself gives, 60 bases to the left and 61 to the right of a hit are known for the default pattern.
INVARIANT: A strand whose table would need more than half of the free GPU memory is taken in parts. A part is some of the strand's batches, and no batch is ever divided, so the parts give the HSPs of the whole strand.

```mermaid
sequenceDiagram
    participant Q as Query strand
    participant T as Query table
    participant R as Reference table
    participant B as Stored bases
    Q->>T: seed words, counted and listed
    T->>B: 128 bases beside every entry
    R->>B: 128 bases beside every entry
```

## I.2 Keep the chunks where they would be without the join
<!-- @id: i-chunks -->
IN SHORT: The join counts the seed hits of every batch first, and a batch that `--max-hits` would cut is done by lookup, as before 0.2.0.
WHAT GOES IN: The seed words at every query position, and the lengths of their lists in the reference block.
WHAT HAPPENS: The hits of each batch of the query are added up, reference block by reference block. Without the join, a batch is cut into chunks where its hits reach `--max-hits`, and an HSP found on both sides of such a cut is written twice. A batch with enough hits to be cut is therefore run without the join: its seeds are looked up (page C), it is cut where `--max-hits` says, and every hit goes to the score gate.
WHAT COMES OUT: The batches that the join does, and the few that are done by lookup.
INVARIANT: Every chunk ends where it ends in a run without the join, so the same duplicates are removed and the same HSPs are written.

```mermaid
sequenceDiagram
    participant Q as Query chunks
    participant C as Count of hits
    participant J as Join
    participant L as Lookup, as on page C
    Q->>C: seed words of each chunk
    C-->>J: fewer hits than --max-hits
    C-->>L: enough hits to be cut
```

## I.3 Divide the work into launches
<!-- @id: i-plan -->
IN SHORT: The join works out how much work each seed word is, so that every warp of a launch gets the same amount. A launch is one start of a kernel on the GPU.
WHAT GOES IN: For each seed word, the length of its list in the reference and in the query.
WHAT HAPPENS: The work of every seed word is counted in rounds, where a round is up to 32 hits, and kept as a running sum. A launch is a range of rounds, and each of its warps does as many rounds as the next. A launch gets as many rounds as it can have while the hits it lets through still fit into their buffer.
WHAT COMES OUT: The number of rounds and of hits, and where each launch starts and ends.
INVARIANT: Which hits there are is fixed before this step, which only divides the work into launches.

```mermaid
sequenceDiagram
    participant W as Seed words
    participant P as Running sum of work
    participant L as Launches
    W->>P: rounds per seed word
    P-->>L: equal ranges of rounds
```

## I.4 Test every hit from the stored bases
<!-- @id: i-proof -->
IN SHORT: For each hit, the stored bases give an upper limit for its score, and a hit whose limit stays below the threshold is dropped without reading either genome.
WHAT GOES IN: For one seed word, its entries in the reference and in the query with their stored bases, and three scores from the scoring matrix: for a match, a transition and a transversion.
WHAT HAPPENS: All hits of one seed word are the entries of one list against the entries of the other. One read of a reference entry serves 32 query entries, whose bases wait in registers. Every pair of bases gets the score of its class, which is never below its real score. Each side is cut into groups of bases. For a group, the best score a stretch ending inside it could have is the sum up to the group before plus a match for every equal base. A side has ended when the sum has fallen by more than X-drop. A hit is dropped when both sides have ended and their best scores together stay below the threshold. That takes 14 bit counts per hit. On the left side the compared bases of the seed come first, and their exact score is known for a whole list at once. What this first step cannot decide is tested once more from the same bases, with finer classes and smaller groups.
WHAT COMES OUT: The hits that could still pass, each with its position in both sequences.
INVARIANT: A hit is dropped only if its exact score is below the threshold. Soft-masked and ambiguous bases only raise the limit, so it stays an upper limit. What the test cannot decide goes on to the score gate.

```mermaid
sequenceDiagram
    participant R as Reference entry
    participant Q as 32 query entries
    participant U as Upper limit
    participant F as Finer second step
    participant G as Score gate
    R->>U: its stored bases, read once
    Q->>U: their stored bases, in registers
    U-->>F: not decided
    F-->>G: could still pass
```

## I.5 Score and extend what is left
<!-- @id: i-extend -->
IN SHORT: The hits that are left go through the exact score gate and the extension, as on pages D to F.
WHAT GOES IN: The hits that the test let through, as the launches bring them.
WHAT HAPPENS: The score gate scores them exactly (D.3) and what passes is collected. The collected hits are then extended as the hits of a chunk are (page E), with the entropy check of page F. Hits that follow one another on one diagonal are extended once.
WHAT COMES OUT: Accepted HSPs, each with the query position of its seed.
INVARIANT: The exact scoring, the extension and the entropy check follow the same rules as without the join, so an HSP has the same start, length and score.

```mermaid
sequenceDiagram
    participant H as Hits let through
    participant G as Score gate
    participant C as Collected hits
    participant E as Extension and entropy
    participant A as Accepted HSPs
    H->>G: as they come
    G-->>C: passed the exact score
    C->>E: a run on one diagonal once
    E-->>A: HSP with its seed's query position
```

## I.6 Give every HSP back to its chunk
<!-- @id: i-deal -->
IN SHORT: The join finds hits in the order of the seed words, so the host sorts the HSPs back into the chunks of the query.
WHAT GOES IN: The accepted HSPs of one strand, and the query position of the seed of each.
WHAT HAPPENS: The host puts each HSP into the batch that its seed belongs to, and every batch that the join did is one chunk (I.2). Duplicates are then removed chunk by chunk and the HSPs are sorted for LASTZ, as on page G.
WHAT COMES OUT: For every chunk, the same HSPs as without the join.
INVARIANT: Removing duplicates depends only on which HSPs a chunk holds, whatever order they arrived in. The chunks are the same (I.2), so the files are the same.

```mermaid
sequenceDiagram
    participant A as Accepted HSPs
    participant H as Host
    participant C as Query chunks
    participant O as Output, as on page G
    A->>H: HSP and query position of its seed
    H->>C: into the chunk of that seed
    C-->>O: duplicates removed per chunk
```
