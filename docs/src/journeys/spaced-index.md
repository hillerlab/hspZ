# The seed table: where every seed of the reference is

<!-- @source: src/seed.rs::Shape::parse -->
<!-- @source: src/seed.rs::SeedTable::build_parallel -->
<!-- @source: src/gpu/kernels.rs::seed_kmers -->
<!-- @source: src/gpu/kernels.rs::scatter_seeds -->
<!-- @source: src/index.rs::load_bin -->

## B.1 Read the seed pattern
<!-- @id: b-shape -->
IN SHORT: The seed pattern says which positions of a window are compared, and `12of19` compares 12 of 19.
WHAT GOES IN: `12of19`, `14of22`, or a pattern of your own, written with `1` or `T` for a compared position and `0` for a skipped one.
WHAT HAPPENS: hspZ notes how wide the pattern is, which positions are compared, and at which of them a transition is allowed.
WHAT COMES OUT: One checked pattern with 4 to 15 compared positions.
INVARIANT: In a pattern of your own, every compared position allows a transition, as in KegAlign.

```mermaid
sequenceDiagram
    participant C as --seed
    participant P as Pattern reader
    participant S as Seed pattern
    C->>P: a name, or 1, 0 and T
    P->>P: find the compared positions
    P-->>S: width, compared positions, transitions
```

## B.2 Check the whole window, then pack the compared bases
<!-- @id: b-validate -->
IN SHORT: A window gives a seed only if all of its bases are uppercase A, C, G or T, and the compared bases are then packed into one number, the seed word.
WHAT GOES IN: The seed pattern, and a position in the reference or the query where a window starts.
WHAT HAPPENS: Every base of the window is checked, across the full width of the pattern. Then the bases at the compared positions are packed, two bits each, into the seed word. The source calls it a k-mer.
WHAT COMES OUT: A seed word, or a mark that says this window has no seed.
INVARIANT: One soft-masked or ambiguous base anywhere in the window rejects it, even at a position that is not compared.

```mermaid
sequenceDiagram
    participant W as Window
    participant V as Check
    participant P as Packing
    participant K as Seed word
    W->>V: all bases of the window
    V->>P: only uppercase A, C, G, T
    P-->>K: compared bases, two bits each
```

## B.3 Count the seeds of the reference
<!-- @id: b-count -->
IN SHORT: Several CPU threads go over the reference block and count how many seeds fall into each part of the table.
WHAT GOES IN: A packed reference block, the seed pattern, the step between windows, and the number of CPU threads.
WHAT HAPPENS: Each thread takes its own range of positions and counts how many valid seed words it sends to each part of the table. A part is chosen by the first compared bases of the seed word (since 0.1.0). A pattern that is wider than 32 bases keeps one table per thread, with one count for each seed word.
WHAT COMES OUT: For every thread, its counts for every part.
INVARIANT: Position zero of the reference and the stepped starts follow KegAlign's rule exactly.

```mermaid
sequenceDiagram
    participant R as Reference block
    participant W as CPU threads
    participant C as Counts per thread
    R->>W: one range of positions each
    W->>W: check and pack every window
    W-->>C: counts, nothing shared
```

## B.4 Write the positions into the table
<!-- @id: b-scatter -->
IN SHORT: The counts tell every thread where to write, so the table comes out sorted and the same every time.
WHAT GOES IN: The counts per thread and part, and the same ranges of the reference.
WHAT HAPPENS: Running sums over parts and threads give every thread its own place to write. The threads go over the reference again and write each position, with the low bits of its seed word, into its part. Each part is then sorted on its own by a counting sort that fits into the CPU's cache (since 0.1.0). All pairs of a block are held at once where the host's memory allows, and in rounds otherwise.
WHAT COMES OUT: Two arrays. `index_table` says where the list of each seed word ends, and `pos_table` holds the positions, list after list.
INVARIANT: Inside every list the positions ascend. The arrays are identical to those of a builder with one thread, and to those that `hspZ index` stores for `run --index`.

```mermaid
sequenceDiagram
    participant C as Counts per thread
    participant S as Running sums
    participant W as CPU threads
    participant T as Seed table
    C->>S: counts by thread and part
    S-->>W: a place to write for each
    W->>T: write, then sort each part
    T-->>T: ends of the lists, and positions
```

## B.5 Make the seeds of the query
<!-- @id: b-query-seeds -->
IN SHORT: Every valid position of the query gives its own seed word first, and then one variant for each compared position with a transition.
WHAT GOES IN: One interval of the query, the seed pattern, and whether transitions are on.
WHAT HAPPENS: For each valid position, the exact seed word is written first. One variant follows for each compared position, with the transition at that position.
WHAT COMES OUT: A list of pairs of seed word and query position, in a fixed order.
INVARIANT: Seeds made on the host and seeds made on the GPU are in the same order: by query position, and inside a position the exact word before its variants. That is KegAlign's order.

```mermaid
sequenceDiagram
    participant Q as Query interval
    participant K as seed_kmers
    participant S as Running sums
    participant E as scatter_seeds
    participant O as Query seeds
    Q->>K: windows of the query
    K->>S: seeds per query position
    S-->>E: a place to write for each
    E-->>O: exact word, then its variants
```
