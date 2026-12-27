# Finding seed hits by lookup: from the query's seeds to an ordered list of hits

<!-- @source: src/gpu/kernels.rs::find_num_hits -->
<!-- @source: src/gpu/kernels.rs::scan_blocks -->
<!-- @source: src/gpu/mod.rs::chunk_limits -->
<!-- @source: src/gpu/mod.rs::chunk_limits_sparse -->
<!-- @source: src/gpu/mod.rs::exclusive_scan_hit_totals -->
<!-- @source: src/gpu/kernels.rs::find_hits_dense -->
<!-- @source: src/gpu/kernels.rs::find_hits_dense_warp -->
<!-- @source: src/gpu/mod.rs::use_warp_find_hits -->
<!-- @source: src/gpu/kernels.rs::bucket_nibbles -->
<!-- @source: src/gpu/kernels.rs::run_bucket_counts -->
<!-- @source: src/gpu/kernels.rs::find_hits_groups_bucketed -->
<!-- @source: src/gpu/kernels.rs::fold_counts -->
<!-- @source: src/gpu/kernels.rs::fold_fill -->
<!-- @source: src/seed.rs::fold_tables -->
<!-- @source: src/gpu/kernels.rs::fold_seed_counts -->
<!-- @source: src/gpu/kernels.rs::scan_blocks_sat -->

## C.1 Count the hits of every seed
<!-- @id: c-count-hits -->
IN SHORT: For each seed of the query, hspZ looks up how many times the same seed occurs in the reference.
WHAT GOES IN: The seeds of the query (B.5) and the `index_table` of the reference block (B.4).
WHAT HAPPENS: `index_table` holds where the list of each seed word ends. The kernel `find_num_hits` subtracts the end of the list before from the end of the seed's own list. It keeps the start of the list next to the count, so the table is not read again when the hits are written.
WHAT COMES OUT: For every query seed, the number of its hits and the start of its list.
INVARIANT: A seed word with an empty list counts zero, and the order of the seeds does not change.

```mermaid
sequenceDiagram
    participant Q as Query seeds
    participant I as index_table
    participant C as find_num_hits
    participant N as Hit counts
    Q->>C: the seed word of each seed
    C->>I: end of its list minus the end before
    C-->>N: count and start of the list, per seed
```

## C.2 Add the counts up
<!-- @id: c-scan-hits -->
IN SHORT: A running sum over the counts gives the total number of hits, and tells every seed where its hits will be written.
WHAT GOES IN: The hit counts of the seeds, on the GPU.
WHAT HAPPENS: The GPU sums inside groups of 256 counts. The host takes one sum per group, makes the running sum over the groups, and sends back where each group starts. The GPU adds that to its sums. A batch with more hits than a 32-bit number can hold is refused before the count can wrap around.
WHAT COMES OUT: For every seed the number of hits up to and including its own, and the total for the batch.
INVARIANT: Only one sum per group travels between GPU and host. When `--max-hits` cuts a batch, the group of 256 counts that holds each cut is copied as well, and nothing more.

```mermaid
sequenceDiagram
    participant D as Counts on the GPU
    participant B as Sums per block
    participant H as Host
    participant P as Running sums
    D->>B: 256 counts per block
    B-->>H: one sum per block
    H-->>B: where each block starts
    B-->>P: hits up to each seed
```

## C.3 Cut a large batch into chunks
<!-- @id: c-chunks -->
IN SHORT: A batch with `--max-hits` hits or more is cut into chunks, at the same seeds where KegAlign cuts.
WHAT GOES IN: The running sums, the total, and the value of `--max-hits`.
WHAT HAPPENS: Most batches are one chunk. A larger batch is cut the way KegAlign cuts it. A search in the running sums finds the last seed below a limit, and the chunk ends there. The first limit is `--max-hits`, and each later one is the hits up to the previous cut plus `--max-hits`. The sums per block lead to the right place, and `HSPZ_CHUNK_WALK=full` copies all running sums to the host for this, as before 0.0.4.
WHAT COMES OUT: For each chunk, its range of seeds and its exact range of hits.
INVARIANT: The hits of one seed are never divided between two chunks, so a chunk can go over `--max-hits` by the hits of one seed.

```mermaid
sequenceDiagram
    participant T as Total hits
    participant P as Running sums
    participant L as Search for the cut
    participant C as Chunks
    T->>L: --max-hits
    L->>P: which seed is in front of the cut?
    P-->>L: hits up to that seed
    L-->>C: range of seeds, range of hits
```

## C.4 Give each warp 32 seeds
<!-- @id: c-mapping -->
IN SHORT: The GPU threads work in groups of 32 called warps, and each warp writes the hits of 32 seeds that follow one another.
WHAT GOES IN: The seeds of one chunk, each with the start of its list and its running sum.
WHAT HAPPENS: A warp takes 32 seeds in a row (since 0.1.0). Each lane, which is one thread of the warp, loads one seed. The running sums say how many of the warp's hits come before each seed. The lanes then spread over those hits, and each finds the seed that owns its hit in five steps, reading a value from another lane in each (a shuffle). A warp asks for four rounds of 32 reference positions before it stores any hit, so four loads are on their way at once. `HSPZ_FIND_HITS_GROUPS=0` and `--paired` use the earlier ways: one thread per seed, or one warp per seed at 8 or more hits per seed.
WHAT COMES OUT: The same hits, whichever way is used.
INVARIANT: The way threads are mapped to seeds changes how memory is read. Where a hit is written comes from the running sums, so it stays the same.

```mermaid
sequenceDiagram
    participant C as Chunk
    participant R as 32 seeds
    participant L as Lanes
    participant P as pos_table
    participant A as Seed hits
    C->>R: seed, list start and running sum per lane
    R->>L: hits before each seed
    L->>P: four rounds of 32 positions
    P-->>A: written where the sums say
```

## C.5 Write each seed's hits from back to front
<!-- @id: c-expand -->
IN SHORT: Each place where the seed occurs in the reference becomes one seed hit, and the hits of one seed are written in reverse.
WHAT GOES IN: The running sums, the reference positions of each list, the query positions, and where the chunk starts.
WHAT HAPPENS: Every reference position in the seed's list is paired with the seed's query position. The pairs are written backwards, starting just below the seed's running sum.
WHAT COMES OUT: The array of seed hits, in the order in which KegAlign has them.
INVARIANT: The chunks are cut and duplicates are removed later in this reverse order, so another order could give other HSPs.

```mermaid
sequenceDiagram
    participant S as One query seed
    participant B as Its list
    participant P as Running sum
    participant A as Seed hits
    S->>B: start to end of the list
    B->>P: occurrence number j
    P-->>A: place = sum − 1 − chunk start − j
```

## C.6 Or write each hit straight into its reference window
<!-- @id: c-expand-bucketed -->
IN SHORT: Since 0.1.0 the hits are written sorted by the stretch of the reference they point into, which is the order the score gate wants.
WHAT GOES IN: The same seeds. For each seed word, its number of hits per reference window, kept in four bits per window in a table as large as `index_table`. For the few seed words with more than 14 hits in one window, rows of window edges. The windows are those of the score gate (D.6).
WHAT HAPPENS: This replaces C.4 and C.5 when the score gate reads the hits by reference window and passes them on in that order. One pass adds up the counts per window for every group of 32 seeds, and a running sum gives each group its place in each window. A warp then takes the hits of its group window by window and numbers them. In each round, lane `l` stores hit number `round + l` at the group's place plus that number, so one store writes 32 hits side by side.
WHAT COMES OUT: The seed hits, already grouped by reference window. The steps that write them in KegAlign's order first, count them and move them are not needed.
INVARIANT: Each window holds the same hits that the sorting of D.6 would put there. Only the order inside a window differs, and no later step depends on it. `HSPZ_HITS_BUCKETED=check` compares the two on the host, and `HSPZ_HITS_BUCKETED=0` brings back C.4 and C.5.

```mermaid
sequenceDiagram
    participant K as Counts per seed word and window
    participant R as 32 seeds
    participant S as Running sum
    participant W as Warp
    participant A as Hits by window
    K->>R: hits per window, for each seed
    R->>S: totals of the run per window
    S-->>W: the run's place in each window
    W->>A: window by window, 32 hits per store
```

## C.7 Look up each position once, in a table that holds the variants
<!-- @id: c-fold -->
IN SHORT: Since 0.1.1 a second seed table already contains the transition variants, so each query position is looked up once, where it took 13 lookups before.
WHAT GOES IN: The seed table of a reference block, the positions of the pattern that allow a transition, and query seeds made without transitions.
WHAT HAPPENS: With transitions, a query position has its seed word and that word with one compared position changed, which makes 13 seeds for `12of19`. The 13 words differ, so their lists share no position. The GPU builds a second table in which the list of each seed word is those 13 lists joined, window by window. C.1 to C.6 then run on it with one seed per position and four seeds per warp. A batch with `--max-hits` hits or more, which C.3 would cut, is given up on this table and run again with plain seeds on the plain table. Since 0.1.2 one kernel counts a batch on this table: while the table is built, the hits of each seed word per window are stored next to it, one pass adds them up per run of four seeds and window, and one saturating running sum gives each run its place in each window and the batch its total. The count of C.1 and the sum of C.2 are not run.
WHAT COMES OUT: The same hits per batch from a thirteenth of the seeds, read from lists that are thirteen times as long.
INVARIANT: A batch on this table holds exactly the hits of its plain seeds, and it is never cut into chunks. `HSPZ_FOLD=check` compares every table built on the GPU with the host's, and `HSPZ_FOLD=0` runs every batch on the plain table.

```mermaid
sequenceDiagram
    participant P as Plain table
    participant F as Table with variants
    participant Q as Query position
    participant B as Batch
    participant A as Hits by window
    P->>F: each list joined with its 12 variants
    Q->>B: one seed per position
    B->>F: count, and read one piece per window
    F-->>A: each hit of the position, once
    B-->>P: --max-hits or more: again, plain
```
