# Output: from accepted HSPs to the lines of a segments file

<!-- @source: src/gpu/mod.rs::tail_lean -->
<!-- @source: src/hsp.rs::dedup_and_order -->
<!-- @source: src/hsp.rs::dedup_and_order_with -->
<!-- @source: src/run.rs::Settler -->
<!-- @source: src/hsp.rs::records -->
<!-- @source: src/hsp.rs::render_records -->
<!-- @source: src/run.rs::Emitter::emit_unit -->
<!-- @source: src/partition.rs::Partitioner::plan -->

## G.1 Collect the accepted HSPs
<!-- @id: g-compact -->
IN SHORT: The accepted HSPs of a chunk are gathered into one list, in the order in which they were extended.
WHAT GOES IN: The HSP array and its flags (E.5), one entry per hit that passed, in that order.
WHAT HAPPENS: The GPU makes a running sum over the flags and copies the accepted HSPs next to each other, in the order of the extension. The host receives only the part in use. A chunk with at most 4,096 hits that passed skips all of this (since 0.1.2): the host copies the entries as E.5 left them and keeps those with a positive score. These are exactly the accepted ones, because an accepted entry holds its score with the fraction cut off, which is at least the threshold, and a rejected one holds 0. With `--hspthresh` below 2 every chunk takes the route over the GPU.
WHAT COMES OUT: The accepted HSPs of one chunk, before duplicates are removed.
INVARIANT: Both routes give the same list, in the same order. Collecting only changes how tightly the HSPs are stored.

```mermaid
sequenceDiagram
    participant H as HSP array
    participant D as Sum over flags
    participant C as Collecting
    participant R as Accepted HSPs
    H->>C: every entry
    D->>C: rank of each accepted HSP
    C-->>R: accepted HSPs, in order
    H-->>R: up to 4,096 hits: copied, positive scores kept
```

## G.2 Remove duplicates as KegAlign does
<!-- @id: g-dedup -->
IN SHORT: HSPs on one diagonal that are copies of each other or contain each other are reduced to one, by exactly the rule KegAlign uses.
WHAT GOES IN: The accepted HSPs of one chunk and one strand.
WHAT HAPPENS: A sort by diagonal that keeps the order of equal HSPs brings such HSPs next to each other. Then each HSP is compared with the one before it in that sorted list, and it is dropped if the two lie on one diagonal and one contains the other. Since 0.1.3 a thread of its own does this: the loop over the batches hands it the chunks of every batch and goes on, and the thread works through them in the order they were sent, one chunk at a time. A chunk with 262,144 HSPs or more is sorted on several threads. That gives the same list, because two HSPs that the sort could swap are the same HSP.
WHAT COMES OUT: One HSP for each series of HSPs that are copies of each other or contain each other.
INVARIANT: The comparison is with the HSP just before in the sorted list, kept or not. Comparing with the last kept one would be wrong, because two HSPs that do not touch can both lie inside a third. Where the sort runs, and on how many threads, changes no HSP and no order.

```mermaid
sequenceDiagram
    participant R as Accepted HSPs
    participant S as Sort by diagonal
    participant U as Compare with the one before
    participant K as Kept HSPs
    R->>S: diagonal, reference start, length, score
    S->>U: duplicates lie side by side
    U-->>K: the first of each series
```

## G.3 Sort into the order LASTZ expects
<!-- @id: g-lastz-order -->
IN SHORT: The HSPs that are left are sorted by where they start in the query.
WHAT GOES IN: The HSPs after G.2.
WHAT HAPPENS: A second sort orders them by query start, then reference start, then length, then score with the highest first. It also keeps the order of equal HSPs.
WHAT COMES OUT: The HSPs in the order of a segments file.
INVARIANT: Both sorts keep the order of equal entries, and a diagonal is computed in unsigned numbers that wrap around. Both are needed for output identical to KegAlign's.

```mermaid
sequenceDiagram
    participant K as Kept HSPs
    participant L as Sort for LASTZ
    participant O as Ordered HSPs
    K->>L: query start, reference start, length, score
    L-->>O: by query start first
```

## G.4 Turn block positions into chromosome positions
<!-- @id: g-coordinates -->
IN SHORT: A position inside a block becomes a chromosome name and a position on that chromosome.
WHAT GOES IN: The HSPs with positions inside their blocks, the tables of starts (A.2), and the strand.
WHAT HAPPENS: A search in the table of starts finds the chromosome of each HSP. Starts become one-based, and ends stay inclusive. For the minus strand the HSPs are taken from the last to the first.
WHAT COMES OUT: The eight fields of each line of a segments file.
INVARIANT: The conversion never joins positions across the `&` between two chromosomes.

```mermaid
sequenceDiagram
    participant H as Ordered HSPs
    participant C as Tables of starts
    participant R as Conversion
    participant T as Lines
    H->>R: start and length inside the block
    R->>C: which chromosome holds this position?
    C-->>R: name, and where it starts in the block
    R-->>T: one-based, end included
```

## G.5 Write the files, or one archive
<!-- @id: g-emit -->
IN SHORT: Work units can finish in any order, but their files are written in the order of the plan.
WHAT GOES IN: Finished work units, in whatever order the GPUs finish them.
WHAT HAPPENS: A finished unit waits until every unit before it has been written. With `-D` the HSPs are then split along their diagonals. A folder, or an archive with fixed timestamps, receives every entry that has at least one line. With `--query-list` every query has its own place in the order, its own state for `-D`, and its own output.
WHAT COMES OUT: The files `tmp<n>.block<q>.r<r>.{plus,minus}[.splitN].segments`.
INVARIANT: The order in which workers finish never changes a file name, the splitting by `-D`, the order of the entries in an archive, or a byte.

```mermaid
sequenceDiagram
    participant W as Finished work units
    participant O as Waiting for their turn
    participant P as Split with -D
    participant S as Folder or archive
    W->>O: results in any order
    O->>P: only the next unit of the plan
    P-->>S: whole, or split along diagonals
    S-->>S: entries with at least one line
```
