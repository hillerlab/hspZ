# Several GPUs at once: the same work, in the same order

<!-- @source: src/plan.rs::assign_bins -->
<!-- @source: src/plan.rs::unit_partition -->
<!-- @source: src/plan.rs::cost_unit_partition -->
<!-- @source: src/run.rs::unit_cost_policy -->
<!-- @source: src/run.rs::partition_policy -->
<!-- @source: src/run.rs::run_bins -->
<!-- @source: src/run.rs::PackCache -->
<!-- @source: src/run.rs::seed_and_filter_all -->
<!-- @source: src/run.rs::UnitOutput -->
<!-- @source: src/run.rs::Emitter::emit_unit -->

## H.1 Divide the work among the workers
<!-- @id: h-assign -->
IN SHORT: Each worker drives one GPU, and each work unit of the plan goes to exactly one worker.
WHAT GOES IN: The reference blocks and work units of the plan, the number of workers, and the kind of every GPU in the run.
WHAT HAPPENS: When every worker has its own GPU and all GPUs are of one kind, a unit's load is estimated as the bases of its reference block times the bases of its query block. Whole reference blocks go to the worker with the least load while they fit into its share. The rest becomes one row of work units, which is cut so that the busiest worker carries as little as possible. If this does not make the busiest worker at least 3% lighter in the model, the older rule runs: whole blocks first, then stretches of neighbouring query blocks with equal numbers of units. In every other case the longest block goes to the worker that is lightest so far. Ties are settled the same way every time.
WHAT COMES OUT: For each worker, an ordered list of visits. A visit is one reference block and a stretch of its query blocks.
INVARIANT: Every work unit has exactly one owner. A block shared by two workers costs one more build of its seed table, and the units stay the same.

```mermaid
sequenceDiagram
    participant P as Plan
    participant L as Dividing rule
    participant W0 as Worker 0
    participant W1 as Worker 1
    P->>L: blocks, units, kinds of GPU
    L-->>W0: visits: block and query blocks
    L-->>W1: visits: block and query blocks
```

## H.2 Prepare a reference block once per visit
<!-- @id: h-reference-state -->
IN SHORT: Before a worker starts on a reference block, it builds the block's seed table and copies it to the GPU.
WHAT GOES IN: The worker's next visit: a reference block with its sequences, or the block's arrays from a file made by `hspZ index`.
WHAT HAPPENS: The worker packs the block and builds its seed table (page B), or loads both from the index. It then creates an engine, which is the state of one GPU for one reference block, and copies the reference data to the GPU.
WHAT COMES OUT: An engine that is ready for every query block of the visit.
INVARIANT: The number of builds plus loads from an index, the number of engines created, and the number of copies of reference data each equal the number of visits. When workers own whole blocks, that is the number of blocks.

```mermaid
sequenceDiagram
    participant W as Worker
    participant P as Packing
    participant S as Seed table
    participant E as Engine on the GPU
    W->>P: the visit's reference block
    P->>S: packed reference bases
    S->>E: index_table and pos_table
    E-->>W: ready for query blocks
```

## H.3 Run every query block of the visit
<!-- @id: h-query-work -->
IN SHORT: The engine stays, and one query block after another runs against it.
WHAT GOES IN: An engine that is ready, and the query blocks of the visit. When workers own whole blocks, those are all query blocks of the plan.
WHAT HAPPENS: Each query block is packed, its reverse complement is made, and it is cut into intervals and batches. Then it runs on the strands that were asked for. Where the host has memory for all packed query blocks of the run at once, each is packed once and kept for every visit (since 0.1.2). Otherwise each unit packs its own, ahead of time where H.4 allows.
WHAT COMES OUT: One finished result for each work unit, which is a reference block with a query block.
INVARIANT: Inside a visit, the work units run in the plan's order of query blocks. With `--query-list`, the queries of a block run in the order of the list.

```mermaid
sequenceDiagram
    participant Q as Query blocks
    participant B as Intervals and batches
    participant E as Engine on the GPU
    participant U as Result of the unit
    Q->>B: pack, both strands, cut
    B->>E: batches of seeds, in order
    E-->>U: accepted HSPs, plus and minus
```

## H.4 Do in parallel only what cannot change the order
<!-- @id: h-overlap -->
IN SHORT: While the GPU works on one batch, the host prepares the next, and the order of the batches stays the same.
WHAT GOES IN: The batch that the GPU is running, and what comes next: query seeds, a query block or a reference block.
WHAT HAPPENS: The host makes seeds several batches ahead of the GPU, and they are copied to the GPU while the current kernels run. The query block of the next unit is packed, and the reference block of the next visit is built or loaded, on threads next to the current unit (since 0.1.0). While the kernels of the current batch wait in the queue, the copy for the next batch is started, and the HSPs of the previous batch are sorted and their duplicates removed (since 0.1.1). Where the host needs a result from the GPU, such as a count, it still waits for it.
WHAT COMES OUT: Less time in which the GPU waits for the host, with the same sequence of batches.
INVARIANT: Doing work in parallel never changes the order of the chunks, of the hits that passed, or of the lists of HSPs that come back.

```mermaid
sequenceDiagram
    participant C as Current batch on the GPU
    participant S as Next seeds and their copy
    participant R as Next query block or reference block
    participant H as Host waits for a count
    C->>S: copy runs alongside
    C->>R: CPU work runs alongside
    C-->>H: sums per block, or counts
    H-->>C: goes on in order
```

## H.5 Hand over the results in the order of the plan
<!-- @id: h-replay -->
IN SHORT: A work unit that finishes early waits until all units before it are written.
WHAT GOES IN: The results of the work units, as the workers finish them, in any order.
WHAT HAPPENS: The results wait under their number in the plan, and only the next expected unit is passed on to be written. With `--query-list` there is one such order per query. A unit that arrives twice, or one that is not in the plan, is an error.
WHAT COMES OUT: File names, the splitting by `-D`, the order of entries in an archive and the bytes, all the same on every run.
INVARIANT: Nothing in the output shows in which order the GPUs finished.

```mermaid
sequenceDiagram
    participant W0 as Worker 0
    participant W1 as Worker 1
    participant B as Waiting by number
    participant E as Writing
    W1->>B: unit 3 is finished
    W0->>B: unit 2 is finished
    B->>E: pass on unit 2
    B->>E: pass on unit 3
```
