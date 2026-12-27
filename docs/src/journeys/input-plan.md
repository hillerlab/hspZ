# Input and plan: from two files to a fixed list of work

<!-- @source: src/sequence.rs::read_records -->
<!-- @source: src/sequence.rs::pack -->
<!-- @source: src/sequence.rs::encode -->
<!-- @source: src/plan.rs::bin_records -->
<!-- @source: src/plan.rs::plan_within_budget -->

## A.1 Read the sequences as they are
<!-- @id: a-decode -->
IN SHORT: hspZ reads FASTA, gzipped FASTA and 2bit files, and gets the same sequences from each of them.
WHAT GOES IN: The path of the reference or of the query.
WHAT HAPPENS: The first four bytes of the file tell which reader to use. Names, the order of the sequences, upper and lower case, and with them the soft-masking, are kept.
WHAT COMES OUT: The sequences in the order of the file, each with its name and its bases.
INVARIANT: The same genome in another file format gives the same sequences, before any planning and any work on the GPU.

```mermaid
sequenceDiagram
    participant P as File
    participant D as Format check
    participant R as Reader
    participant G as Sequences
    P->>D: first four bytes
    D->>R: FASTA, gzip or 2bit
    R-->>G: names and bases, case kept
```

## A.2 Pack the sequences of a block
<!-- @id: a-pack -->
IN SHORT: The sequences of one block are put one after another into a single buffer, with a separator after each.
WHAT GOES IN: The sequences chosen for one block, in the order of the file.
WHAT HAPPENS: They are joined with one `&` after each sequence, and a table records the name, start and length of each.
WHAT COMES OUT: One buffer of bytes, and the table that turns a position in the block back into a position on a chromosome.
INVARIANT: The last separator is stored, but it does not count in the block length that the GPU sees.

```mermaid
sequenceDiagram
    participant R as Sequences
    participant P as pack
    participant B as Block buffer
    participant C as Table of starts
    R->>P: names and bases, in file order
    P->>B: chrA & chrB &
    P->>C: name, start, length
    P-->>B: length without the last &
```

## A.3 Keep one alphabet for seeds and one for scores
<!-- @id: a-alphabets -->
IN SHORT: A seed may only contain uppercase A, C, G and T, while scoring also knows soft-masked bases, N, other codes and the separator.
WHAT GOES IN: The bases of a block as they were read, with their case.
WHAT HAPPENS: For seeds, every base that is not an uppercase A, C, G or T makes the seed invalid. For scores, each byte becomes one of eight symbols: A, C, G, T, L for a soft-masked base, N, X for any other code, and E for the separator.
WHAT COMES OUT: For each seed, whether it is valid, and a buffer of the eight symbols for scoring.
INVARIANT: A soft-masked base makes a seed invalid, and in scoring it is never taken for the uppercase base.

```mermaid
sequenceDiagram
    participant B as Block bases
    participant S as Seed alphabet
    participant E as Score alphabet
    participant K as Kernels
    B->>S: all bases under a seed
    S-->>K: two bits per base, or invalid
    B->>E: every byte
    E-->>K: A C G T L N X E
```

## A.4 Put whole sequences into blocks
<!-- @id: a-bins -->
IN SHORT: Sequences are sorted into blocks of about the same size, and no sequence is ever cut.
WHAT GOES IN: Number, length and place in the file of every sequence, and the block sizes for the reference (`-B`) and for the query.
WHAT HAPPENS: The longest sequence that is left goes into the block that is lightest so far. Ties are settled by the order of the file and by the number of the block.
WHAT COMES OUT: The reference blocks and the query blocks. Inside a block the sequences stay in the order of the file.
INVARIANT: The same input gives the same blocks every time, and a chromosome is never cut to reach a block size.

```mermaid
sequenceDiagram
    participant M as Sequence lengths
    participant L as Longest first
    participant R as Reference blocks
    participant Q as Query blocks
    M->>L: number, length, place in file
    L-->>R: whole sequences, balanced
    L-->>Q: with the query's own block size
```

## A.5 Check that the work fits the GPU
<!-- @id: a-preflight -->
IN SHORT: Every reference block is paired with every query block, and the blocks are made smaller until the largest pair fits into the GPU's memory.
WHAT GOES IN: The reference blocks, the query blocks, the memory that is free on the GPU, `--max-hits`, and the number of workers.
WHAT HAPPENS: The planner forms all pairs of a reference block and a query block, which are the work units, and estimates the memory of the largest one. If it does not fit, both block sizes are halved and the planner tries again. With `--kegalign-bins` a unit that does not fit stops the run with a message, because the blocks must stay as they are.
WHAT COMES OUT: The work units in a fixed order, and which worker gets which. On GPUs of one kind the units are divided by their estimated load, and otherwise each worker gets whole reference blocks (page H).
INVARIANT: The blocks change before anything is allocated on the GPU, and a chromosome is never cut inside a work unit. A single sequence that is too large for the GPU stops the run.

```mermaid
sequenceDiagram
    participant R as Reference blocks
    participant Q as Query blocks
    participant P as Memory check
    participant W as Work units
    participant G as Workers
    R->>P: blocks to try
    Q->>P: blocks to try
    P->>P: fits, or halve both sizes
    P-->>W: all pairs, in a fixed order
    W-->>G: by estimated load, or whole blocks
```
