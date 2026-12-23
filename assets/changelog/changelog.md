<p align="center">
  <p align="center">
    <img width=100 align="center" src="../figures/hz.png" >
  </p>

<p align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="../figures/hillerlab-dark.png"
    >
    <source
      media="(prefers-color-scheme: light)"
      srcset="../figures/hillerlab-light.png"
    >
    <img
      width="200"
      alt="Hiller Lab"
      src="../figures/hillerlab-light.png"
    >
  </picture>
</p>

  <span>
    <h1 align="center">
        CHANGELOG
    </h1>
  </span>

  <p align="center">
    <a href="https://github.com/hillerlab/hspZ" reference="_blank">
      <img alt="GitHub License" src="https://img.shields.io/github/license/hillerlab/hspZ?color=blue">
    </a>
  </p>
</p>

All notable changes to `hspZ` are documented here, newest first.

## [0.2.0] — 2026-12-23

One new way to find the seed hits, which a `run` uses by itself, and two refusals where a run could have
gone wrong unseen. Every byte of the output is the same as with 0.1.3, with the join and without it.
hg38 × mm39 from FASTA on one A100 takes 113 s instead of 322 s.

**The seed hits are found by joining the two sequences' seed lists** (new, on by default; `--no-join` turns
it off). Until now every query position's seed words were looked up in the reference's table, and every hit
read the reference at a place of its own before the score gate could refuse it. Between distant genomes the
gate refuses nearly all of them. The query strand now gets a table too: all hits of one seed word are one
list of reference entries against one list of query entries, and every entry carries 128 bases of its
surroundings beside it, two bits a base. One read of a reference entry serves 32 query entries whose bases
wait in registers. Population counts over those bases give an upper bound on what the hit's ungapped
extension can score on either side, and a proof that the X-drop walk has ended inside the stored bases. A
hit whose two bounds together stay below `--hspthresh` cannot pass the score gate and is dropped; what this
first test leaves undecided is asked once more from the same bases with finer classes; every other hit goes
to the gate and the extension it went to before. The bound is never below the exact score, because every
pair of bases gets a class score no smaller than its own, and a chunk ends where it ended without the join
(one whose hits reach `--max-hits` is done without it). So the segment files are the same files.

One A100 80GB, 48 threads on the card's own socket, without `--time`, 0.1.3 and this version interleaved in
one job, the same bytes in every run of a pair:

| pair and options | 0.1.3 | 0.2.0 | |
| --- | ---: | ---: | --- |
| hg38 × mm39, none | 322.1, 322.5 s | **113.3, 112.4 s** | 2.9 times faster |
| hs1 × HLpanTro7 with the repeat mask for primates, `--hspthresh 4500 -D` | 452.4 s | **184.9, 183.9 s** | 2.5 times faster |
| the same without that mask, 87,470,206 HSPs | 502.4 s | **219.4, 218.6 s** | 2.3 times faster |
| hg38 × mm39, `--seed 14of22` | 136.5 s (`--no-join`) | **64.4 s** | 2.1 times faster |

**When a run uses it.** With no join option, wherever the join's proof holds and its tables fit the device.
Where they do not, the run prints one line on standard error (`hspz lossless join: not used in this run
(...)`, or `... not used for the reference block N (...)`) and takes the path without the join, for the
whole run or for that block: the same files, slower. That is a run with `--index`, `--paired`, `--cpu-only`,
`--hit-stats` or `--dump-raw`, a seed of more than 32 bases or 15 care positions, an `--xdrop` outside 0 to
1,048,576, an `--hspthresh` outside 0 to 1,073,741,824, `--ambiguous` scores above zero, a scoring matrix
the class bound cannot cover, or a reference block of more than 4,293,918,720 bases; and a block whose
tables do not fit beside the join's own buffers and room for `--max-hits` hits, in 1, 2, 4, 8 or 16 windows
of seed words. `--join` requires the join: each of these cases stops such a run and says why.

**What it costs is device memory**: 32 bytes of stored bases for every seed position of a reference block,
beside the block's tables. hg38 × mm39's peak goes from 14.6 to 20.8 GiB, the masked close pair's from 16.0 to 25.3 GiB. On a card with less room the run takes the reference's bases in
several windows, or a block without the join. An L4 (24 GB) takes 275.2 s for hg38 × mm39 instead of 1,115.2 s with `--no-join`, at a peak of 16.5 GiB.

**Three options go with `--join`** and decide what is on a card at once, never the bytes. `--join-merge
BASES` joins consecutive reference blocks of up to that many bases, so that a word's hits are one list and
not one per block. `--join-windows W` holds the stored bases for one of `W` windows of seed words at a time.
`--join-deal query`, with several cards and merged blocks, gives every worker the whole reference and a share
of the query's chunks.

**A build for cards that multiply bit matrices** (feature `join-matrix-native`, PTX 7.1 for `sm_80` and
later; chosen at run time with `HSPZ_JOIN_PROOF=matrix`) takes the counts of 128 pairs of entries at once.
It answers the same question, so it never changes an output. The default build does not hold it and runs
wherever 0.1.3 ran: its 45 kernels of 0.1.3 are the same bytes, and 11 are new.

**Two refusals** (corrections; each is a run that 0.1.3 let go on). A batch whose hits in one block of 256
seeds pass 2^32 − 1 is refused by name: the count is kept in 32 bits, and 0.1.3 let it wrap and went on with
a wrong total. `--diagonal-runs` with a threshold below 0 is refused where its table would be used: that a
survivor's record is its neighbour's is proven for a threshold of 0 or more.

**A FASTA can be read on the run's threads** (`HSPZ_HOST_PARALLEL=1`, off unless set): a plain FASTA is read
and prepared on up to 16 of them, and a joined strand's HSPs are dealt to their chunks beside the device's
next work. The records are the same either way.

**The crate is a library** with the binary on top: `hspz_gpu` exports `run_cli_from`, `cli_main` and
`Fallible`. Nothing else of the engine is public.

Checked: 347 unit tests (231 in 0.1.3), 354 with the feature `join-matrix`. With the tests that need a device, on a local 4 GB AMD card through ZLUDA: 367 passed; 9 that need other inputs or run for long were left out. The sieve identity suite on an A100 with 0.1.3's binary as the control: 114 arms, every arm byte-identical, one of them the run that chooses the join by itself. The container's two fixtures (57 and 3 HSPs) give the digests its smoke test pins, with no option and with `--no-join`. Two small pairs against 0.1.3's binary on that card, seven runs each: with no option, `--no-join`, `--join`, merged blocks in 2 and in 8 windows, the join refused for its memory, and a check of the path without the join. The same files in every run. The 45 kernels of 0.1.3 are byte for byte the same in the default build's module.

Not measured: More than one card with this version. Close pairs other than human and chimpanzee. The speed on a card with less than 24 GB. A 4 GB card was used for the output only. The `join-matrix-native` build at this version: it compiles and its host tests pass. The container itself.

## [0.1.3] — 2026-11-25

Three exact speed-ups that are on by default, one that is asked for, and one correction. Every byte of the
output is the same as with 0.1.2. Each speed-up is for a kind of run: one whose batches bring back many
HSPs, which is what close genomes do (the settle thread, and `--diagonal-runs` for those who ask); one
started where the driver cannot keep its compiled kernels (a container without a writable home), or one
that reads 2bit; and one whose reference has a bin of more than eight windows (a chromosome, or packed
scaffolds, over 536.9 Mbp). hg38 × mm39 from FASTA with the driver's cache on one A100 is none of them and
takes the 322 s it took. A worker has one more thread, and up to two batches' raw HSPs can wait for it.

**A pass's HSPs are sorted and deduplicated on a thread of their own** (`HSPZ_SETTLE_THREAD`, on unless
`0`). Since 0.1.1 a batch's sort and dedup ran under the next batch's score gate, which hides it where the
gate is the longer of the two. Between close genomes it is not: a batch over an aligned stretch brings back
one HSP per seed (hs1 against the chimpanzee: 233 million raw HSPs for 1.4 million kept in the first work
unit), its sort outlasts the gate and the card waits for the host. The batch loop now hands each batch's
chunks to the thread and goes on. The thread settles them in the order they were sent, one `MAX_HITS` chunk
at a time as before, so every interval's HSPs are the same sequence. A chunk of 262,144 HSPs or more is
sorted on the worker's threads: two HSPs that tie in either of the two orders are the same record, so any
sort gives the sequence the stable one gave, and whether an HSP is kept depends only on it and the input
element before it. When two batches are waiting for the thread the loop waits for it, as it did when it
sorted them itself. `--dump-raw` and `HSPZ_LEAN_BATCHES=0` keep the sort inside its batch.

hs1 × HLpanTro7 (the T2T chimpanzee), one A100 80GB, as a primate pair is run in production
(`--hspthresh 4500 -D`, 24 threads), the thread off and on interleaved on the same card, 12,991,981 HSPs and
the same bytes in every run:

| one card | thread off | 0.1.3 | |
| --- | ---: | ---: | --- |
| without `--time` | 479.2, 479.9 s | **456.8, 456.8 s** | −4.7% |
| with `--time` | 492.4 s | **468.6 s** | −4.8% |

The card's work is the same, 426 s in both; it is busy for 91.0% of the run instead of 86.5%. The sort and
dedup took 66.6 s on the batch loop and take 54.5 s on the thread, where 517 of the 118,833 chunks were
sorted on more than one thread. Peak RSS 22.3 → 22.5 GB.

hg38 × mm39, where 0.02% of the anchors become HSPs, is unchanged, as it should be: 322.3, 322.0 s with the thread off and 322.0, 321.9 s with it, on the same
card without `--time`, the frozen bytes in every run.

**`run --diagonal-runs`: a run of survivors on one diagonal is extended once** (new, off unless asked
for). Between close genomes every seed of an aligned stretch passes the score gate and extends to the same
HSP: hs1 against the chimpanzee makes 2.0 billion accepted records for the 13.0 million it keeps, each one
extended on the card, copied to the host, sorted and dropped as a copy. A survivor whose neighbour one base
back on its diagonal also survived in the same chunk, with a base between the two that scores above zero,
gives that neighbour's record: from the neighbour the right extension rises through that base and goes on
as this one's with every score and every maximum higher by the same amount, and this one's left extension
starts with that base and goes on as the neighbour's, so both end at the same bases with the same total.
With the option such a survivor is not extended. The survivor count enters every survivor in a table on the
card by its two positions, the emission asks the table for each survivor's neighbour and proves the answer
(the entry has to name a survivor of the chunk at exactly that pair of positions), and `find_hsps` skips the
ones it marked. No launch is added. The first survivor of a run has no neighbour and is always extended,
and the host's dedup dropped the others as copies of it, so the kept HSPs are the same sequence.

It is an option because it is for close genomes only. Between distant ones there is nothing to take: hg38 ×
mm39 with every chunk on this path was 0.5% slower, the two kernels doing more per launch for chunks that
bring back a thousand survivors. With the option a chunk takes the path when the chunk before it brought
back more than 4,096 survivors, which is what chunks over an aligned stretch do.

hs1 × HLpanTro7, one A100 80GB, `--hspthresh 4500 -D`, 24 threads, with and without the option interleaved
on the same card, 12,991,981 HSPs and the same bytes in every run:

| one card | without | `--diagonal-runs` | |
| --- | ---: | ---: | --- |
| without `--time` | 454.2, 454.8 s | **445.0, 445.4 s** | −2.0% |
| accepted records made | 1,999,075,513 | 537,600,513 | |

The card is busy 6.9 s less (`find_hsps` 14.8 → 7.1 s, most of what is left being its 130,564 launches)
and the copies of accepted records take 1.4 s instead of 3.2 s; the sort and dedup thread has 15.5 s of
work instead of 54.1 s. Without the option a run is what it was: 454.6 s on that pair in the same
session, and hg38 × mm39 320.7 s against 320.9 s before.

What the option changes besides the time: `#raw HSPs`, and the raw column of the unit ledger, count the
records made instead of every survivor's accepted extension, which follows how the hits fall into chunks;
`#HSPs` and the output do not change. `HSPZ_DIAGONAL_RUNS` decides over the option: `auto` is the option,
`1` takes the path for every chunk, `0` for none, and `check` takes it for every chunk, extends each chunk
both ways, compares what the host would keep of the two and reports `diagonal runs check: … chunks whose
kept HSPs differ` (a whole hs1 × chimpanzee run: 130,564 chunks, 2.03 billion survivors, 1.66 of 2.00
billion accepted records not made, no chunk differs). The table takes 8 to 32 MiB of device memory per
worker, and a worker that cannot get it extends every survivor and says so. `--dump-raw`, `--hit-stats` and
`--paired` extend every survivor.

**The kernels are loaded once per worker.** Every engine loaded the compiled kernels again, so a run paid
for them once per reference visit and `run --paired` once per batch. Where the driver keeps its compiled
code that is 3 to 12 ms. Where it cannot, in a container without a writable home (`apptainer exec
--no-home`, unless `CUDA_CACHE_PATH` names a writable directory), it is about a second with the card idle:
six of them in a run on a human-sized reference. A worker now loads them once after its context and each
engine takes a handle. `--time` shows one `module load / JIT` call per worker.

**2bit input is read by hspZ itself, on the run's threads.** The file is read whole by positional reads on
up to 16 threads and decoded by a table of four bases per packed byte, in tasks of 4 Mbp; each task writes
its part of the N blocks and then lower-cases its part of the masked blocks, so the records are byte for
byte the ones 0.1.2 read (an N inside a masked run is `n`). The `twobit` crate it replaces read one packed
byte at a time on one thread and searched its list of sequences by name for every sequence, so its time
grew with the square of their number. Two things change beyond time: version 1 files (64-bit offsets, what
`faToTwoBit -long` writes) are read instead of refused, and a file that holds one name twice gives each
record its own bases (0.1.2 gave the first one's to both).

One A100 80GB, 24 threads, 0.1.3's first commit against this one, interleaved without `--time`, the same
bytes in every run of a pair. "No cache" is a run with `CUDA_CACHE_DISABLE=1`, which costs what a
container without a writable home costs:

| one card | before | now | |
| --- | ---: | ---: | --- |
| zebrafish × medaka, 2bit, no cache | 40.2, 40.5 s | **38.1, 38.1 s** | −5.5% |
| hg38 × mm39, 2bit, no cache | 326.0, 326.3 s | **320.6, 319.5 s** | −1.9% |
| two turtles, one in 76,388 scaffolds, 2bit, no cache | 229.2, 231.1 s | **212.4, 212.0 s** | −7.8% |
| hg38 × mm39, FASTA, no cache | 326.9, 326.6 s | **323.0, 322.8 s** | −1.2% |
| hg38 × mm39, FASTA, with the cache | 322.4, 322.3 s | 322.1, 323.3 s | unchanged |

hg38's 2bit is read in 0.25 s instead of 2.6 s (5.7 s inside the release container), the turtle's in
0.37 s instead of about 16 s. A reference visit follows the one before it after 0.6 s instead of 1.3 s:
not a second less, because the next engine's tables take a quarter of a second longer to upload when
nothing goes before them. With this reader 2bit is the faster input: from 2bit without a cache the pair
takes 320 s, from FASTA with one 322 s.

**The transition fold for reference bins of more than eight windows.** The bucket order written from the
seeds keeps a word per k-mer with its hits per window in four bits, which holds eight windows, and the fold
(0.1.1) asked for those words. A reference bin over 536.9 Mbp, nine or more of the 64 MiB windows, had
neither: its visits ran with plain seeds, a count and a scatter of their anchors, at 1.4 times their
neighbours' GPU time per hit. The folded table carries a row of window edges for every k-mer and its two kernels read
nothing else, for up to 32 windows, so the fold is now built for such a bin too. A
batch of it that comes back over `--max-hits` is sent again with its plain seeds and takes the count and
the scatter, as all of its batches did. No kernel changed. The rows take 1,024 MiB for 9 to 15 windows,
which is what eight take, and 2,048 MiB for 16 to 31, inside the fold's own memory rule.

Alligator × saltwater crocodile, half genomes (the third reference bin is 558.8 Mbp), one A100 80GB, 24
threads, interleaved without `--time`, the same bytes in every run:

| one card | before | now | |
| --- | ---: | ---: | --- |
| two sessions | 82.4, 82.5, 82.4, 82.8 s | **72.0, 71.9, 71.6, 71.8 s** | −13.0% |
| that bin's visit, GPU time | 37.0 s | 26.2 s | |

A bin of at most eight windows takes the path it took: the human and mouse references have none larger.

**Free host memory under a memory cgroup no longer counts the file cache as used** (a correction; no
output changes). The check that decides whether a run starts, prefetches the next reference bin and keeps
its packed query bins took the cgroup's limit less `memory.current`, and `memory.current` counts the page
cache: a container that had just read or downloaded its inputs showed them as used memory and could be
refused, or run without its prefetch, on a host with room. The charge is now `memory.current` less the
file lists of `memory.stat` (shared memory and tmpfs stay charged), at every level of the hierarchy, in
both cgroup versions, and the answer is never above the machine's `MemAvailable`. Under a 6 GiB limit with
a 2.5 GB file written and read inside it, a run's host budget is 5,426 MiB instead of 3,278 MiB.
`HSPZ_HOST_MEMORY_BYTES` still overrides the check.

Checked on the release's own tree and binary: 231 unit tests (five new since 0.1.2: the threaded dedup
against the serial one, the sort in both orders, the 2bit reader against the format's definition in both
byte orders and versions, a damaged 2bit file, the reader against the `twobit` crate; one more takes a
real assembly from the environment); clippy on five feature sets; the sieve identity suite on an A100 (93
arms, twelve new: the thread off on the fixture and on the satellite pair, and the fixture at 16 and 31
windows with the folded tables against the host's, every window's anchors against the scatter's, the
three counts, batches cut and sent again, and the fold released), every arm byte-identical; `run --paired`
cut into 1, 13 and 44 batches, the bytes of the build before these changes.
The release's own binary, built on the A100 node, gives the bytes of every earlier build on the fixture,
on the first work unit of hg38 × mm39, on zebrafish × medaka from 2bit without a cache (one kernel load;
39.7 s with `--time`) and on the alligator pair (70.4 s).
Not measured: more than one card; any card other than an A100; the container itself (the cache switch
stands in for it); a reference whose every bin is over eight windows.

## [0.1.2] — 2026-11-20

Three exact speed-ups, on by default, and four corrections that change no output. Every byte of the output
is the same as with 0.1.1. **Where the host has the room, a run now keeps all of its packed query bins to its
end** (hg38 × mm39: peak RSS 11.5 → 20.0 GB on one card); where it does not, it packs as before.

hg38 × mm39 on one A100 80GB, production defaults, the inputs of the 0.1.1 runs, old and new interleaved on
the same card, the same bytes in every run. "0.1.1" is this build with its three new switches off, which is
0.1.1's work (0.1.1 itself took 334.3 and 334.7 s in its own session):

| one card | 0.1.1 | 0.1.2 | |
| --- | ---: | ---: | --- |
| without `--time` | 334.6, 335.4 s | **323.8, 324.8 s** | −3.2% |
| with `--time` | 350.4 s | **333.9 s** | −4.7% |

Each change switched off, against all three on in the same session, without `--time`:

| switched off | without it | all three on | |
| --- | ---: | ---: | --- |
| query bins packed once (`HSPZ_QUERY_PACK_CACHE=0`) | 327.0, 327.1 s | 322.7, 322.3 s | +4.5 s |
| a folded batch counted by one kernel (`HSPZ_FOLD_COUNT=0`) | 326.5, 325.9 s | 322.3, 322.0 s | +4.1 s |
| small chunks finished on the host (`HSPZ_TAIL=0`) | 325.2, 324.8 s | 322.3, 322.0 s | +2.8 s |

Walls compare inside a session: with all three on a genome took 323.8 to 324.8 s in the first and 322.0 to
322.7 s in the other two, the node's other seven cards busy throughout.

Two and eight cards were not measured for this release: seven of the node's cards were in use. No other
species pair and no other GPU class was measured.

- **Small chunks are finished on the host.** After the extension a chunk's accepted HSPs were separated from
  the rejected ones on the device: a scan of the finished flags, a round trip for its block sums, the
  offsets, a compaction, and a copy of the result. A chunk of at most 4,096 survivors now skips all of it:
  the survivors' records (64 KiB at most) are copied as the extension left them and the host keeps those with
  a positive score, in their order. An accepted record holds its truncated score, which is at least the
  threshold, and a rejected one holds 0, so with `--hspthresh` of 2 or more these are exactly the accepted
  records; below that every chunk takes the device path. The extension itself is launched with one warp per
  survivor, up to its usual grid, instead of the whole grid. hg38 × mm39: 136,908 of 148,430 chunks; under
  `--time` the three kernels go from 2.43 to 0.22 s of GPU time and the stages around them from 13.7 to
  8.2 s. `HSPZ_TAIL=0` restores 0.1.1's path.
- **A folded batch is counted by one kernel.** A batch on the folded tables (0.1.1) was counted three times:
  the hits per seed, their scan, and the hits per run of four seeds and reference window, with a scan of
  their own. The fold's build now also records every k-mer's hits per window beside its table, one kernel
  sums them per run and window in the layout the anchor writer reads, and one scan of those sums gives each
  run its place and the batch its total. The scan saturates, so a batch past 2^32 hits is still seen as one
  to cut and is run on the plain tables like every batch of `--max-hits` hits or more. Unit 0 on an A100:
  215 → 124 ms of GPU for the counts; the whole genome 9.8 → 5.6 s. The anchors are the same, in the same
  places; `HSPZ_FOLD=check` now compares the recorded counts too. `HSPZ_FOLD_COUNT=0` restores the three
  kernels.
- **Query bins are packed once.** Every work unit packed its query bin again (both strands, the 2-bit
  planes), although a run visits the same few bins once per reference bin: 42 units and 6 bins for
  hg38 × mm39. The packed bins are now kept to the end of the run where the host budget has room for all of
  them beside everything else it counts, and packed as before where it does not. One card: packing 5.3 →
  0.8 s on the unit's own thread and 25.6 → 3.8 s on the threads that pack ahead; peak RSS 11.5 → 20.0 GB.
  `HSPZ_QUERY_PACK_CACHE=0` switches it off.
- **Corrections** (no output changes):
  - The fold was refused for a reference bin in which every k-mer needs a row of window edges (2^24 rows
    for 12 care bases, the one count the row index holds): it is built there now. hg38's bins need at most
    86% of the rows; a reference of uniform random sequence needs all of them from about 60 Mbp per window.
  - A run that has dropped the fold because a quarter of its batches came back cut no longer builds it for
    the next reference bin, where it would be built and dropped again (a card whose `--max-hits` is under the
    species pair's mean batch).
  - A chunk whose survivors are kept as bits no longer reserves the byte flags it does not write (a byte per
    hit of the largest chunk, device memory that nothing used).
  - `--time` no longer reports an empty `find_hits (none)` stage for chunks written from their seeds (0.4 s
    of a genome's reported time).
- **Checked.** The whole genome's digest in every run above; unit 0 at `--hspthresh 2400`; batches cut at
  `--max-hits` of 30 and 50 million with the fold on and off and with both seeders; `HSPZ_FOLD=check` on
  unit 0's 2.37 billion positions; the fixture's reference followed by 100 Mbp of random sequence, where
  every 12-mer needs a row, against 0.1.1's path. `assets/tests/sieve-identity.sh` has four more arms (81),
  and its control now keeps 0.1.1's batch tail and packing, so every arm compares the new paths as well.

## [0.1.1] — 2026-11-20

Two exact speed-ups, on by default: one seed per query position against a reference table that holds each
k-mer's transition variants, and a batch loop without per-batch allocations or idle host work. Every byte of
the output is the same as with 0.1.0. **On a card with the room, a reference bin's tables now take 8 to
10 GiB of device memory more** (for hg38; 13 times the position table), paid for with hit capacity the run
does not use; where that does not fit, the run is as before.

hg38 × mm39 on A100 80GB cards, production defaults, the inputs of the 0.1.0 runs, old and new interleaved on
the same cards, the same bytes in every run:

| cards | 0.1.0 | 0.1.1 | |
| ---: | ---: | ---: | --- |
| 1, without `--time` | 396.9, 397.8 s | **334.7, 334.3 s** | −15.8% |
| 1, with `--time` | 422.4, 422.2 s | **352.6, 352.6 s** | −16.5% |
| 2, with `--time` | 220.3, 220.2 s | **184.1, 184.4 s** | −16.4% |

| change | one card, without `--time` | two cards, with `--time` |
| --- | --- | --- |
| nothing allocated per batch | 397.4 → 381.8 s | 220.3 → 210.6 s |
| host work under queued kernels | 381.8 → 376.5 s | 210.7 → 208.8 s |
| one seed per query position (the transition fold) | 376.2 → 334.5 s | 208.5 → 184.2 s |

The rows join three sessions through builds measured in two of them each (376.0 to 376.9 s on one card
without `--time`, 208.5 to 208.9 s on two with it, for the build before the fold). Eight cards were not
measured for this release: six of the node's cards were in use. No other species pair and no other GPU
class was measured.

- **One seed per query position: the transition fold.** With transitions a query position has 13 seeds for
  12of19: its k-mer, and that k-mer with one care position changed by a transition. Those 13 are distinct
  k-mers and a reference position has one k-mer, so their 13 position lists are disjoint and together they
  are the position's hits, each once. A table in which every k-mer also holds its variants' positions gives
  them from one seed: a thirteenth of the seeds to count and look up, and slices thirteen times as long to
  read (41 consecutive hits per query position and reference window, where a seed had three).
  - **The table** is built on the device from the plain one, per reference bin: a k-mer's folded length, a
    scan, and one pass that copies each variant's positions window by window. 0.13 to 0.17 s and 8.3 to
    10.3 GiB for a bin of hg38, plus 35 ms for its window counts. It is a seed table like any other, so the
    count and the kernel that writes a batch's anchors in window order from its seeds run on it as they
    are; a batch's anchors are the same, in the same places (the pass lays a k-mer's variants in the order
    their seeds had).
  - **Four seeds per warp.** That kernel gave a warp 32 seeds. With 13 times the hits per seed a batch was
    then fewer warps than an A100 holds, and it was slower than before; with four it moves its bytes at the
    card's bandwidth (unit 0: 1,774 ms plain, 2,026 ms folded with 32 per warp, 1,313 ms with four).
  - **A batch that is cut stays plain.** A batch of `--max-hits` hits or more is cut into chunks at seeds of
    the plain order, and the output depends on where (the HSPs of a chunk are deduplicated together). Such a
    batch is not run folded: it comes back, its plain seeds are generated on the device, and it runs on the
    plain tables, which the engine keeps. hg38 × mm39 on an A100 has no such batch; with `--max-hits`
    lowered to 50 million 174 of unit 0's 3,249 batches are, and the bytes are those of a run without the
    fold (which they are not at the default, where nothing is cut).
  - **Memory.** The hit capacity a run is given fills the device budget and is several times `--max-hits`
    (1.31 billion hits against 332 million on an A100); only a batch that is cut can use the part above
    `--max-hits`. The fold is built when `--max-hits` still fits beside it, by the planner's own bytes per
    hit, and a gibibyte is free beyond that; it is dropped for the rest of a reference the first time a
    chunk needs the memory, and also when more than a quarter of the batches come back cut (from 16), where
    it would only cost. The plan, its bins and the layout do not depend on it. On an A100 the peak device
    memory of a one-card genome goes from 3.9 to 14.9 GiB.
  - **Where it is off:** `--notransition`, `--paired`, `--dump-raw`, `--hit-stats` and the census (they
    show or count plain seeds), seeds of more than 12 care bases, a reference bin of more than eight
    windows or with more than 330 million indexed positions, `HSPZ_HITS_BUCKETED=0`, and a card without the
    room (`--time` prints which). `HSPZ_FOLD=0` switches it off; `=check` compares every table the device
    built with one built on the host, k-mer by k-mer (on an A100 it passed on all 2.37 billion positions of
    unit 0). The seed count a run reports is the plain one.
  - **Measured.** Unit 0 on an A100: `find_num_hits` 285 → 56 ms, the seed counts 316 → 108 ms, the writer
    1,774 → 1,313 ms, GPU time 7.10 → 6.15 s, wall without `--time` 10.16 → 9.24 s. The whole genome
    376.2 → 334.5 s on one card (400.0 → 352.5 s with `--time`) and 208.5 → 184.2 s on two. At
    `--hspthresh 2400` unit 0's GPU time goes 7.39 → 6.42 s, the same bytes.
- **Nothing is allocated per batch.** Between its kernels every batch allocated and freed nine small device
  buffers: the block sums and the offsets of the hit-count scan, of the survivor count and of the scan of
  finished extensions, the sums of the bucket scan, a statistics word that only a diagnostic build reads, and
  the reduced output. Three of them were zeroed, each small upload was waited for, and the driver was asked
  for the device's free memory once per chunk, for a peak that can only move when something is allocated. A
  whole genome is 149,177 batches. The buffers belong to the engine now and grow like every other one; none
  needs zeroing, because every element a kernel reads is written first; an upload is queued and not waited
  for; the memory is sampled only after an allocation. Unit 0 on an A100, without `--time`: 10.50 → 10.19 s
  (−3.0%); the whole genome 397.4 → 381.8 s on one card, 220.3 → 210.6 s on two with `--time`.
- **The host's work between two batches is done while kernels run.** What remained between two batches was
  host work with the card idle: taking the next seed batch and starting its upload, and sorting and
  deduplicating the HSPs of the batch just finished. The engine now offers the run loop two moments inside a
  batch at which kernels are queued and nothing is waited for: after the seed counts and their scan, and
  after the first chunk's score gate and survivor count. The next upload is issued in the first; the previous
  batch's HSPs are sorted and deduplicated in the second, chunk by chunk with the function and the input of
  before. Whatever a batch does not reach is done after it, so nothing depends on a moment being offered.
  Unit 0: 10.30 → 10.17 s (−1.2%); the whole genome 381.8 → 376.5 s on one card, 210.7 → 208.8 s on two
  (with more than one worker the seeds are generated on the device and only the sort moves).
  `HSPZ_LEAN_BATCHES=0` restores the order of 0.1.0; `--dump-raw` keeps the sort inside its batch.
- **`--time` costs a one-card genome 6%, not the 3% the 0.1.0 notes give**: 422 s with it and 397 s without,
  on the same build. Its events are host work between kernels, so its between-stage gaps overstate what a
  run without it waits. The times of earlier releases in this file are with `--time` and stay comparable
  with each other. `HSPZ_HOST_TRACE=1` prints one line at the end of a run without it: the time the host
  spent inside the batch calls, and how much of that it waited for the card, worked while kernels were
  queued, or worked with nothing queued (0.37 s of unit 0's 7.45 s: 113 µs per batch are left there).

## [0.1.0] — 2026-11-19

Exact speed-ups, all on by default. A whole genome takes an eighth of the time and every byte of the output
is the same as with 0.0.6, which is why this is a minor release and not a patch: run times, GPU-hour budgets and
schedules planned on 0.0.x numbers no longer hold.

hg38 × mm39 on A100 80GB cards, production defaults, the inputs of the 0.0.5 runs, every output byte-identical
to that run's (3,864 files, 865,049,792 bytes, 15,917,736 HSPs):

| cards | 0.0.5 | 0.1.0 | |
| ---: | ---: | ---: | --- |
| 1 | 3,491.8 s | **417–423 s** | 8.3× |
| 8 | 576.9 s | **69.0 s** | 8.4× |

Change by change (the last eight rows against the build before them on the same card):

| change | one card | eight cards |
| --- | --- | --- |
| the score-gate sieve and its bucket pass | 3,492 → 773 s | 577 → 137 s |
| one worker per card | | 137 → 126 s |
| host side: seeds produced ahead, query packs ahead, inputs read together | 775 → 712 s, 765 → 703 s | 125 → 119 s |
| `find_hits` by runs of 32 seeds per warp | 711 → 656 s, 703 → 648 s | 120 → 112 s |
| the sieve's bound carried on for sides that have not decided | 656 → 588 s, 649 → 581 s | 111 → 100 s |
| start-up: the seed table built by partitions, the devices opened once | 588 → 583 s, 581 → 576 s | 100 → 91 s |
| the bucket pass without its loop of votes | 581 → 560 s, 575 → 555 s | 92.7 → 89.8 s |
| a batch's survivors taken in bucket order | 560 → 531 s, 554 → 525 s | 88.6 → 85.7 s |
| the sieve's bound without the query's mask plane | 531 → 503 s, 527 → 496 s | 86.5 → 80.9 s |
| a batch's anchors written in bucket order from its seeds | 501 → 423 s, 497 → 417 s | 81.1 → 69.0 s |

The same build takes 417 to 423 s on two cards of one node, so a difference of 1% between two runs is not a
result, and the eight-card control of the bucket-pass row (92.7 s) was taken hours after the 91 s of the row
above it, on a node whose host-side phases had drifted by about a second. Two, four and six cards were measured
only before the last eight changes: 380.0, 218.1 and 149.4 s
(1,771.8, 942.9 and 648.0 s with 0.0.5). All times are with `--time`, which itself costs about 3%. Other species
pairs and other GPU classes were not measured for this release, except where a bullet says so.

- **The score-gate sieve: the score gate of hg38 × mm39 on one A100 from 3,109 s to 215 s.** The gate was 89% of a
  whole-genome run. It scores every seed hit exactly, one hit per warp, and rejects all but about 0.01% of them.
  Now each lane first bounds the score of *its own* hit from 2-bit packed bases, and the warp scores exactly only
  the hits whose bound reaches the threshold or could not be certified: about 0.04% of them between human and
  mouse. A hit is rejected only when an upper bound on its score is below the threshold, so the keep decisions,
  the HSP set and the files do not change.
  - **How it works.** The reference and both query strands are packed on the device into two bit planes; a
    base that is not an uppercase A, C, G or T is packed as a fill base (C in the reference, G in the query).
    For its own hit a lane reads six reference and seven query words, aligns them on the hit's diagonal, and
    walks 64 bases to the right and 96 to the left in blocks of eight: two population counts per block give the
    matches and transitions, and three class scores taken from the substitution matrix (match, transition,
    transversion; 100, −31, −114 by default) turn them into an upper bound on the X-drop extension. A class
    score is the largest real score of any pair of symbols packed into that class, fill bases included, so the
    bound is never below the real score. A side is certified once its bound has dropped by X-drop; if both
    sides are certified and their bounds sum below the threshold, the hit is rejected without being scored.
    That first window is one branch-free block for 32 hits; exact scoring costs about 229 instructions per hit.
  - **No mask plane for the query.** The bound first read a third query plane marking the bases outside ACGT
    and stopped its walk at the first of them, as the exact extension does. Packing those bases as G makes
    them one more pair of codes under the class scores, exactly as such reference bases already were: a third
    of the first window's loads, the tests for the marked base and a bit reversal of the left words go away,
    and the plane is not built. The bound is looser there, so the exact scorer sees 0.037% of the hits of unit
    0 instead of 0.023%, and the gate still takes 4.29 s instead of 4.85 s (4.58 against 5.14 s at
    `--hspthresh 2400`); the whole genome goes from 531 to 503 s and from 527 to 496 s on two cards, and from
    86.5 to 80.9 s on eight. `HSPZ_GATE_SIEVE_MASK=1` restores the plane, and `HSPZ_GATE_SIEVE=gather` and
    `auto` keep it.
  - **A side that has not decided is carried on.** Inside 64 and 96 bases a side often has neither met a
    marked base nor dropped by X-drop; it used to abstain, and the hit went to the exact scorer: 1.4% of the
    hits between human and mouse, each costing as much as bounding about 29 hits, so they were 29% of the
    gate. Such a side now keeps walking, 32 bases at a time, up to 128 to the right and 160 to the left, for as
    long as the hit is undecided (once the two bounds reach the threshold it goes to the exact scorer whatever
    follows). The proof does not use the window's length. Each lane carries its own side and loads only its own
    words, so the lanes that are done wait instead of working. On unit 0 of hg38 × mm39 the exact scorer sees
    0.023% of the hits instead of 1.42% and the gate takes 4.87 s instead of 6.21 s; the whole genome goes from
    656 to 588 s. `HSPZ_SIEVE_WORDS=2,3` restores the first window alone.
  - **The bucket pass is sized for the packed bases.** The reference-locality pass in front of the gate (0.0.4)
    sorts a batch's hits into reference windows that fit the L2. The sieve reads a quarter of a byte per base,
    so its windows are four times longer in bases (64 Mbp on an A100 or an L4), the pass needs fewer buckets, and
    an A100, which could not use the pass at its batch size before, now does: in L2 the sieve itself is 2.4×
    faster. With the sieve on, the pass runs whenever such a window fits half of the L2, without the timed trial
    of 0.0.4; a batch the sieve does not gate skips it. `HSPZ_REF_BUCKETS=0` turns the pass off and `auto` runs
    the trial.
  - **When it switches itself off.** The class scores are derived from the matrix in use, and the sieve runs
    only if a match scores at least 0, a transition and a transversion at most 0, and a random pair drifts
    downward. So it is off, and `--time` prints the reason, with `--ambiguous n` or `iupac` and with matrices
    that do not meet those conditions. IUPAC codes in either sequence only loosen the bound (the transversion
    class becomes −100). With the mask plane (`HSPZ_GATE_SIEVE_MASK=1`, `gather`, `auto`) a marked query base
    must also end an extension, so there the sieve is off with `--xdrop` at 1000 or above under default
    scoring and with IUPAC codes other than N in the query.
  - **Measured.** With the sieve and its bucket pass alone the one-card run took 772.9 s (2, 4, 6 and 8 cards:
    380.0, 218.1, 149.4 and 136.9 s); in the same session and on the same node the default build of 0.0.6 took
    3,546.6 s. At `--hspthresh 2400`, the make_lastz_chains setting, one card took 933.8 s before the plane-sized
    bucket pass against 3,524.1 s, with the same 29,001,375 HSPs.

    Unit 0 of that pair (125.6 billion hits) in reversed pairs, each arm byte-identical to the digest recorded
    for the unit:

    | GPU | setting | score gate | wall |
    | --- | --- | --- | --- |
    | A100 80GB | production defaults | 63.9 → 6.2 s, plus a 3.0 s bucket pass | 78.0 → 21.3 s (3.7×) |
    | A100 80GB | bucket pass off | 63.9 → 12.8 s (5.0×) | 78.0 → 24.5 s (3.2×) |
    | L4 | bucket pass under the 0.0.4 trial, 16 Mbp windows | 120.0 → 19.1 s (6.3×) | 157.5 → 56.5 s (2.8×) |

    On the L4 the plane-sized pass without the trial takes the unit's GPU time from 43.6 s to 37.5 s more (the
    node's CPUs were shared that day, so its wall times are not quoted).
  - **Runtime switch.** `HSPZ_SIEVE_WORDS=R,L` sets how many 32-base words a side may be carried to (2 to 4 on
    the right, 3 to 5 on the left; unset is `4,5`). `HSPZ_GATE_SIEVE=0` scores every hit exactly, as 0.0.6 did. `HSPZ_GATE_SIEVE=gather`
    loads the bound's reference words through shared memory instead of once per lane; that is faster where
    memory bandwidth binds (L4 with its bucket pass off: 30.5 s against 41.0 s) and slower on an A100 (19.0 s
    against 16.0 s), so per-lane loads are the default. `auto` gathers only when the bucket pass is off.
  - **Costs.** Device memory grows by a quarter of a byte per reference base and half a byte per query base
    (three quarters with the mask plane; under 0.5 GB for 500 Mbp bins). The first run on a machine compiles a larger kernel module (2.6 s against
    0.8 s on an L4, then cached).
  - **Guard.** Where the bound rejects little, such as long unmasked satellite arrays, a hit would pay the
    bound on top of exact scoring, and the bound's own time per hit is about 20% of exact scoring on an A100
    and 11–25% on an L4. So every 32nd score-gate launch counts the hits the bound passed, and when that is
    more than half of them the launches up to the next count run the exact gate alone. On two diverged copies
    of one tandem array, where the bound passes every hit, the score gate takes +8% with the guard and +33%
    without it (RX 6500 XT); the output is the same either way. Every query starts with a count, and a count
    too small to decide (under 65,536 hits) ends the exact-only stretch instead of extending it.
    `HSPZ_GATE_SIEVE_GUARD=<n>` sets the interval and `0` removes the guard; a run where the guard acted
    prints a `#sieve guard:` line.
  - **Verified.** A property test over 12 million random hits (soft-masked runs, N runs, record separators,
    IUPAC codes, both sequence ends, five X-drops, two matrices), each walked at three window lengths and four
    thresholds, finds no certified bound below the exact score, no kept hit rejected and no rejection taken
    back by a longer window, and catches three deliberately low bounds; it runs with and without the mask
    plane. `assets/tests/sieve-identity.sh` runs 62
    option sets with and without the sieve on an RX 6500 XT through ZLUDA: byte-identical every time, and with
    `HSPZ_GATE_SIEVE_CHECK=1` the host recomputes every hit of each run (192,899,566 on the chr20 pair), the lane's decision and the
    exact gate, and finds no disagreement with the device. The plain gate kernels behind `HSPZ_GATE_SIEVE=0`
    keep the machine code of 0.0.6.
- **`find_hits` by runs of 32 seeds per warp: 135 s → 73 s of GPU on that genome.** Hit expansion gave every
  seed a warp (or a thread, below 8 hits per seed). At 22 hits per seed most of a warp's time was the chain of
  loads it pays once per seed, not the hits. Now a warp owns 32 consecutive seeds: each lane loads its own
  seed, the hit prefixes say how many of the run's hits come before each seed, and the lanes are spread over
  the run's hits, each finding the seed that holds its hit with five shuffles. The anchors are the same words
  in the same places, so nothing after this step changes.
  - `find_num_hits` keeps each seed's first position index beside its count, so the expansion does not fetch
    the same random line of the index table a second time.
  - Four rounds of 32 positions are requested before any anchor is stored. With one round at a time a warp
    had a single load in flight and the card waited on it: unit 0 on an A100 took 2,900 ms with a warp per
    seed, 2,042 ms with runs of 32 seeds and one round, 1,515 ms with four.
  - `HSPZ_FIND_HITS_GROUPS=0` restores the earlier kernels; `=check` runs both on every chunk and compares
    every anchor on the host. On an A100 that check passed on all 125,607,610,143 anchors of unit 0.
    `--paired` keeps its own kernel.
- **The bucket pass without its loop of votes: 147 s → 127 s of GPU on that genome.** The pass sorts a batch's
  hits by reference window in two kernels, a count and a scatter, and both learned which lanes of a warp share
  a window by taking one vote per window: seven trips of a loop that every lane walked. One `match` instruction
  now gives each lane the lanes that hold its window; the first of them stores the window's count for the warp,
  and a lane's rank is the number of those lanes before it. The two buffers are the same words in the same
  places. Unit 0 on an A100: count 1,048 → 782 ms, scatter 1,947 → 1,824 ms; what is left is the memory the
  two kernels move, which is now close to what the card gives. `HSPZ_BUCKET_VOTES=loop` restores the earlier
  kernels, and `HSPZ_BUCKET_ORDER_CHECK=<n>` proves the permutation on the device for the first n batches (on
  an A100 it passed on the first 100 batches of unit 0, and `sieve-identity.sh` runs it on every batch with 1,
  4, 8, 16 and 31 windows).
- **A batch's anchors are written in bucket order from its seeds: 80 s less per genome on one card.** With the
  bucket pass a batch's hits were expanded in seed order, counted per reference window and scattered into
  window order: 32 bytes moved per hit after its position had been read, and on unit 0 as much GPU time as
  nine tenths of the gate. But a k-mer's positions ascend, so its hits of one window are one slice of the
  position table, and how many each window gets is a property of the k-mer, known before any hit is read.
  - **Two small tables per reference bin**, built on the device in 3 ms: each k-mer's hits per window in four
    bits (4 bytes per k-mer, the size of the index table: 64 MiB for 12of19), and a row of window edges for
    the k-mers with more than 14 hits in a window (about 300,000 of 16.8 million on a bin of hg38, 9 MiB).
  - **A pass over the seeds** sums those counts per run of 32 seeds, and a scan gives every run its place in
    every window. The expansion then writes each anchor once, where it belongs: it takes a run's hits window
    by window, numbers them, and lane `l` of a round takes hit `round + l`, so one store writes 32 consecutive
    anchors. No hit is written in seed order, nothing is counted from anchors and nothing is scattered.
  - **What it took to get there.** A first form read a row of every k-mer's window edges (512 MiB) per seed
    and gained 2%: one random read of a table far larger than the L2 costs three times a lookup in the index
    table, whoever does it. A second form stored a few anchors per seed and window at a time and lost 100 ms
    of unit 0 per window to stores that covered parts of 32-byte sectors.
  - **Measured.** Unit 0 on an A100: expansion and bucketing 4,099 → 2,487 ms, GPU time 8.70 → 7.10 s, wall
    12.3 → 10.7 s; the whole genome 501 → 423 s and 497 → 417 s on two cards, 81.1 → 69.0 s on eight, the
    same bytes. The order of anchors inside a window differs from before, which the change above made free.
  - **Where it applies.** Wherever a batch's survivors are taken in bucket order, the reference bin has at
    most eight windows and the seed at most 12 care bases (with 14of22 the counts would be a gibibyte, far
    past the L2, and that case is not measured); `--paired`, `HSPZ_FIND_HITS_GROUPS=0`, `--dump-raw`, the
    census and the checks keep the count and the scatter, and so does a bin whose rows of edges would take
    more than a quarter of a byte per base (`--time` says so). `HSPZ_HITS_BUCKETED=0` restores the earlier path; `=check` runs both on
    every batch and compares each window's anchors on the host (on an A100 it passed on the first 1.2 billion
    hits of unit 0, and `sieve-identity.sh` runs it on every batch with two, four and eight windows).
- **A batch's survivors are taken in bucket order: 29 s less per genome on one card.** The bucket pass sorts a
  batch's hits by reference window for the gate. It also wrote every hit's place in the unsorted batch, the
  survivors were mapped back through it and sorted, and the extension read the unsorted anchors: the order
  of before the pass, kept because it had been the order. Nothing in the output depends on it. Each
  survivor is extended on its own, and the host sorts a batch's HSPs with a comparison over all four fields of
  a segment, so two segments it calls equal are the same bytes whatever order they arrived in. Now the
  scatter writes the sorted anchors alone (16 bytes moved per hit instead of 20), the survivors are the sorted
  slots of the kept bits, the extension reads the sorted anchors, and nothing is sorted. Unit 0 on an A100:
  scatter 1,826 → 1,412 ms, the survivor sort 145 → 0 ms, GPU time 9.88 → 9.34 s; the whole genome 560 → 531 s
  and 554 → 525 s, eight cards 88.6 → 85.7 s. `HSPZ_SURVIVOR_ORDER=raw` restores the earlier path, and
  `--dump-raw`, the census and `HSPZ_BUCKET_ORDER_CHECK`, which show an order, keep it.
- **Start-up: the seed table of a reference bin in a second instead of eight; the devices opened once.**
  With eight cards a run was start-up plus its slowest worker: each worker built its first seed table in 7 to
  9 s while seven others did the same, and the devices were opened twice (probed one after another for free
  memory, released, then built again by each worker).
  - **Seed table.** The builder made three random memory accesses per reference position. Now every position
    is first written, with the low bits of its k-mer, into the stream of its partition (the k-mer's four
    leading care bases), and each partition is sorted on its own, where its count table and its part of the
    position table stay in cache: 0.8–1.1 s per worker with eight builds at once, byte-identical tables. The
    pairs are 8 bytes per position; a bin's pairs are held at once where the host budget has room for them
    and in rounds of at most max(512 MiB, the old builder's count tables) otherwise (`--time` prints which).
    `HSPZ_SEED_TABLE=two-pass` restores the earlier builder and `=rounds` keeps the pairs bounded.
  - **Devices.** The contexts of all cards are created at the same time and held to the end of the run, so a
    worker only takes a reference to its card's context.
  - On one card the first table is 0.5 s instead of 4.3 s and the run is about 1% shorter; peak resident
    memory falls from 13.0 to 11.7 GB (42.2 to 38.3 GB at eight cards).
- **Host side: seeds produced ahead, query packs ahead, inputs read together.** With the gate five times
  faster, a one-card run spent a fifth of its time outside the GPU.
  - **Seeds.** One seed batch used to be generated per loop iteration, with a thread spawned per core for
    every batch, and joined one batch before it was needed: a fill that outlasted that batch's GPU work stalled
    the card. Producers now run ahead of the GPU and write each batch in place, sliding one window over the
    query instead of decoding 19 bases at every position (17.4 → 2.8 ms per batch per thread). A run that is
    not pinned to a few cores gains most: unit 0 on a 128-core node took 40.8 s before and 19.4 s after.
    `HSPZ_SEED_PRODUCERS=0` restores the earlier shape. With more than one worker the device seeder remains
    the default.
  - **Query packs.** The next work unit's query bin is packed on a thread while the current unit runs, if the
    host budget has room for one more packed bin per worker (about 2 GB at 500 Mbp); `HSPZ_QUERY_PACK_AHEAD=0`
    packs each bin when its unit starts.
  - **Inputs.** The reference and the query are read at the same time.
- **One worker per card when there are more cards than reference bins.** A run started at most one worker per
  reference bin, so the eighth A100 idled on hg38's seven bins. Under the unit partition a run now starts up to
  one worker per work unit (`HSPZ_WORKER_CAP=units`, the default; `bins` restores the old limit). Each extra
  worker on a bin builds its own copy of the bin.
- **Survivor flags are bits.** With the sieve on, the gate writes one keep bit per hit instead of one byte, and
  the survivor count and emit kernels read 32 hits per word: 52.7 s → 3.6 s over the whole-genome run above.
- **`--xdrop` above 214,748,364 is refused.** The record separator scores `-10 × xdrop`; past that value the
  product wrapped, a separator scored near zero and an extension could run across records.

## [0.0.6] — 2026-11-04

- **`run --paired`: record *i* of `-r` against record *i* of `-q` only.** It is built for make_lastz_chains'
  GPU chain-gap filling. There every gap is one small, independent (target region, query region) pair, and
  an all-vs-all over unmasked gap regions is dominated by hits between unrelated gaps. On 305 hg38 chr21 ×
  mm39 chr16 gaps, an all-vs-all run gives 70,809 HSPs against 7,979 in paired mode. `OUT/paired.segments`
  holds, for every pair, exactly the bytes a standalone `run -S plus` of its two records writes, in pair
  order (see *Outputs*). Requires `-S plus` and `--step 1`; each query record must be one seed chunk and one
  LASTZ interval.
  - **How it works.** Pairs are packed in order, and two new kernels limit each seed's bucket walk to its
    own pair's reference range. That is one contiguous slice, because positions ascend within a bucket.
    The default kernels and the warp path are unchanged, and output from every other mode is
    byte-identical to 0.0.5.
  - **Matching a standalone run.** Two quirks of a run with a single record pair are reproduced for every
    record: a table never indexes its first base, and a query exactly one seed long seeds nothing.
  - **Calls over `--max-hits`.** A call that holds several pairs and goes over `--max-hits` stops before
    `find_hits` and is re-issued one pair per call. Deduplication runs per `MAX_HITS` sub-chunk, so this is
    what keeps each pair identical to its standalone run.
  - **Verified on an RX 6500 XT through ZLUDA and on an NVIDIA L4.** The checks were 300 real chr21 ×
    chr16 gaps (150 per strand) plus empty, short, one-seed and low-complexity pairs:
    - **Paired against standalone:** byte-identical with default flags, several batches, small `-C`,
      re-issued calls at a small `--max-hits`, and the forced bucket pass (`assets/tests/paired-identity.sh`).
    - **Default path:** 16 runs byte-identical to the 0.0.5 binary.
    - **Unit tests:** 202 pass.
  - **Speed.** All 8,676 chr21 × chr16 gap pairs take 1.8 s wall on the L4 (4.1 s on the RX 6500 XT),
    against 80 s for per-pair LASTZ seeding (`--writesegments`) on one CPU core and 8.1 s on 16. The HSPs
    match LASTZ's own: 12,223 of LASTZ's 12,224 segments have identical coordinates.
  - **Caveat.** Unmasked low-complexity pairs cost O(L²) hits, because every hit is extended; `--time`
    lists the calls with the most hits.

## [0.0.5] — 2026-10-27

Two exact speed-ups, both on by default, both measured on NVIDIA A100 80GB PCIe GPUs. Every arm produced
byte-identical output to 0.0.4 at the same plan and cap; other GPU classes were not re-measured.

- **`find_hits` takes the warp kernel from 8 hits per seed (was 16).** The launch cutoff between one thread and
  one warp per seed now sits where the two kernels break even on an A100: below about 8 hits per seed the
  thread kernel is faster (hg38 chr21 × mm39, 2.3 hits/seed: the warp kernel costs +174% `find_hits` time;
  chr13, 6.6: +19%), above it the warp kernel is (chr7, 9.4: −16%; chr1, 12.9: −35%). The old cutoff also sent
  skewed launches, whose mean sits under 16 while most hits live in a few long seeds, to the thread kernel,
  which then kept 12% of its lanes busy against the warp kernel's 40%: an Ascaphus truei reference bin of
  small scaffolds against an axolotl chromosome (mean 14.5 hits/seed, median 8, max 88,589) runs 221 → 139 s
  (**−37%**, `find_hits` −82%), and Ascaphus × axolotl at 50% on two A100s 2,156 → 1,977 s (**−8.3%**). The
  whole Ascaphus × axolotl genome is projected at about −26% on one or two GPUs from its measured units (not
  run). `HSPZ_FIND_HITS_WARP_MIN_DENSITY` overrides the cutoff for controlled measurements.
- **Cost-weighted multi-GPU partition.** With `--gpus W ≥ 2` on matching devices, each work unit is weighted by
  reference bin bp × query bin bp; whole bins go out within each worker's share, then one stream of query
  slices is cut so the busiest worker carries as little as possible, still with at most one extra reference
  build per extra worker. The cost split replaces the 0.0.4 count quotas only when it models at least 3%
  lighter, so balanced plans keep their schedule. On two A100 80GB: xenTro9 × an axolotl query of 4
  chromosomes and 4 scaffolds (3×8 units) 1,469 → 1,107 s (**−24.7%**; under count quotas one GPU sat idle
  after 725 s), HLmyoMyo6 × HLmyoDau2 at 50% 482 → 400 s (**−17.1%**), and danRer11 × oryLat2 (3×2) keeps the
  count split. Replayed over 34 measured species pairs (not measured at these counts), total wall is −4.0% on
  2 GPUs with no run slower, −0.9% on 4 and −7.1% on 6; on 8 GPUs one run (Ascaphus × axolotl) replays +3.7%.
  `HSPZ_UNIT_COST=count` restores the 0.0.4 schedule exactly; `HSPZ_UNIT_COST=hits:PATH` weighs units by a
  `hspZ hits-estimate` table of the same plan instead (1% margin). A `note: unit cost …` line reports both
  modelled splits and the choice.
- **Opt-in: more GPUs than reference bins, `HSPZ_WORKER_CAP=units`.** hspZ starts at most one worker per
  reference bin, so at the default `-B 500 Mbp` GPUs beyond about reference size / 500 Mbp sit idle (3 for a
  bird, fish, snake or frog reference). `HSPZ_WORKER_CAP=units` allows up to one worker per work unit under the
  unit partition: several GPUs then share a reference bin, each running its own slice of the bin's query units and
  building its own copy of the bin. On two A100s, one 446 Mbp reference bin × eight axolotl query bins ran in
  268 s instead of 515 s on one GPU (**−48%**, output identical). A replay of the 34 measured species pairs puts the
  total at −5% / −19% / −30% on 4 / 6 / 8 GPUs for about 13% more GPU-hours at 8, but 4–8 GPUs were not
  measured, so the default stays one worker per bin (`HSPZ_WORKER_CAP=bins`, stated in `--gpus` help).
  Whole-bin ownership ignores the setting with a note.

## [0.0.4] — 2026-09-28

Exact speed-ups for the GPU pass, a work-unit scheduler for multi-GPU runs, and a
new way to run one reference against many queries. Every arm of every measurement
below produced byte-identical output to 0.0.3 at the same plan and cap, on every
device tested (NVIDIA L4, RTX 4090, Tesla T4, AMD via ZLUDA); `run --index` without
`-r` ran on the L4, RTX 4090 and ZLUDA, not yet on a T4.

- **One reference, many queries: `--query-list`.** `hspZ run --reference ref.fa --query-list queries.txt
  --output OUT` runs every listed query FASTA in one process: each reference bin is built and uploaded
  once for the whole list instead of once per query, while every query keeps its own plan, cap, seed
  batches, dedup scopes and `-D` history, so its output under `OUT/000001/`, `OUT/000002/`, … is
  byte-identical to its standalone run. `-Z` writes one archive per job; `OUT/queries.tsv` maps job →
  path, size, sha256, blocks, units, HSPs, completion. With `--gpus W ≥ 2` the whole batch's work units
  are spread over the workers by the same count partition a single query uses, and the receiver reorders
  each job's results, so the per-job output is unchanged. Measured against hg38 with 100 queries of 5 Mbp:
  on one L4, 10,400–11,600 s as separate runs versus 1,890–1,900 s batched (**−82%**); on two RTX 4090s,
  497/482 s at `--gpus 1` versus 255/255 s at `--gpus 2` (**−48%**, workers balanced to 1.2%, all 100 jobs
  identical), and −49% on two T4s. Both arms of each comparison ran the same pinned settings (device
  seeder; bucketing on for the L4, off for the RTX 4090s; partition forced at `--gpus 2`), not the
  `--gpus 1` defaults. Three 5 Mbp queries are −62%; whole-chromosome queries (61–121 Mbp) −2.6%;
  whole-genome queries are expected to gain under 1% (not measured in batch mode). All jobs must plan to identical reference bins; `-B 0`,
  `--kegalign-bins` and `--from-manifest` are rejected in batch mode; a failing job aborts the batch
  (partial outputs may remain); dumps become per-job siblings (`out.manifest.000001`). Bin-major order
  delays the first result, so amortized time per query is not request latency.
- **On-disk reference index: `hspZ index` and `run --index DIR`.** `hspZ index --reference hg38.fa --index DIR`
  builds every reference bin's seed tables and encoded bases once and writes them as raw arrays with a text
  manifest, published atomically. A later `hspZ run … --index DIR` loads them instead of rebuilding, inside the
  same prefetch, and the output is byte-identical. The run proves the index matches: before any upload the
  resolved plan must have exactly the index's bins and every array must match its recorded length and checksum,
  and a reference given with `-r` must hash to the recorded value (a same-size edit is caught) before any output
  is written (see the next entry). Measured on an L4 with
  hg38 and 5 Mbp queries run as separate processes: three queries 333 → 87 s (**−74%**) and 100 queries
  10,883/10,789 → 2,683/2,678 s (**−75%**), after a one-off index build of 119–123 s producing 8.93 GB.
  Measured with bucketing pinned on, the device seeder and the index on local NVMe with a warm page cache.
  Loading the seven hg38 bins costs ~12.6 s per run; on an L4 all but the first load (~1.7 s) hide behind the
  GPU, each of those runs also re-read and re-hashed the reference before planning (~4.7 s), and on faster GPUs
  a small query's loads set the pace. `-B 0` is rejected on both
  commands; put the index on local storage (a load above 10 s warns).
- **`run --index` without `-r`.** With `--index`, `-r` is optional: the run plans from the record names and
  lengths in the index `MANIFEST` instead of parsing the reference first. With `-r` the FASTA is verified against
  the index in the background and no output is written until it matches (a mismatch exits non-zero with no output
  files); without `-r` the index is trusted (its arrays are still checksum-verified as bins load). Measured on an
  L4 with separate 5 Mbp runs against an hg38 index at production defaults, 20 runs per arm: wall per run
  27.8 → 23.5 s (**−15.6%**), time to first work unit 6.15 → 1.77 s (1.76 s without `-r`), peak RSS 5.1 → 2.0 GB without `-r`, outputs
  identical. On an RTX 4090 (5 runs per arm, one pass): 20.8 → 16.0 s with `-r` (**−22.9%**) and 15.8 s without it, first
  work unit 7.12 → 2.21 s. The saving is a fixed ~4.3 s per run on the L4, so it matters for short queries; a `-r`
  that does not match the index is reported when the first work unit finishes, before any output is written.
- **Unit-level static partition across GPUs (default on for matching devices).** With two or more GPUs the frozen
  plan's work units are split by count quotas (whole bins first, then contiguous query slices of as few bins as
  possible, one extra reference build per split bin) instead of whole-bin ownership, when every device the run
  uses is the same class (equal SM count and L2, nominal clocks within 10%) and each worker has its own device.
  Output is unchanged. On canonical hg38 × mm39 at `MAX_HITS=16,711,680`: seed-and-filter wall **−11.9%** on
  2× RTX 4090 (1,400 → 1,233 s) and **−5.1%** on 4× RTX 4090 (718 → 681 s); other worker counts and device
  classes are unmeasured. `HSPZ_UNIT_PARTITION=0` restores
  whole-bin ownership, `1` forces the partition; W=1, time-sliced workers and mixed device classes keep whole-bin
  ownership. The static-attribute guard cannot detect same-model cards with different sustained clocks, and on
  such a pair the balance depends on device order.
- **Reference-locality bucketing (`ref-loc-buckets`, default feature).** Between `find_hits` and the score gate,
  each hit chunk is stably reordered into reference-address buckets so consecutive warps gather from an
  L2-resident reference window; survivors are restored to their original order before `find_hsps`, so the HSP set
  and file bytes are unchanged. On a 72 W L4 the lower DRAM traffic lets the SM clock rise (1142 → 1370 MHz) and
  the whole-genome wall falls **6.5%** (hg38 × mm39, one GPU, disjoint reversed pairs). Cards that already run near
  their boost clock pay the bucketing pass instead (RTX 4090: +3.7%), so the choice is made at runtime:
  `HSPZ_REF_BUCKETS` unset means `auto` — each engine alternates both paths in blocks of ≥3 s of gate time,
  discards each block's first second, and commits to the faster settled path (L4 → on, 4090 → off, measured).
  An engine needs about 20 s of gate time to decide, so short engines (e.g. 5 Mbp queries run as separate
  processes) stay on the off path; pin `HSPZ_REF_BUCKETS=1` on L4-class cards for those.
  `1`/`0` force a path; `HSPZ_REF_BUCKET_SHIFT=<16..31>` pins the window size; cards whose L2 cannot hold the
  smallest window (T4) stay off. `--time` prints the per-block measurements and the decision per engine. The
  window budget is three quarters of the L2: on an L4 that selects the 32 MiB window, measured 2.8–3.0% less GPU
  time than 16 MiB on two whole-genome work units and 2.75% less wall on the full run (9,877 vs 10,156 s).
- **Score-gate instruction diet (`gate-int-keep`, `gate-payload-ballot`, default features).** The gate's SIMD
  prelude finds each side's first X-drop with one ballot of the lanes with any drop and reads the value from the
  first dropping lane (the maximum before its first drop), instead of four ballots, first-of decodes and min
  cascades. Lane 0 keeps a hit with one integer comparison against a threshold the host precomputes once per
  engine so that it equals KegAlign's f32-rounded comparison, instead of rounding the total through f32 before
  the threshold; output is byte-identical. Measured on an L4 (hg38 × mm39 unit 0 at W=1, four reversed arms per
  variant, output identical to the frozen digest): score gate **−30.1%**, GPU busy −26.1%, wall **−25.3%** with
  the default reference-bucketed kernel; −25.9% gate / −23.4% wall with the plain kernel (two arms per variant,
  one reversed pair). On an RTX 4090 (same unit, plain kernel, four reversed arms per variant, output identical):
  score gate **−24.1%**, GPU busy −21.9%, wall **−18.4%**. Those unit-0 arms ran with the device seeder on and the
  gate kernel forced per pass. The whole genome on an L4 at production defaults (W=1, `auto` bucketing on in all
  seven engines), one reversed pair, output identical to the frozen digest: wall 9,949 → 7,352 s (**−26.1%**),
  score gate −30.2%, GPU busy −26.3%. Not yet measured on a Tesla T4.
- **Sparse chunk walk (default).** Every seed batch that exceeds `--max-hits` used to copy its whole cumulative hit
  array to the host (~6.8 MB, pageable) to locate two or three chunk boundaries. The walk now fetches only the
  ≤1 KB block holding each boundary, producing the same chunks. On two RTX 4090s at whole genome this is **−9.6%**
  wall (1,634 → 1,480 s, disjoint reversed pairs); on an L4 no regression was detected (one overlapping unit-0 pair).
  `HSPZ_CHUNK_WALK=full` restores the old path.
- **`hspZ hits-estimate` (CPU only).** Prints, before any GPU work, the exact number of seed hits each work unit
  (reference bin × query block) will produce, from dense k-mer histograms with the transition variants folded in;
  it matches the `--time` ledger exactly (whole genome: 42 units, 6.12e12 hits). GPU time per unit is ~0.37 ns per
  hit on a 4090, so the rows are the unit costs of a multi-GPU schedule. 56–62 s on 32 cores for hg38 × mm39
  (10 GiB RSS); `--stride N` samples the query side. A planning and diagnostic tool; `run` does not call it.
- **Automatic layout (`-B 0`, opt-in measurement tool).** `-B 0` resolves a count-balanced layout for the current
  machine instead of the fixed 500 Mbp default; it changes the HSP set (a different frozen plan), so measure per
  machine before adopting it (a 2× T4 screen was 17–22% slower than the default). At `--gpus W ≥ 2` the reference
  takes `R = min(records, ceil(R_default/W)·W)` LPT-balanced bins, and the query collapses to one bin when the whole
  query fits both the per-worker device budget and the host preflight (an explicit `--query-block-size` is honoured);
  `W=1` resolves to exactly the 500 Mbp plan, and a candidate that fails the final fit falls back to the default
  policy rather than erroring. Resolved sizes are stored in the manifest and `--dump-plan`, and one `layout: auto W=…`
  line prints the flags that reproduce them. `-B 0` with `--kegalign-bins` is an error;
  `HSPZ_LAYOUT_FORCE_WORKERS` exercises the W ≥ 2 path on one device.
- **Ledger and receiver checks.** Every run prints `schedule:` lines with the scheduling policy, its reason and each
  worker's visits. `--time` prints one `unit ledger:` row per work unit (worker, device, bins, bp, GPU ms, host
  start/end, pack/swap ms, seeds, hits, raw and final HSPs) plus per-worker finish and busy lines, attributes gap
  pairs per worker, counts the >1 s transitions the gap accounting discards, and totals the host phases. The emitter
  rejects duplicate or out-of-plan work units and verifies completeness after joining the workers, reporting a
  worker's own error first. The ref-buckets autotune drops and restarts an inconclusive block rather than guessing.
- **Foundations.** The `--max-hits` target (semantic: it decides chunk boundaries and therefore output) is separated
  from the physical hit capacity derived from free VRAM (which decides success or failure only); the historical
  over-cap tail that aborted whole-genome runs is admitted without changing any chunk. `--dump-plan`,
  `--dump-manifest` and `--from-manifest` freeze and replay a plan, and a second node validates fit and fails rather
  than replanning. Multi-GPU output is byte-identical to one-GPU output at the same plan and cap.
- **Fixes.** A seed batch whose hits exceed 2^32 is refused by name: its 32-bit hit total used to wrap,
  either aborting with a misleading "not monotonic" error or, when the wrapped value fell under the cap,
  writing past the anchor buffer (reachable with unmasked, closely related inputs and ~1 Gbp bins; KegAlign's
  scan wraps too). `hspZ index` refuses record names its manifest cannot store and bins over 4,294,967,295 bp
  before building. `-I 0` and `-C 0` are argument errors (`-I 0` used to loop forever). With `-Z`, the `--time`
  footer reports the archive's size on disk (it read the size before the gzip trailer was written and fell back
  to the formatted byte count); `--dump-raw` files are flushed explicitly, so a failed final write is an error
  instead of a silently truncated dump; frozen and index manifests list the `ref-loc-buckets` feature; the
  `--time` line for `HSPZ_REF_BUCKETS=0` names the override; `--help` for `-B` and `--gpus` describes the
  shipped multi-GPU policy instead of recommending one reference bin per worker.
- **Measured but not shipped** (recorded so nobody repeats them): certified query-context rejection (0.19% of hits),
  nibble-packed reference at genome scale (+0.1%), a 64 M hit cap (+1%), per-chunk and paired-chunk autotuning of the
  bucketing pass (both misread the clock-mediated L4 win), overlapping the next chunk's `find_hits` with the current
  score gate (a wash on both an L4 and a 4090: the gate loses what the expansion saves), computing hit-count weights
  inside a run to balance the schedule (exact, but 56 s of host work against a 7.6 s budget), and a 7 × 12 query
  layout for four GPUs (−4.3%, below the bar).

## [0.0.3] — 2026-08-21

Warp-per-seed `find_hits` for dense launches, on by default.

- **`find-hits-warp`** — when a `MAX_HITS` launch has at least 16 hits per
  seed, one warp owns that seed's `pos_table` walk so adjacent lanes read
  adjacent positions and write adjacent packed anchors. Sparse launches keep
  the thread-per-seed kernel. Destination indices, `MAX_HITS` chunking, and
  the HSP set are unchanged. This is a default feature alongside
  `simd-prelude`; disable with `--no-default-features` if you need the old
  compile-out.
- **`--hit-stats`** — the distribution table now reports hit-weighted
  bucket shares and lane utilisation under both mappings, so a repeat-rich
  tail is visible even when mean hits/seed looks modest.
- On an NVIDIA L4 high-density proxy (hg38 × a 250 kb slice of mm39 chr19),
  the warp path cut `find_hits` by 56% and whole wall by 3.8–4.0% with
  disjoint reversed rounds and exact hashes. Canonical A/B (sparse) does not
  regress: those launches stay on the thread path.

## [0.0.2] — 2026-08-20

Container and nextflow integration fixes.

- **Pass-through entrypoint shims** — `nvidia.sh` and `zluda.sh` no longer
  `exec hspZ` unconditionally. They keep the driver/KFD checks, then dispatch:
  a leading `hspZ` is stripped, known hspZ invocations (`run`, `benchmark`,
  `compare`, `--help`, `--version`) go straight to the binary, and anything
  else — nextflow's `bash -c "<task>"` launcher, `sh`, ad-hoc shells — is
  exec'd as-is. hspZ stays a plain `/usr/local/bin/hspZ` binary and is not the
  container ENTRYPOINT, so pipelines that call `hspZ run ...` inside the
  container work without `--entrypoint ''` overrides.
- **smoke.sh** — new `hspZ run` arm on the frozen `repeat` fixture (57 HSPs,
  digest `d01edd2118cf5fa5`), locking the nextflow-style invocation to the
  same answer as the bare `run` form.
- **Formatting** — `assets/container/*` re-wrapped for readability; the
  Dockerfile change is whitespace-only.

## [0.0.1] — 2026-08-19

First preview release. hspZ is a standalone, GPU-accelerated replacement for
the HSP-finding half of KegAlign (C++/CUDA), reimplemented in Rust on top of
NVIDIA's cuda-oxide. It seeds spaced k-mers, extends them with X-drop, applies
the entropy-aware score gate, and emits `.segments` files under KegAlign's own
naming scheme.

Highlights of what's in the box:

- **Three subcommands** — `run` (seed + filter + emit), `benchmark` (timed
  cold/warm iterations with JSON records), and `compare` (runs the C++ oracle
  and this implementation back to back and diffs runtime + output).
- **Input flexibility** — FASTA, FASTA.gz, and 2bit files, detected by magic
  bytes and decoded to one packed representation.
- **Planning** — whole chromosomes binned by an LPT-balanced planner with
  independent reference/query block targets; `--kegalign-bins` reproduces
  KegAlign's sequential fill for matched-granularity benchmarking.
- **Multi-GPU execution** — reference bins split across workers by
  deterministic LPT, output replayed in ordinal order so results never depend
  on which GPU finished first. Above one worker, seeds are generated on the
  device and uploaded on a second stream, overlapped with the previous batch's
  compute.
- **Output options** — in-memory diagonal partitioning (`-D`) and reproducible
  `.tar.gz` archives (`-Z`) with pinned mtimes; both byte-identical 1-GPU vs
  N-GPU.
- **Parity with the oracle** — byte-identical output wherever the plan and
  `MAX_HITS` match (whole hg38 × mm39: ~15.16 M HSPs), 2.13–2.23x faster HSP
  generation than KegAlign on one NVIDIA L4, and 89.7% multi-GPU scaling
  efficiency on 4x RTX 4090.
- **Friendly CI** — GitHub Actions workflows for building, testing, and
  shipping the crate (check `.github/` for details).

Warnings and known limits for this preview:

- Uses a preview release of cuda-oxide; driver support is limited to NVIDIA
  and ZLUDA, so native validation variants are kept behind opt-in features
  (`nvidia-*`, `device-seeds`, `warp-score-gate`, `dense-anchors`,
  `left-pair-tile`, `simd-prelude`).
- Block layout and `--max-hits` set the dedup scope: different layouts produce
  different (not wrong) HSP sets, so keep a frozen digest per layout.
- LASTZ, gapped extension, chaining, and AXT/PSL output are out of scope for
  now — this is the seed + filter stage, period.
- Preview builds are stripped (`strip = true`), so panic backtraces carry no
  symbol names.
