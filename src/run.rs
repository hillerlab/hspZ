// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! The `run` command: prepare the reference/query pair, drive the whole Seed +
//! Filter pass, and write the `.segments` files. Also hosts the host-side
//! preparation types that `benchmark` reuses to hold input across iterations.
//!
//! With `--gpus W` the reference bins are distributed over `W` worker threads
//! (deterministic LPT via `plan::assign_bins`), each owning its bins end to
//! end with one context per device; output is replayed in ordinal order, so it
//! never depends on completion order (round 31). `device_seeds_for` selects
//! the device seeder above one worker, `--threads` is the machine-wide budget
//! divided across workers (round 35), and the host-memory preflight gates the
//! run before any CUDA allocation (rounds 32–33).

use crate::Fallible;
use crate::cli::RunArgs;
use crate::gpu::{DeviceProfile, Engine, EngineConfig, HitStats, Lifecycle, Lull};
use crate::hsp::{self, SegmentPair};
use crate::partition::{Partitioner, Plan};
use crate::plan::{self, PackedBin, RecordMeta};
use crate::scoring;
use crate::seed::{self, SeedTable, Shape};
use crate::sequence::{self, Chr, Genome, encode};
use crate::sink::{DirectorySink, OutputSink, TarGzSink};
use crate::timing::{self, Phases};
use cuda_core::CudaContext;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Counts KegAlign prints under `--debug`, plus the pre-dedup count it does not.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) seeds: u64,
    pub(crate) seed_hits: u64,
    pub(crate) raw_hsps: u64,
    pub(crate) hsps: u64,
}

// ---------------------------------------------------------------------------
// Preparation — everything that does not depend on the GPU and is done once

/// Input in the form Seed + Filter consumes, so a benchmark can hold it across
/// iterations instead of re-reading and re-indexing every time.
pub(crate) struct Prepared {
    shape: Shape,
    sub_mat: Vec<i32>,
    pub(crate) reference: Genome,
    pub(crate) query: Genome,
    pub(crate) rc_chrs: Vec<Chr>,
    query_rc: Vec<u8>,
    table: SeedTable,
    intervals: Vec<(u32, u32)>,
    q_block_len: u32,
    transitions: bool,
    plus: bool,
    minus: bool,
    enc_ref: Vec<u8>,
    enc_query: Vec<u8>,
    enc_query_rc: Vec<u8>,
}

/// Reads and indexes both FASTA files and builds the encoded inputs the GPU
/// pipeline consumes. GPU-free, so `benchmark` can hold the result across
/// iterations.
pub(crate) fn prepare(args: &RunArgs, phases: &mut Phases) -> Fallible<Prepared> {
    // Frozen-plan replay/dump is only implemented by the GPU `run` executor
    // (multi-bin planning, fit checks, ordinal replay). `benchmark` and
    // `--cpu-only` both reach the GPU-free path through this function, which
    // has no plan and nothing to dump — so silently accepting the flags here
    // would just drop them on the floor. Reject before either input is read.
    if args.from_manifest.is_some() || args.dump_manifest.is_some() {
        return Err(
            "--from-manifest/--dump-manifest are only supported by `run`, not benchmark or \
             --cpu-only"
                .into(),
        );
    }
    if args.query_list.is_some() {
        return Err("--query-list is only supported by `run`, not benchmark or --cpu-only".into());
    }

    let plus = args.strand == "plus" || args.strand == "both";
    let minus = args.strand == "minus" || args.strand == "both";
    if !plus && !minus {
        return Err(format!("--strand must be plus, minus or both, got {}", args.strand).into());
    }

    let shape = Shape::parse(&args.seed)?;
    let sub_mat = scoring::build_sub_mat(&args.ambiguous, args.xdrop, args.scoring.as_deref())?;

    let t = Instant::now();
    // Reference and query input are timed separately and kept out
    // of `core`, so a format change can never be confused with a core change.
    // `-B 0` (automatic layout) is a planner decision this single-block path
    // never makes: resolve to the default target so the guard below keeps
    // today's behavior. `Genome::load` packs the whole input as one block and
    // uses the target only to reject multi-block input, so no per-bin target
    // applies here (the GPU `run` path below does not call `Genome::load`).
    if args.seq_block_size == 0 && args.kegalign_bins {
        return Err(plan::AUTO_KEGALIGN_ERROR.into());
    }
    let seq_block_size = if args.seq_block_size == 0 {
        plan::DEFAULT_BLOCK_TARGET as u32
    } else {
        args.seq_block_size
    };
    let query_path = args
        .query
        .as_ref()
        .ok_or("--query is required without --query-list")?;
    let query = Genome::load(query_path, &args.query_prefix, seq_block_size)?;
    phases.add("input.query", t.elapsed());
    let t = Instant::now();
    let reference_path = args
        .reference
        .as_ref()
        .ok_or("--reference is required without --index")?;
    let reference = Genome::load(reference_path, &args.target_prefix, seq_block_size)?;
    phases.add("input.reference", t.elapsed());
    if reference.block_len <= shape.size || query.block_len <= shape.size {
        return Err("reference and query blocks must be longer than the seed".into());
    }

    let t = Instant::now();
    let (query_rc, rc_chrs) = query.reverse_complement();
    let enc_ref = encode(&reference.buf[..reference.block_len]);
    let enc_query = encode(&query.buf[..query.block_len]);
    let enc_query_rc = encode(&query_rc);
    phases.add("revcomp + encode", t.elapsed());

    let t = Instant::now();
    // The reference index is the largest CPU stage (10.1% of a
    // chr1 run), and it uses the one existing --threads budget rather than a
    // knob of its own.
    let table = SeedTable::build_parallel(
        &reference.buf[..reference.block_len],
        &shape,
        args.step,
        resolve_threads(args.threads),
    );
    phases.add("seed table build", t.elapsed());

    let q_block_len = (query.block_len - shape.size) as u32;
    let intervals = sequence::intervals(query.block_len, shape.size, args.lastz_interval_size);

    Ok(Prepared {
        shape,
        sub_mat,
        reference,
        query,
        rc_chrs,
        query_rc,
        table,
        intervals,
        q_block_len,
        transitions: !args.notransition,
        plus,
        minus,
        enc_ref,
        enc_query,
        enc_query_rc,
    })
}

impl Prepared {
    /// The seed shape and transition setting every pass shares.
    pub(crate) fn seeding(&self) -> (&Shape, bool) {
        (&self.shape, self.transitions)
    }

    /// This input as the single query bin of a 1x1 plan.
    pub(crate) fn query_pass(&self) -> QueryPass<'_> {
        QueryPass {
            fwd: self.enc_query_source(),
            rc: &self.query_rc,
            intervals: &self.intervals,
            q_block_len: self.q_block_len,
        }
    }

    /// The encoded query strands `Engine::swap_query` consumes.
    ///
    /// A single-block run is a 1x1 plan, so this is that plan's only query bin.
    pub(crate) fn encoded_query(&self) -> (&[u8], &[u8]) {
        (&self.enc_query, &self.enc_query_rc)
    }

    /// The device-facing configuration: tables, sequences, and the tuning
    /// knobs that land in kernel constants.
    pub(crate) fn engine_config<'a>(
        &'a self,
        args: &RunArgs,
        contract: &crate::gpu::ExecutionContract,
    ) -> EngineConfig<'a> {
        EngineConfig {
            index_table: &self.table.index_table,
            pos_table: &self.table.pos_table,
            ref_seq: &self.enc_ref,
            sub_mat: &self.sub_mat,
            seed_size: self.shape.size as u32,
            xdrop: args.xdrop,
            hspthresh: args.hspthresh,
            noentropy: args.noentropy,
            max_hits: contract.max_hits,
            hit_capacity: contract.hit_capacity,
            timing: args.time,
            hsp_blocks: contract.hsp_blocks,
            fold: None,
        }
    }

    /// Single-bin plan for this prepared pair, for physical capacity sizing.
    /// Builds `RecordMeta` from the resident `chrs` names/lengths and bins once
    /// at `u64::MAX`; no new genome reads or packing. Semantic plan unchanged.
    pub(crate) fn capacity_plan(&self) -> plan::Plan {
        let ref_meta: Vec<plan::RecordMeta> = self
            .reference
            .chrs
            .iter()
            .enumerate()
            .map(|(i, c)| plan::RecordMeta {
                id: i as u32,
                name: c.name.clone(),
                len: u64::from(c.len),
                ordinal: i as u32,
            })
            .collect();
        let qry_meta: Vec<plan::RecordMeta> = self
            .query
            .chrs
            .iter()
            .enumerate()
            .map(|(i, c)| plan::RecordMeta {
                id: i as u32,
                name: c.name.clone(),
                len: u64::from(c.len),
                ordinal: i as u32,
            })
            .collect();
        plan::plan(&ref_meta, &qry_meta, u64::MAX)
    }
}

// ---------------------------------------------------------------------------
// The Seed + Filter pass itself

#[derive(Default, Debug)]
pub(crate) struct Pass {
    pub(crate) stats: Stats,
    /// Per interval: (plus HSPs, minus HSPs).
    pub(crate) intervals: Vec<(Vec<SegmentPair>, Vec<SegmentPair>)>,
    raw: Vec<(char, Vec<SegmentPair>)>,
    /// Env-gated AL3 input; production runs keep this empty.
    audit: Vec<(char, crate::census::AcceptedHsp)>,
}

/// One `seed_and_filter` call: a wga_chunk of one strand of one interval.
///
/// The interval/strand/chunk nest is flattened into a flat list so
/// the seed worker can always run exactly one batch ahead, including across
/// strand and interval boundaries. The order is identical to the original
/// nesting — plus strand then minus strand, chunks ascending — because that
/// order fixes the `MAX_HITS` chunking and therefore the final HSP set.
struct Batch {
    interval: usize,
    rev: bool,
    range: (u32, u32),
}

/// Host staging for one batch's seeds.
///
/// The GPU path only ever sees `&[u64]`, so whether the pages are pinned is
/// invisible to it — that is what makes N1 a buffer-placement experiment rather
/// than a pipeline change. Pinned slots are allocated once at the worst-case
/// size so a seed producer never allocates mid-pass; a pageable slot grows to
/// that size on its first batch and stays there.
enum SeedSlot {
    Paged {
        buf: Vec<u64>,
        len: usize,
    },
    Pinned {
        buf: cuda_core::PinnedHostBuffer<u64>,
        len: usize,
    },
}

impl SeedSlot {
    /// Reclaims the pinned buffer so the engine can keep it for the next pass.
    fn into_pinned(self) -> Option<cuda_core::PinnedHostBuffer<u64>> {
        match self {
            SeedSlot::Pinned { buf, .. } => Some(buf),
            SeedSlot::Paged { .. } => None,
        }
    }

    fn seeds(&self) -> &[u64] {
        match self {
            SeedSlot::Paged { buf, len } => &buf[..*len],
            SeedSlot::Pinned { buf, len } => &buf.as_slice()[..*len],
        }
    }

    /// Generates one batch's seeds into this slot: the sequence `chunk_seeds`
    /// returns for `range`, whichever way it is produced. With one thread the
    /// seeds are written in place (round 107); with more, the range is split
    /// over scoped workers and their pieces concatenated, as before round 107.
    fn fill(
        &mut self,
        seq: &[u8],
        shape: &Shape,
        transitions: bool,
        range: (u32, u32),
        threads: usize,
    ) {
        let cap = seed::max_seeds(range.1.saturating_sub(range.0), shape, transitions);
        let (dst, len) = match self {
            SeedSlot::Paged { buf, len } => {
                if buf.len() < cap {
                    buf.resize(cap, 0);
                }
                (buf.as_mut_slice(), len)
            }
            SeedSlot::Pinned { buf, len } => (buf.as_mut_slice(), len),
        };
        *len = if threads > 1 {
            let parts = seed::chunk_seeds_parts(seq, shape, transitions, range, threads);
            seed::concat_parts(&parts, dst)
        } else {
            seed::chunk_seeds_into(seq, shape, transitions, range, dst)
        };
    }
}

/// A batch whose HSPs are still to be sorted and deduplicated: its interval,
/// its strand, and its `MAX_HITS` chunks as they came off the device.
type PendingBatch = Option<(usize, bool, Vec<Vec<SegmentPair>>)>;

/// Round 121: sorts and deduplicates the batch in `pending`, one chunk at a time
/// as the engine does, and appends its HSPs to their interval and strand.
fn settle_pending(
    pending: &mut PendingBatch,
    out: &mut [(Vec<SegmentPair>, Vec<SegmentPair>)],
    engine: &mut Engine,
) {
    let Some((interval, rev, chunks)) = pending.take() else {
        return;
    };
    let t = Instant::now();
    let dst = if rev {
        &mut out[interval].1
    } else {
        &mut out[interval].0
    };
    for mut chunk in chunks {
        crate::hsp::dedup_and_order(&mut chunk, None);
        dst.extend_from_slice(&chunk);
    }
    engine.phases.add("host sort + dedup", t.elapsed());
}

/// Round 121: `HSPZ_LEAN_BATCHES` unset or `1`: the host work between two
/// batches (the next upload, the last batch's sort and dedup) is done inside a
/// batch while its kernels are queued. `0`: between batches, as before.
fn lean_batches() -> bool {
    static REQUEST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQUEST.get_or_init(|| match std::env::var("HSPZ_LEAN_BATCHES").as_deref() {
        Err(_) | Ok("1") => true,
        Ok("0") => false,
        Ok(other) => {
            eprintln!("warning: HSPZ_LEAN_BATCHES={other:?} is not 0 or 1; using 1");
            true
        }
    })
}

/// Round 128: `HSPZ_SETTLE_THREAD` unset or `1`: a pass has a thread of its
/// own that sorts and deduplicates the batches' HSPs, so the batch loop never
/// waits for a sort. `0`: on the loop's thread under the next batch's score
/// gate, as in round 121.
fn settle_thread() -> bool {
    static REQUEST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQUEST.get_or_init(|| match std::env::var("HSPZ_SETTLE_THREAD").as_deref() {
        Err(_) | Ok("1") => true,
        Ok("0") => false,
        Ok(other) => {
            eprintln!("warning: HSPZ_SETTLE_THREAD={other:?} is not 0 or 1; using 1");
            true
        }
    })
}

/// The HSPs of a pass: per interval, the plus and the minus strand's.
type PassHsps = Vec<(Vec<SegmentPair>, Vec<SegmentPair>)>;

/// What the batch loop hands the settle thread, in batch order.
enum Settle {
    /// A batch's `MAX_HITS` chunks as they came off the device.
    Raw(usize, bool, Vec<Vec<SegmentPair>>),
    /// HSPs that are final already.
    Ready(usize, bool, Vec<SegmentPair>),
}

/// How many batches may wait for the settle thread before the batch loop
/// waits for it: the loop then runs at the thread's pace, as it did when it
/// sorted them itself, and holds no more than these batches' raw HSPs.
const SETTLE_AHEAD: usize = 2;

/// Round 128: the thread that owns a pass's HSPs. Round 121 put a batch's sort
/// and dedup under the next batch's score gate, which hides it where the gate
/// is the longer of the two. Between close genomes it is not: a batch over an
/// aligned stretch brings back one HSP per seed (hs1 against the chimpanzee:
/// 233 million raw HSPs for 1.4 million in the first unit), its sort outlasts
/// the gate, and the card waits for the host. Here the loop sends the chunks
/// and goes on; the thread settles them in the order they were sent, one
/// chunk at a time as before, so every interval's HSPs are the same sequence.
/// A chunk of [`hsp::PAR_MIN`] HSPs or more is sorted on `threads` threads.
struct Settler {
    tx: std::sync::mpsc::SyncSender<Settle>,
    handle: std::thread::JoinHandle<(PassHsps, Duration)>,
}

impl Settler {
    fn start(intervals: usize, threads: usize) -> Fallible<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Settle>(SETTLE_AHEAD);
        let handle = std::thread::Builder::new()
            .name("hspz-settle".into())
            .spawn(move || {
                let mut out: PassHsps = vec![(Vec::new(), Vec::new()); intervals];
                let mut busy = Duration::ZERO;
                for msg in rx {
                    let t = Instant::now();
                    match msg {
                        Settle::Raw(interval, rev, chunks) => {
                            let dst = if rev {
                                &mut out[interval].1
                            } else {
                                &mut out[interval].0
                            };
                            for mut chunk in chunks {
                                hsp::dedup_and_order_with(&mut chunk, threads);
                                dst.extend_from_slice(&chunk);
                            }
                        }
                        Settle::Ready(interval, rev, hsps) => {
                            if rev {
                                out[interval].1.extend_from_slice(&hsps)
                            } else {
                                out[interval].0.extend_from_slice(&hsps)
                            }
                        }
                    }
                    busy += t.elapsed();
                }
                (out, busy)
            })
            .map_err(|e| format!("the settle thread did not start: {e}"))?;
        Ok(Settler { tx, handle })
    }

    fn send(&self, msg: Settle) -> Fallible<()> {
        self.tx
            .send(msg)
            .map_err(|_| "the settle thread stopped before the pass ended".into())
    }

    /// The pass's HSPs once everything sent has been settled, and how long
    /// the thread worked.
    fn finish(self) -> Fallible<(PassHsps, Duration)> {
        drop(self.tx);
        self.handle
            .join()
            .map_err(|_| "the settle thread panicked".into())
    }
}

/// How the host seed stream is generated (round 107), as `(producers, threads
/// per producer)`.
///
/// Unset: [`seed::producers_auto`] producers, each writing whole batches on its
/// own thread, so nothing is spawned or copied per batch and a long GPU batch
/// lets them run ahead. `HSPZ_SEED_PRODUCERS=0` restores
/// the shape before round 107 (one batch at a time, split over all threads);
/// `1..=64` pins the number of single-threaded producers.
pub(crate) fn seed_producers(
    env: Option<&str>,
    threads: usize,
    slot_bytes: usize,
) -> Result<(usize, usize), String> {
    let threads = threads.max(1);
    match env {
        None => Ok((seed::producers_auto(threads, slot_bytes), 1)),
        Some("0") => Ok((1, threads)),
        Some(v) => match v.parse::<usize>() {
            Ok(n) if (1..=64).contains(&n) && n.to_string() == v => Ok((n, 1)),
            _ => Err(format!(
                "HSPZ_SEED_PRODUCERS must be unset or an integer in 0..=64, got {v:?}"
            )),
        },
    }
}

/// Runs every Seed + Filter batch for one prepared pair, overlapping seed
/// generation with GPU work across two host slots.
/// Everything one (reference, query-bin) pass needs from the query side.
///
/// Seeding reads **raw** bytes, not the device alphabet: `fwd` is the raw forward
/// block and `rc` the raw reverse complement. `Engine::swap_query` handles the
/// *encoded* device buffers separately, so a pass needs both halves supplied and
/// the two must describe the same block.
///
/// `intervals` and `q_block_len` are per query bin. A multi-bin executor derives
/// them from that bin's own `block_len`; reusing whole-genome intervals here would
/// silently seed the wrong ranges.
pub(crate) struct QueryPass<'a> {
    pub fwd: &'a [u8],
    pub rc: &'a [u8],
    pub intervals: &'a [(u32, u32)],
    pub q_block_len: u32,
}

pub(crate) fn seed_and_filter_all(
    engine: &mut Engine,
    q: &QueryPass<'_>,
    shape: &Shape,
    transitions: bool,
    args: &RunArgs,
    threads: usize,
) -> Fallible<Pass> {
    let plus = args.strand == "plus" || args.strand == "both";
    let minus = args.strand == "minus" || args.strand == "both";
    let mut pass = Pass::default();

    let mut batches = Vec::new();
    for (i, &(start, end)) in q.intervals.iter().enumerate() {
        if plus {
            for range in seed::chunks(start, end, args.wga_chunk_size) {
                batches.push(Batch {
                    interval: i,
                    rev: false,
                    range,
                });
            }
        }
        if minus {
            let r = (q.q_block_len - end, q.q_block_len - start);
            for range in seed::chunks(r.0, r.1, args.wga_chunk_size) {
                batches.push(Batch {
                    interval: i,
                    rev: true,
                    range,
                });
            }
        }
    }

    let mut out: PassHsps = vec![(Vec::new(), Vec::new()); q.intervals.len()];

    // Round 122: an engine with the transition fold is seeded without
    // transitions (`gpu::FoldRequest`), and a folded seed stands for all of
    // its position's seeds in the count.
    let fold = transitions && engine.folded();
    let seed_tr = transitions && !fold;
    let per_pos = if fold {
        1 + shape.transition.iter().filter(|&&t| t).count() as u64
    } else {
        1
    };

    // Round 69: chosen at runtime, not at compile time. The device seeder wins on
    // several GPUs and loses on one, so one binary has to be able to do both.
    if engine.device_seeds {
        let _ = (q.fwd, q.rc, threads);
        engine.async_seed_copy = false;
        // Round 121: a batch's HSPs are sorted and deduplicated under the next
        // batch's score gate (see the host-seed loop below).
        let defer = lean_batches() && !engine.dump_raw;
        let mut pending: PendingBatch = None;
        // Round 128: with a settle thread nothing is ever pending here.
        let settler = if defer && settle_thread() {
            Some(Settler::start(q.intervals.len(), threads)?)
        } else {
            None
        };
        for b in &batches {
            // Folded seeds while the engine has its fold (it can drop it
            // inside a pass).
            let with = transitions && !(fold && engine.folded());
            let n_seeds = engine.generate_seeds(0, b.rev, b.range, shape, with)?;
            #[cfg(feature = "device-seeds-check")]
            {
                let seq = if b.rev { q.rc } else { q.fwd };
                let expected = seed::chunk_seeds(seq, shape, with, b.range);
                engine.check_seed_bytes(0, &expected)?;
            }
            if n_seeds > 0 {
                pass.stats.seeds += n_seeds as u64 * if with { 1 } else { per_pos };
                let named = |e: Box<dyn std::error::Error>| {
                    format!(
                        "interval {} range {}-{} rev {}: {e}",
                        b.interval, b.range.0, b.range.1, b.rev
                    )
                };
                let mut o = {
                    let mut work = |engine: &mut Engine, lull: Lull| -> Fallible<()> {
                        if lull == Lull::Gate {
                            settle_pending(&mut pending, &mut out, engine);
                        }
                        Ok(())
                    };
                    engine.seed_and_filter_with(0, b.rev, defer, &mut work)
                }
                .map_err(named)?;
                if o.oversized {
                    // Round 122: the plain order cuts this batch into chunks.
                    engine.generate_seeds(0, b.rev, b.range, shape, true)?;
                    engine.plain_next();
                    o = engine
                        .seed_and_filter_with(0, b.rev, defer, &mut |_, _| Ok(()))
                        .map_err(named)?;
                }
                settle_pending(&mut pending, &mut out, engine);
                pass.stats.seed_hits += o.num_hits as u64;
                pass.stats.raw_hsps += o.raw_hsps as u64;
                match &settler {
                    Some(settler) => {
                        // The order the loop itself appends in: a batch's
                        // final HSPs, then its chunks.
                        if !o.hsps.is_empty() {
                            settler.send(Settle::Ready(b.interval, b.rev, o.hsps))?;
                        }
                        if !o.chunks.is_empty() {
                            settler.send(Settle::Raw(b.interval, b.rev, o.chunks))?;
                        }
                    }
                    None => {
                        if !o.chunks.is_empty() {
                            pending = Some((b.interval, b.rev, o.chunks));
                        }
                        let dst = &mut out[b.interval];
                        if b.rev {
                            dst.1.extend_from_slice(&o.hsps);
                        } else {
                            dst.0.extend_from_slice(&o.hsps);
                        }
                    }
                }
                if engine.dump_raw {
                    pass.raw.push((if b.rev { '-' } else { '+' }, o.raw));
                }
                pass.audit.extend(
                    o.audit
                        .into_iter()
                        .map(|h| (if b.rev { '-' } else { '+' }, h)),
                );
            }
        }
        settle_pending(&mut pending, &mut out, engine);
        if let Some(settler) = settler {
            let (settled, busy) = settler.finish()?;
            out = settled;
            engine
                .phases
                .add_overlapped("host sort + dedup (thread)", busy);
        }
        for (fw, rc) in out {
            pass.stats.hsps += (fw.len() + rc.len()) as u64;
            pass.intervals.push((fw, rc));
        }
        return Ok(pass);
    }

    {
        let fwd = q.fwd;
        let rc = q.rc;
        // N1: host slots allocated once. Pinned ones are sized from the widest
        // chunk any batch will ask for, so a producer never allocates.
        let widest = batches
            .iter()
            .map(|b| b.range.1 - b.range.0)
            .max()
            .unwrap_or(0);
        let cap = seed::max_seeds(widest, shape, seed_tr);
        // Pinned staging is the default, but `cuMemHostAlloc` is not universally
        // available — ZLUDA returns DriverError(801) for it at any size — so a
        // refusal falls back to a pageable `Vec` rather than failing the run.
        let new_slot = |engine: &mut Engine| -> SeedSlot {
            let paged = || SeedSlot::Paged {
                buf: Vec::new(),
                len: 0,
            };
            if args.no_pinned_seeds {
                return paged();
            }
            match engine.take_pinned(cap) {
                Ok(buf) => SeedSlot::Pinned { buf, len: 0 },
                Err(_) => paged(),
            }
        };
        // How many batches the consumer holds at once.
        //
        // One is enough to hide seed *generation* behind GPU work (N1). Overlapping
        // the *upload* needs two: batch N+1's seeds must already be in host memory
        // when batch N's kernels are enqueued, or there is no compute left for the DMA
        // to hide behind — which is exactly why round 15's same-stream async copy
        // bought nothing.
        //
        // Two things turn the overlap off, both because it cannot work without them:
        // pageable staging (an async copy from unpinned memory blocks until staged, so
        // ZLUDA never overlaps), and reallocated seed buffers (an upload in flight into
        // a freed buffer is a use-after-free).
        let first = new_slot(engine);
        let overlap = !args.no_async_seed_copy
            && !args.no_persistent_seed_buffers
            && matches!(first, SeedSlot::Pinned { .. });
        engine.async_seed_copy = overlap;
        let lead = if overlap { 2 } else { 1 };

        // Round 107: the seed stream comes from producers that run ahead of the
        // GPU. Before it, one batch was generated per loop iteration and joined
        // one batch before it was needed, so a fill that outlasted that one
        // batch's GPU work stalled the card even when the average fill was
        // shorter (A100, hg38 x mm39: 32 s of a 748 s run), and every batch paid
        // a thread spawn per worker thread plus a serial copy of its seeds.
        //
        // Each producer owns one slot at a time: it takes a free slot, claims the
        // next batch index (in that order, under one lock, so a claimed batch
        // always has a slot and the consumer can never wait on a batch nobody can
        // write), fills it and hands it over. The consumer takes batches in index
        // order, which is the order of `batches`, so the seed sequence and with it
        // the `MAX_HITS` chunking are unchanged.
        let (producers, inner) = seed_producers(
            std::env::var("HSPZ_SEED_PRODUCERS").ok().as_deref(),
            threads,
            cap * std::mem::size_of::<u64>(),
        )?;
        let (free_tx, free_rx) = std::sync::mpsc::channel::<SeedSlot>();
        free_tx.send(first).expect("receiver is alive");
        for _ in 1..producers + lead {
            free_tx.send(new_slot(engine)).expect("receiver is alive");
        }
        // `None` is a producer's dying word: without it a panic in one of them
        // would leave the consumer waiting for a batch that never comes.
        let (filled_tx, filled_rx) =
            std::sync::mpsc::channel::<Option<(usize, SeedSlot, Duration)>>();
        struct Alarm(std::sync::mpsc::Sender<Option<(usize, SeedSlot, Duration)>>);
        impl Drop for Alarm {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    let _ = self.0.send(None);
                }
            }
        }
        let claim = std::sync::Mutex::new((free_rx, 0usize));

        // Generation time summed over the producers, versus the part of it the
        // GPU could not cover: `exposed` is the time the consumer blocks waiting
        // for the batch it needs next.
        let (mut standalone, mut exposed) = (Duration::ZERO, Duration::ZERO);

        std::thread::scope(|scope| -> Fallible<()> {
            if batches.is_empty() {
                return Ok(());
            }
            // Owned by this closure, so every way out of it drops the sender and
            // wakes a producer that is waiting for a free slot.
            let free_tx = free_tx;
            for _ in 0..producers {
                let alarm = Alarm(filled_tx.clone());
                let (claim, batches) = (&claim, &batches);
                scope.spawn(move || {
                    loop {
                        let (mut slot, i) = {
                            let mut next = claim.lock().expect("a seed producer panicked");
                            if next.1 >= batches.len() {
                                return;
                            }
                            let Ok(slot) = next.0.recv() else {
                                return;
                            };
                            next.1 += 1;
                            (slot, next.1 - 1)
                        };
                        let t = Instant::now();
                        let b = &batches[i];
                        // The same call the serial loop made for this batch, so the
                        // seed sequence stays bit-identical.
                        let seq: &[u8] = if b.rev { rc } else { fwd };
                        slot.fill(seq, shape, seed_tr, b.range, inner);
                        if alarm.0.send(Some((i, slot, t.elapsed()))).is_err() {
                            return;
                        }
                    }
                });
            }

            let mut early: Vec<(usize, SeedSlot)> = Vec::new();
            let mut take = |want: usize| -> Fallible<SeedSlot> {
                let t = Instant::now();
                loop {
                    if let Some(k) = early.iter().position(|e| e.0 == want) {
                        exposed += t.elapsed();
                        return Ok(early.swap_remove(k).1);
                    }
                    match filled_rx.recv() {
                        Ok(Some((i, slot, dur))) => {
                            standalone += dur;
                            early.push((i, slot));
                        }
                        Ok(None) | Err(_) => return Err("a seed producer panicked".into()),
                    }
                }
            };

            // Round 121 (`HSPZ_LEAN_BATCHES`, on unless `0`): what the host did
            // between two batches, with the card idle, it does inside the next
            // batch while kernels are queued: the upload of the batch after is
            // issued once this batch's counts are queued, and a batch's HSPs are
            // sorted and deduplicated under the next batch's score gate.
            let defer = lean_batches() && !engine.dump_raw;
            // The upload is only issued ahead when it has a slot of its own.
            let lean = overlap && lean_batches();
            // The batch whose HSPs are still to be deduplicated: interval, strand,
            // and its chunks as they came off the device.
            let mut pending: PendingBatch = None;
            // Round 128: with a settle thread nothing is ever pending here.
            let settler = if defer && settle_thread() {
                Some(Settler::start(out.len(), threads)?)
            } else {
                None
            };
            let mut cur = take(0)?;
            // Batch 0's upload, so the loop can always be one upload ahead.
            if overlap {
                engine.upload_seeds(0, cur.seeds())?;
            }
            for i in 0..batches.len() {
                // Issue batch N+1's upload before touching the GPU: it runs on the
                // copy stream while this batch's kernels run on the compute stream.
                // Without the overlap batch N+1 is not needed until batch N is
                // done, so its producer keeps that time too.
                let mut next = None;
                if overlap {
                    if !lean && i + 1 < batches.len() {
                        let slot = take(i + 1)?;
                        engine.upload_seeds((i + 1) % 2, slot.seeds())?;
                        next = Some(slot);
                    }
                } else {
                    engine.upload_seeds(0, cur.seeds())?;
                }

                let b = &batches[i];
                let n_seeds = cur.seeds().len();
                if n_seeds > 0 {
                    pass.stats.seeds += n_seeds as u64 * per_pos;
                    let at = if overlap { i % 2 } else { 0 };
                    let named = |e: Box<dyn std::error::Error>| {
                        format!(
                            "interval {} range {}-{} rev {}: {e}",
                            b.interval, b.range.0, b.range.1, b.rev
                        )
                    };
                    // Round 122: this batch's seeds again with their variants,
                    // for a batch that the plain order cuts into chunks, and
                    // for every batch left in a pass whose engine dropped its
                    // fold (the producers go on writing folded seeds). The
                    // device seeder writes them, the same bytes as the host's:
                    // generated here, on the consumer's thread, and uploaded
                    // from pageable memory they cost 19 ms a batch, sixty
                    // times what the fold saves on one.
                    let again = |engine: &mut Engine| -> Fallible<crate::gpu::FilterOutput> {
                        // The folded seeds of this batch may still be on their
                        // way into the slot the seeder is about to write (a
                        // batch that went through its folded call has waited
                        // for them; one of a pass that lost its fold has not).
                        engine.settle_uploads()?;
                        engine.generate_seeds(at, b.rev, b.range, shape, true)?;
                        engine.plain_next();
                        engine.seed_and_filter_with(at, b.rev, defer, &mut |_, _| Ok(()))
                    };
                    let o = if fold && !engine.folded() {
                        again(engine).map_err(named)?
                    } else {
                        let o = {
                            let mut work = |engine: &mut Engine, lull: Lull| -> Fallible<()> {
                                match lull {
                                    Lull::Counts => {
                                        if lean && next.is_none() && i + 1 < batches.len() {
                                            let slot = take(i + 1)?;
                                            engine.upload_seeds((i + 1) % 2, slot.seeds())?;
                                            next = Some(slot);
                                        }
                                    }
                                    Lull::Gate => settle_pending(&mut pending, &mut out, engine),
                                }
                                Ok(())
                            };
                            engine.seed_and_filter_with(at, b.rev, defer, &mut work)
                        }
                        .map_err(named)?;
                        if o.oversized {
                            again(engine).map_err(named)?
                        } else {
                            o
                        }
                    };
                    // A call that left early never reached its lulls.
                    settle_pending(&mut pending, &mut out, engine);
                    pass.stats.seed_hits += o.num_hits as u64;
                    pass.stats.raw_hsps += o.raw_hsps as u64;
                    match &settler {
                        Some(settler) => {
                            // The order the loop itself appends in: a batch's
                            // final HSPs, then its chunks.
                            if !o.hsps.is_empty() {
                                settler.send(Settle::Ready(b.interval, b.rev, o.hsps))?;
                            }
                            if !o.chunks.is_empty() {
                                settler.send(Settle::Raw(b.interval, b.rev, o.chunks))?;
                            }
                        }
                        None => {
                            if !o.chunks.is_empty() {
                                pending = Some((b.interval, b.rev, o.chunks));
                            }
                            let dst = &mut out[b.interval];
                            if b.rev {
                                dst.1.extend_from_slice(&o.hsps)
                            } else {
                                dst.0.extend_from_slice(&o.hsps)
                            };
                        }
                    }
                    if engine.dump_raw {
                        pass.raw.push((if b.rev { '-' } else { '+' }, o.raw));
                    }
                    pass.audit.extend(
                        o.audit
                            .into_iter()
                            .map(|h| (if b.rev { '-' } else { '+' }, h)),
                    );
                }

                if lean && next.is_none() && i + 1 < batches.len() {
                    // The batch had no seeds or left before its first lull.
                    let slot = take(i + 1)?;
                    engine.upload_seeds((i + 1) % 2, slot.seeds())?;
                    next = Some(slot);
                }

                // This slot's upload finished before its compute started, and its
                // compute has finished: a producer may overwrite it. A send only
                // fails when every producer is gone, which is after the last claim.
                let done = match next {
                    Some(slot) => std::mem::replace(&mut cur, slot),
                    None if i + 1 < batches.len() => {
                        let slot = take(i + 1)?;
                        std::mem::replace(&mut cur, slot)
                    }
                    None => break,
                };
                let _ = free_tx.send(done);
            }
            let _ = free_tx.send(cur);
            settle_pending(&mut pending, &mut out, engine);
            if let Some(settler) = settler {
                let (settled, busy) = settler.finish()?;
                out = settled;
                engine
                    .phases
                    .add_overlapped("host sort + dedup (thread)", busy);
            }
            Ok(())
        })?;

        // Give the pinned buffers back so the next pass reuses them rather than
        // paying cuMemHostAlloc again. Every slot is back in the
        // free queue: the producers have stopped and the consumer returned each
        // one it took.
        let (free_rx, _) = claim.into_inner().expect("a seed producer panicked");
        for slot in free_rx.try_iter() {
            if let Some(buf) = slot.into_pinned() {
                engine.give_pinned(buf);
            }
        }

        engine.phases.add("seed generation (exposed)", exposed);
        engine
            .phases
            .add_overlapped("seed generation (standalone)", standalone);

        for (fw, rc) in out {
            pass.stats.hsps += (fw.len() + rc.len()) as u64;
            pass.intervals.push((fw, rc));
        }
        Ok(pass)
    }
}

impl Prepared {
    /// Seeding reads the *raw* query bytes, not the device encoding.
    fn enc_query_source(&self) -> &[u8] {
        &self.query.buf[..self.query.block_len]
    }
}

/// Resolves `-Z`'s optional path: bare `-Z` (clap's `-` sentinel, since empty
/// strings are rejected) derives `<output>.tar.gz`.
fn tarball_path(args: &RunArgs) -> Option<PathBuf> {
    args.tarball.as_ref().map(|p| {
        if p.as_os_str().is_empty() || p.as_os_str() == "-" {
            let mut d = args.output.clone();
            d.as_mut_os_string().push(".tar.gz");
            d
        } else {
            p.clone()
        }
    })
}

/// Background reference verifier for `run --index`.
///
/// With `--index` the MANIFEST supplies the reference records for planning, and
/// a `--reference` FASTA given alongside is verified in the background: one
/// thread runs `read_records` + `records_hash` + the per-bin names/lengths
/// check and returns the same error texts `index::check_run` gave. Nothing is
/// published before verification passes: every gated [`Emitter`] joins before
/// its first sink write, pre-GPU dumps join before creating files, and the run
/// joins before returning success. Without `--reference` the gate is already
/// open (no FASTA is read). Cheap to clone: the handle and the cached result
/// are shared.
#[derive(Clone)]
pub(crate) struct VerifyGate {
    shared: std::sync::Arc<std::sync::Mutex<VerifyState>>,
    /// Total time gated emitters spent blocked in [`VerifyGate::wait`] on their
    /// first emit. That wait runs inside the worker scope, while workers keep
    /// computing, so it is the overlapped `index.verify wait (emitter)` row.
    waited: std::sync::Arc<std::sync::Mutex<Duration>>,
    /// Total time joins outside the worker scope spent blocked in
    /// [`VerifyGate::wait_exposed`] (pre-GPU dumps, `--dump-raw`, a zero-unit
    /// emitter's `finish`, the final success gate). Nothing else runs then, so
    /// this is the accounted `index.verify wait` phase.
    exposed_waited: std::sync::Arc<std::sync::Mutex<Duration>>,
    /// Whether a background verifier was spawned (a `--reference` was given).
    /// The ledger adds `input.reference (background)` and the two
    /// `index.verify wait` rows only then; an open gate adds none.
    background: bool,
}

struct VerifyState {
    handle: Option<std::thread::JoinHandle<Result<Duration, String>>>,
    result: Option<Result<Duration, String>>,
}

impl VerifyGate {
    /// An already-open gate: no FASTA to verify.
    pub(crate) fn open() -> Self {
        Self {
            shared: std::sync::Arc::new(std::sync::Mutex::new(VerifyState {
                handle: None,
                result: Some(Ok(Duration::ZERO)),
            })),
            waited: std::sync::Arc::new(std::sync::Mutex::new(Duration::ZERO)),
            exposed_waited: std::sync::Arc::new(std::sync::Mutex::new(Duration::ZERO)),
            background: false,
        }
    }

    /// Spawns the one background verifier: `read_records(reference)` (timed
    /// for the `input.reference (background)` phase) plus the FASTA half of
    /// the index check. The returned `Duration` on success is the FASTA parse
    /// time only, matching what the foreground `input.reference` phase timed.
    pub(crate) fn spawn(
        reference: PathBuf,
        dir: PathBuf,
        manifest: crate::index::IndexManifest,
    ) -> Self {
        let handle = std::thread::spawn(move || -> Result<Duration, String> {
            let t = Instant::now();
            let (_, records, _) = sequence::read_records(&reference).map_err(|e| e.to_string())?;
            let parse = t.elapsed();
            crate::index::check_run_fasta(&dir, &manifest, &records)?;
            Ok(parse)
        });
        Self {
            shared: std::sync::Arc::new(std::sync::Mutex::new(VerifyState {
                handle: Some(handle),
                result: None,
            })),
            waited: std::sync::Arc::new(std::sync::Mutex::new(Duration::ZERO)),
            exposed_waited: std::sync::Arc::new(std::sync::Mutex::new(Duration::ZERO)),
            background: true,
        }
    }

    pub(crate) fn is_background(&self) -> bool {
        self.background
    }

    /// Total time gated emitters spent blocked in [`VerifyGate::wait`].
    pub(crate) fn waited(&self) -> Duration {
        *self.waited.lock().expect("verify gate waited lock")
    }

    /// Total time joins outside the worker scope spent blocked in
    /// [`VerifyGate::wait_exposed`].
    pub(crate) fn exposed_waited(&self) -> Duration {
        *self
            .exposed_waited
            .lock()
            .expect("verify gate exposed lock")
    }

    fn join(&self) -> Result<Duration, String> {
        // The guard is held across the join: a second concurrent waiter blocks
        // on the lock and then sees the cached result, so the handle is never
        // taken twice and the `expect` below cannot fire on a race.
        let mut st = self.shared.lock().expect("verify gate lock");
        if let Some(r) = &st.result {
            return r.clone();
        }
        let h = st
            .handle
            .take()
            .expect("verify gate has neither handle nor result");
        let r: Result<Duration, String> = h
            .join()
            .unwrap_or_else(|_| Err("reference verifier panicked".to_string()));
        st.result = Some(r.clone());
        r
    }

    /// Joins the verifier from an emitter's first emit, inside the worker
    /// scope, charging the blocked time to the overlapped
    /// `index.verify wait (emitter)` row (workers keep computing meanwhile).
    pub(crate) fn wait(&self) -> Result<Duration, String> {
        let t = Instant::now();
        let r = self.join();
        *self.waited.lock().expect("verify gate waited lock") += t.elapsed();
        r
    }

    /// Joins the verifier outside the worker scope, charging the blocked time
    /// to the accounted `index.verify wait` phase: pre-GPU dumps, `--dump-raw`,
    /// a zero-unit emitter's `finish` and the final success gate use this.
    /// They must not publish early, and nothing else runs while they block.
    pub(crate) fn wait_exposed(&self) -> Result<Duration, String> {
        let t = Instant::now();
        let r = self.join();
        *self
            .exposed_waited
            .lock()
            .expect("verify gate exposed lock") += t.elapsed();
        r
    }
}

/// Formats and emits every logical output file.
///
/// What a `write_outputs` call produced, for the benchmark's per-iteration
/// `-D`/`-Z` accounting and the `--time` report.
#[derive(Default)]
pub(crate) struct OutputReport {
    pub partition_ms: f64,
    pub format_ms: f64,
    pub archive_ms: f64,
    pub files: usize,
    pub bytes_in: u64,
    pub bytes_out: u64,
}

/// One output pass: a sink and a `Partitioner` hoisted out of the old
/// `write_outputs` so the multi-bin executor emits every work unit into the
/// same archive (`-Z`) and shares one `-D` history.
pub(crate) struct Emitter {
    sink: Option<Box<dyn OutputSink>>,
    part: Partitioner,
    diagonal: bool,
    partition_ms: f64,
    format_ms: f64,
    archive_ms: f64,
    files: usize,
    bytes_in: u64,
    audit: Option<BufWriter<std::fs::File>>,
    /// Output gate for `run --index`: `Some` only on the indexed path, where
    /// the sink (and the audit file) are created lazily on the first emit,
    /// after the background reference verification passes. `None` is the
    /// unchanged eager path.
    gate: Option<VerifyGate>,
    pending_output: Option<PathBuf>,
    pending_tarball: Option<PathBuf>,
    pending_audit: Option<PathBuf>,
}

impl Emitter {
    pub(crate) fn new(args: &RunArgs) -> Fallible<Self> {
        Self::new_at(
            &args.output,
            tarball_path(args).as_deref(),
            args.diagonal_partition,
            crate::census::SurvivorAudit::dump_path().as_deref(),
        )
    }

    /// One emitter rooted at `output`: a directory sink, or a tarball sink at
    /// `tarball` when set. `audit_path` is the `HSPZ_ANCHOR_CENSUS` dump file;
    /// batch jobs pass a per-job path so emitters never share one file.
    pub(crate) fn new_at(
        output: &std::path::Path,
        tarball: Option<&std::path::Path>,
        diagonal: bool,
        audit_path: Option<&std::path::Path>,
    ) -> Fallible<Self> {
        let sink: Box<dyn OutputSink> = match tarball {
            Some(path) => Box::new(TarGzSink::new(path)?),
            None => Box::new(DirectorySink::new(output)?),
        };
        let mut audit = audit_path
            .map(|path| std::fs::File::create(path).map(BufWriter::new))
            .transpose()?;
        if let Some(out) = audit.as_mut() {
            writeln!(
                out,
                "class\treference\tquery\tstrand\tref_start\tquery_start\tspan\tscore\tframe"
            )?;
        }
        Ok(Emitter {
            sink: Some(sink),
            part: Partitioner::default(),
            diagonal,
            partition_ms: 0.0,
            format_ms: 0.0,
            archive_ms: 0.0,
            files: 0,
            bytes_in: 0,
            audit,
            gate: None,
            pending_output: None,
            pending_tarball: None,
            pending_audit: None,
        })
    }

    /// Gated counterpart of [`Emitter::new_at`] for `run --index`: no file or
    /// directory is created here. The sink (and the audit file) are created on
    /// the first [`Emitter::emit_unit`], after the gate opens, so a failed
    /// background verification leaves no `.segments` file, archive or dump.
    pub(crate) fn new_gated(
        output: &std::path::Path,
        tarball: Option<&std::path::Path>,
        diagonal: bool,
        audit_path: Option<&std::path::Path>,
        gate: VerifyGate,
    ) -> Self {
        Emitter {
            sink: None,
            part: Partitioner::default(),
            diagonal,
            partition_ms: 0.0,
            format_ms: 0.0,
            archive_ms: 0.0,
            files: 0,
            bytes_in: 0,
            audit: None,
            gate: Some(gate),
            pending_output: Some(output.to_path_buf()),
            pending_tarball: tarball.map(|p| p.to_path_buf()),
            pending_audit: audit_path.map(|p| p.to_path_buf()),
        }
    }

    /// Joins the output gate and creates the deferred sink on the gated path.
    /// A failed verification propagates the verifier's error before any sink
    /// write (or file creation). The eager path already holds its sink.
    fn ensure_sink(&mut self) -> Fallible<()> {
        if self.sink.is_some() {
            return Ok(());
        }
        let gate = self
            .gate
            .clone()
            .expect("deferred emitter sink without a gate");
        gate.wait()
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        let output = self
            .pending_output
            .take()
            .expect("deferred emitter sink without an output");
        let tarball = self.pending_tarball.take();
        let sink: Box<dyn OutputSink> = match tarball.as_deref() {
            Some(path) => Box::new(TarGzSink::new(path)?),
            None => Box::new(DirectorySink::new(&output)?),
        };
        self.sink = Some(sink);
        let mut audit = self
            .pending_audit
            .take()
            .as_deref()
            .map(|path| std::fs::File::create(path).map(BufWriter::new))
            .transpose()?;
        if let Some(out) = audit.as_mut() {
            writeln!(
                out,
                "class\treference\tquery\tstrand\tref_start\tquery_start\tspan\tscore\tframe"
            )?;
        }
        self.audit = audit;
        Ok(())
    }

    /// Emits every logical file for one reference-bin × query-bin work unit.
    /// `ref_bin`/`query_bin` become KegAlign's block indices in the filename;
    /// coordinates stay chromosome-relative via the bin-local `Chr` tables.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_unit(
        &mut self,
        ref_bin: u32,
        query_bin: u32,
        ref_chrs: &[Chr],
        query_chrs: &[Chr],
        rc_chrs: &[Chr],
        pass: &Pass,
    ) -> Fallible<()> {
        // Output gate: nothing is written before the background reference
        // verification passes (no-op on the eager path).
        self.ensure_sink()?;
        if let Some(out) = self.audit.as_mut() {
            for &(strand, accepted) in &pass.audit {
                let q_chrs = if strand == '-' { rc_chrs } else { query_chrs };
                let rec = hsp::record(&accepted.hsp, ref_chrs, q_chrs);
                writeln!(
                    out,
                    "{}\t{}\t{}\t{strand}\t{}\t{}\t{}\t{}\toriented",
                    if accepted.common { "common" } else { "rare" },
                    ref_chrs[rec.r_chr as usize].name,
                    q_chrs[rec.q_chr as usize].name,
                    rec.r_start - 1,
                    rec.q_start - 1,
                    accepted.hsp.len as usize + 1,
                    rec.score,
                )?;
            }
        }
        for (n, (fw, rc)) in pass.intervals.iter().enumerate() {
            // `segment_printer.cpp` names files by 1-based interval index,
            // query block index and reference block index.
            let base = format!("tmp{}.block{}.r{}", n + 1, query_bin, ref_bin);
            for (hsps, q_chrs, strand) in [(fw, query_chrs, '+'), (rc, rc_chrs, '-')] {
                if hsps.is_empty() {
                    continue;
                }
                let t = Instant::now();
                let recs = hsp::records(hsps, ref_chrs, q_chrs, strand);
                let plan = if self.diagonal {
                    self.part.plan(recs, strand)
                } else {
                    Plan::Whole(recs)
                };
                self.partition_ms += t.elapsed().as_secs_f64() * 1000.0;

                let stem = format!("{base}.{}", if strand == '-' { "minus" } else { "plus" });
                // One counter per logical file, pre-incremented, so names start
                // at `.split1` and cover both per-pair splits and skip aggregates.
                let mut ctr = 0usize;
                match plan {
                    Plan::Whole(recs) => {
                        self.files += 1;
                        self.emit_file(
                            ref_chrs,
                            q_chrs,
                            strand,
                            &recs,
                            &format!("{stem}.segments"),
                        )?;
                    }
                    Plan::Split(parts) => {
                        for chunk in &parts {
                            ctr += 1;
                            self.files += 1;
                            self.emit_file(
                                ref_chrs,
                                q_chrs,
                                strand,
                                chunk,
                                &format!("{stem}.split{ctr}.segments"),
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_file(
        &mut self,
        ref_chrs: &[Chr],
        q_chrs: &[Chr],
        strand: char,
        recs: &[hsp::Record],
        name: &str,
    ) -> Fallible<()> {
        let t = Instant::now();
        let text = hsp::render_records(recs, ref_chrs, q_chrs, strand);
        self.format_ms += t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        self.sink
            .as_mut()
            .expect("emitter sink created before its first write")
            .write_entry(name, text.as_bytes())?;
        self.archive_ms += t.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    pub(crate) fn finish(mut self, phases: &mut Phases) -> Fallible<OutputReport> {
        // A gated emitter with zero units still creates its empty output dir /
        // `-Z` archive / audit file here: the gate joins first, so nothing is
        // created when verification failed (the error propagates instead).
        // `finish` runs after the worker scope, so that join is exposed.
        if let (None, Some(gate)) = (&self.sink, &self.gate) {
            gate.wait_exposed()
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        }
        self.ensure_sink()?;
        if let Some(out) = self.audit.as_mut() {
            out.flush()?;
        }
        let sink = self
            .sink
            .take()
            .expect("emitter sink exists after ensure_sink");
        self.bytes_in = sink.bytes_in();
        let t = Instant::now();
        // Only a finished sink knows its size on disk: `-Z` still holds its last
        // gzip block and both trailers in buffers until `finish`.
        let bytes_out = sink.finish()?;
        self.archive_ms += t.elapsed().as_secs_f64() * 1000.0;
        phases.add_ms("partition", self.partition_ms);
        phases.add_ms("format", self.format_ms);
        phases.add_ms("archive", self.archive_ms);
        Ok(OutputReport {
            partition_ms: self.partition_ms,
            format_ms: self.format_ms,
            archive_ms: self.archive_ms,
            files: self.files,
            bytes_in: self.bytes_in,
            bytes_out,
        })
    }
}

/// Writes a `--dump-plan` membership table: one `side<TAB>bin<TAB>record<TAB>bp`
/// line per record, reference side first. Shared by the single-query path and
/// the batch executor, which calls it once per job at a per-job sibling path.
/// The reference side takes planner metadata (name/len), which on the
/// `--index` path comes from the MANIFEST instead of the FASTA; the query
/// side always comes from the parsed query records.
fn write_plan_dump(
    path: &std::path::Path,
    plan: &plan::Plan,
    ref_meta: &[RecordMeta],
    qry_records: &[(String, Vec<u8>)],
) -> Fallible<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for b in &plan.reference_bins {
        for &id in &b.record_ids {
            let m = &ref_meta[id as usize];
            writeln!(f, "reference\t{}\t{}\t{}", b.id, m.name, m.len)?;
        }
    }
    for b in &plan.query_bins {
        for &id in &b.record_ids {
            let (name, seq) = &qry_records[id as usize];
            writeln!(f, "query\t{}\t{name}\t{}", b.id, seq.len())?;
        }
    }
    f.flush()?;
    Ok(())
}

/// Builds the manifest `--dump-manifest` writes for a fresh (non-replay) run.
/// `executable_hash` is passed in because the batch computes it once for every
/// job, while the single-query path calls [`plan::executable_hash`] only here
/// so an ordinary run pays no hashing overhead. `ref_hash` is
/// `plan::records_hash` of the reference records, or the index MANIFEST's
/// `ref_records_hash` on the `--index` path (same value, no FASTA).
#[allow(clippy::too_many_arguments)]
fn plan_manifest(
    args: &RunArgs,
    contract: &crate::gpu::ExecutionContract,
    sub_mat: &[i32],
    res_seq: u64,
    res_qry: u64,
    ref_hash: u64,
    qry_records: &[(String, Vec<u8>)],
    plan: &plan::Plan,
    executable_hash: u64,
) -> plan::PlanManifest {
    plan::PlanManifest {
        version: plan::PlanManifest::FORMAT,
        hspz_version: env!("CARGO_PKG_VERSION").into(),
        features: plan::compiled_features(),
        max_hits: contract.max_hits,
        hsp_blocks: contract.hsp_blocks,
        seed: args.seed.clone(),
        step: args.step,
        transitions: !args.notransition,
        xdrop: args.xdrop,
        hspthresh: args.hspthresh,
        noentropy: args.noentropy,
        wga_chunk_size: args.wga_chunk_size,
        lastz_interval_size: args.lastz_interval_size,
        kegalign_bins: args.kegalign_bins,
        seq_block_size: res_seq,
        query_block_size: res_qry,
        ref_hash,
        qry_hash: plan::records_hash(qry_records),
        executable_hash,
        sub_mat: sub_mat.to_vec(),
        strand: args.strand.clone(),
        target_prefix: args.target_prefix.clone(),
        query_prefix: args.query_prefix.clone(),
        plan: plan.clone(),
    }
}

/// Writes one `--dump-manifest` file and flushes it: `BufWriter::drop`
/// discards a failed final flush, turning a truncated manifest into a
/// silently "successful" dump.
fn write_manifest_dump(path: &std::path::Path, m: &plan::PlanManifest) -> Fallible<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    m.write(&mut f)?;
    f.flush()?;
    Ok(())
}

/// Everything the `--time` footer reports after the executor returns. One
/// printer for the single-query and batch paths, so the two can never drift;
/// the callers pass the totals that apply to them.
/// Renders the `lifecycle:` footer line. A run without `--index` omits the
/// `loads` field so the line is byte-identical to pre-index HEAD; an indexed
/// run inserts `{} loads` after `{} builds`.
fn format_lifecycle_line(ref_bins: usize, units: usize, lc: &Lifecycle) -> String {
    if lc.index_loads > 0 {
        format!(
            "  lifecycle: {ref_bins} ref bins, {units} work units, {} builds, {} loads, {} engines, \
             {} ref uploads, {} query swaps",
            lc.seed_table_builds,
            lc.index_loads,
            lc.engine_creations,
            lc.reference_uploads,
            lc.query_swaps,
        )
    } else {
        format!(
            "  lifecycle: {ref_bins} ref bins, {units} work units, {} builds, {} engines, \
             {} ref uploads, {} query swaps",
            lc.seed_table_builds, lc.engine_creations, lc.reference_uploads, lc.query_swaps,
        )
    }
}
struct TimeFooter<'a> {
    phases: &'a Phases,
    wall_ms: f64,
    launches: u64,
    stage_syncs: u64,
    pipeline_syncs: u64,
    contract: &'a crate::gpu::ExecutionContract,
    ref_bins: usize,
    units: usize,
    lifecycle: &'a Lifecycle,
    uploads: u64,
    copy_stalls: u64,
    files: usize,
    bytes_in: u64,
    bytes_out: u64,
    diagonal: bool,
    host_peak_est: u64,
    est_shared: u64,
    workers: usize,
    est_prefetch: u64,
    est_no_prefetch: u64,
    host_budget: Option<u64>,
    host_status: &'a str,
    prefetch_requested: bool,
    prefetch: bool,
    est_query_ahead: u64,
    pack_ahead: bool,
    est_pairs_at_once: u64,
    pairs_at_once: bool,
}

impl TimeFooter<'_> {
    fn print(&self) {
        eprintln!(
            "\nWALL-TIME ACCOUNTING\n{}",
            self.phases.report(self.wall_ms)
        );
        eprintln!("  kernel launches: {}", self.launches);
        // The mechanism gate. `stage` waits are the ones stream
        // ordering makes unnecessary and are 0 with --async-stages.
        eprintln!(
            "  host syncs: {} stage, {} pipeline ({} per launch)",
            self.stage_syncs,
            self.pipeline_syncs,
            if self.launches > 0 {
                format!(
                    "{:.3}",
                    (self.stage_syncs + self.pipeline_syncs) as f64 / self.launches as f64
                )
            } else {
                "-".into()
            }
        );
        eprintln!(
            "  max_hits: {} (target; resolved once; pinned unless --max-hits 0)\n  hit_capacity: {} (physical; success/failure only, never output bytes)\n{}",
            self.contract.max_hits,
            self.contract.hit_capacity,
            format_lifecycle_line(self.ref_bins, self.units, self.lifecycle),
        );
        // Phase 3 mechanism: a stalled upload is one that had not finished when
        // its compute needed it, i.e. overlap that did not happen.
        eprintln!(
            "  seed uploads: {} ({} stalled{})",
            self.uploads,
            self.copy_stalls,
            if self.uploads > 0 {
                format!(
                    ", {:.2}%",
                    self.copy_stalls as f64 / self.uploads as f64 * 100.0
                )
            } else {
                String::new()
            }
        );
        eprintln!(
            "  output: {} files, {} bytes formatted, {} bytes written{}",
            self.files,
            self.bytes_in,
            self.bytes_out,
            if self.diagonal { " (-D)" } else { "" }
        );
        eprintln!("  peak RSS: {:>10} KiB", timing::peak_rss_kib());
        // The host-budget decision, in the same units as the line above so
        // validating it against measured RSS is a subtraction.
        let mib = |b: u64| b as f64 / 1048576.0;
        eprintln!(
            "  host budget: estimated peak {:.0} MiB (shared {:.0} + {} worker(s), \
             {:.0} prefetching / {:.0} not), budget {}, status {}, \
             prefetch requested {} effective {}",
            mib(self.host_peak_est),
            mib(self.est_shared),
            self.workers,
            mib(self.est_prefetch),
            mib(self.est_no_prefetch),
            self.host_budget
                .map_or("unknown".to_string(), |b| format!("{:.0} MiB", mib(b))),
            self.host_status,
            self.prefetch_requested,
            self.prefetch,
        );
        // Its own line: scripts read the last field of the one above.
        eprintln!(
            "  query packs ahead: {} ({:.0} MiB per worker, counted in the estimate when on)",
            self.pack_ahead,
            mib(self.est_query_ahead),
        );
        eprintln!(
            "  seed-table pairs at once: {} ({:.0} MiB per worker, counted in the estimate when on)",
            self.pairs_at_once,
            mib(self.est_pairs_at_once),
        );
    }
}

/// Builds the planner's metadata from raw records: `id` and `ordinal` are the
/// input index, so `bin.record_ids` indexes straight back into `records`.
pub(crate) fn record_meta(records: &[(String, Vec<u8>)]) -> Vec<RecordMeta> {
    records
        .iter()
        .enumerate()
        .map(|(i, (name, seq))| RecordMeta {
            id: i as u32,
            name: name.clone(),
            len: seq.len() as u64,
            ordinal: i as u32,
        })
        .collect()
}

/// Single-block convenience for the benchmark's output-mode timing path. A
/// single block is a 1×1 plan, so this emits one unit with bin ids 0/0 and
/// reuses the executor's `Emitter` (one output path, not two).
pub(crate) fn write_outputs(
    args: &RunArgs,
    p: &Prepared,
    pass: &Pass,
    phases: &mut Phases,
) -> Fallible<OutputReport> {
    let mut emitter = Emitter::new(args)?;
    emitter.emit_unit(0, 0, &p.reference.chrs, &p.query.chrs, &p.rc_chrs, pass)?;
    emitter.finish(phases)
}

// ---------------------------------------------------------------------------
// Multi-GPU execution (Phase 5)

/// One finished work unit on its way to the emitter.
///
/// Workers complete units in whatever order their GPU gets to them; the emitter
/// replays them by ordinal, so `-D` history, file names and tar entry order never
/// depend on completion order. `job` is the zero-based job index (always 0 on
/// the single-query path); `ordinal` is that job's original `WorkUnit.ordinal`.
struct UnitOutput {
    job: usize,
    ordinal: u32,
    reference_bin: u32,
    query_bin: u32,
    ref_chrs: Vec<Chr>,
    query_chrs: Vec<Chr>,
    rc_chrs: Vec<Chr>,
    pass: Pass,
}

/// One executed work unit for the `--time` unit ledger (round 90). GPU busy
/// is the `engine.phases.gpu_ms()` delta across the unit's own
/// `seed_and_filter_all` — no new device syncs, events resolve at the
/// existing pipeline boundaries. Shared reference setup is not charged here.
pub(crate) struct UnitLedgerRow {
    job: usize,
    ordinal: u32,
    worker: usize,
    device: usize,
    reference_bin: u32,
    query_bin: u32,
    reference_bp: u64,
    query_bp: u64,
    gpu_ms: f64,
    host_start_ms: f64,
    host_end_ms: f64,
    pack_ms: f64,
    swap_ms: f64,
    seeds: u64,
    hits: u64,
    raw_hsps: u64,
    hsps: u64,
}

/// What one worker reports at join. Everything the serial executor used to
/// accumulate inline, now per worker and summed by the caller.
#[derive(Default)]
struct WorkerReport {
    stats: Stats,
    phases: Phases,
    lifecycle: Lifecycle,
    ledger: Vec<UnitLedgerRow>,
    /// Per-job attribution of this worker's units (round 96): hit statistics
    /// and census state are drained per executed job-unit so each job's
    /// accumulators hold exactly its own units' diagnostics. The single-query
    /// caller ignores these (one job); the batch caller sums them per job
    /// across workers. `stats`/`hit_stats`/`audit` above stay the worker
    /// totals, as before.
    job_stats: Vec<Stats>,
    job_hit_stats: Vec<HitStats>,
    job_audits: Vec<Option<crate::census::SurvivorAudit>>,
    /// Wall ms since run start when this worker returned (after its last send and
    /// engine teardown) — the per-worker critical path, unlike the last unit's end.
    finished_ms: f64,
    launches: u64,
    stage_syncs: u64,
    pipeline_syncs: u64,
    uploads: u64,
    copy_stalls: u64,
    seed_table_ms: Duration,
    /// Round 72: GPU-timeline idle between stages, summed for this worker. Each worker
    /// drives one GPU, so this is that GPU's idle and therefore the per-GPU ceiling on
    /// any batch-level pipelining.
    gap_ms: f32,
    gap_n: u64,
    /// Per-pair gap totals merged across this worker's engines (round 72),
    /// plus the discarded >1,000 ms intervals (unit-transition work) as a
    /// separate count and sum so they stay visible instead of silent.
    gap_pairs: Vec<((&'static str, &'static str), f32, u64)>,
    gap_long_n: u64,
    gap_long_ms: f32,
    prefetched_ms: Duration,
    /// Round 95: standalone (non-overlapped) index-load durations, the
    /// `index load` phase. Stays zero on the build path, like
    /// `prefetched_ms` stays zero on the index path.
    index_standalone_ms: Duration,
    hit_stats: HitStats,
    audit: Option<crate::census::SurvivorAudit>,
    peak_used: usize,
}

/// `sub_mat` is the actual resolved 64-cell matrix (`scoring::build_sub_mat`
/// on this command line), compared by value: two different `--ambiguous`/
/// `--scoring` invocations that resolve to the same matrix must be allowed to
/// replay, so the text itself is never compared. Strand and both prefixes are
/// frozen too — they land in the emitted record names (`sequence::pack`'s
/// `prefix` argument), not the output filenames, so a mismatch would silently
/// change `.segments` byte content rather than fail loudly. `--seq-block-size`/
/// `--query-block-size` are deliberately not compared: the frozen plan's bin
/// membership is authoritative regardless of what this command line's B/Q
/// defaults would have produced.
fn check_manifest_params(
    m: &plan::PlanManifest,
    args: &RunArgs,
    sub_mat: &[i32],
) -> Result<(), String> {
    let mut bad = Vec::new();
    if m.seed != args.seed {
        bad.push(format!("seed {} vs {}", m.seed, args.seed));
    }
    if m.step != args.step {
        bad.push(format!("step {} vs {}", m.step, args.step));
    }
    if m.transitions == args.notransition {
        bad.push("transitions".into());
    }
    if m.xdrop != args.xdrop {
        bad.push(format!("xdrop {} vs {}", m.xdrop, args.xdrop));
    }
    if m.hspthresh != args.hspthresh {
        bad.push(format!("hspthresh {} vs {}", m.hspthresh, args.hspthresh));
    }
    if m.noentropy != args.noentropy {
        bad.push("noentropy".into());
    }
    if m.wga_chunk_size != args.wga_chunk_size {
        bad.push("wga_chunk_size".into());
    }
    if m.lastz_interval_size != args.lastz_interval_size {
        bad.push("lastz_interval_size".into());
    }
    if m.kegalign_bins != args.kegalign_bins {
        bad.push("kegalign_bins".into());
    }
    if m.sub_mat.as_slice() != sub_mat {
        bad.push("substitution matrix".into());
    }
    if m.strand != args.strand {
        bad.push(format!("strand {} vs {}", m.strand, args.strand));
    }
    if m.target_prefix != args.target_prefix {
        bad.push(format!(
            "target_prefix {:?} vs {:?}",
            m.target_prefix, args.target_prefix
        ));
    }
    if m.query_prefix != args.query_prefix {
        bad.push(format!(
            "query_prefix {:?} vs {:?}",
            m.query_prefix, args.query_prefix
        ));
    }
    // A nonzero CLI cap is an explicit pin and must agree with the frozen
    // plan; `0` (unset) silently adopts the manifest's resolved cap via
    // `ExecutionContract::from_resolved`, never a fresh device derivation.
    if args.max_hits > 0 && args.max_hits != m.max_hits {
        bad.push(format!(
            "max_hits {} vs manifest {}",
            args.max_hits, m.max_hits
        ));
    }
    if args.hsp_blocks > 0 && args.hsp_blocks != m.hsp_blocks {
        bad.push(format!(
            "hsp_blocks {} vs manifest {}",
            args.hsp_blocks, m.hsp_blocks
        ));
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "manifest parameters do not match this command line: {}",
            bad.join(", ")
        ))
    }
}

/// Layout worker count for `-B 0`: requested GPUs clamped to visible devices,
/// so one device always resolves to the default layout. `forced` (the env hook
/// below) overrides the clamp for testing the W>=2 path on a one-GPU box.
pub(crate) fn layout_workers(gpus: usize, devices: usize, forced: Option<usize>) -> usize {
    if let Some(w) = forced.filter(|&w| w >= 1) {
        return w;
    }
    gpus.max(1).min(devices.max(1))
}

/// Debug/test hook: forces the `-B 0` layout worker count without touching
/// execution (worker threads, device ids, budgets are all derived from
/// `--gpus` as before). Deliberately ungated (no `cfg`): the release binary
/// must exercise the W>=2 path on a one-GPU box, and the layout line always
/// prints when it fires, so a stray setting is visible. Invalid values are
/// ignored.
fn forced_layout_workers() -> Option<usize> {
    std::env::var("HSPZ_LAYOUT_FORCE_WORKERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&w| w >= 1)
}

/// Round 90b `HSPZ_UNIT_PARTITION` policy: unset is auto, `0` forces whole-bin,
/// `1` forces the unit partition, anything else is a startup error.
///
/// Auto partitions iff `workers >= 2` and every device the run will use
/// reports the same [`DeviceProfile`] (SM count, clock, L2). The guard exists
/// because a heterogeneous pair pays -10.8% or +12.7% depending on which
/// device got which units, so the count-balanced partition must not silently
/// turn on there. Pure over its inputs so the decision is unit-testable with
/// no env access and no device; `profiles` holds one entry per used device
/// (worker `w` runs on `w % devices`), in ordinal order.
pub(crate) fn partition_policy(
    env: Option<&str>,
    workers: usize,
    profiles: &[DeviceProfile],
) -> Result<(bool, String), String> {
    let forced = match env {
        Some("1") => Some((true, "forced by HSPZ_UNIT_PARTITION=1")),
        Some("0") => Some((false, "forced by HSPZ_UNIT_PARTITION=0")),
        Some(v) => {
            return Err(format!(
                "HSPZ_UNIT_PARTITION must be unset, 0 or 1, got {v:?}"
            ));
        }
        None => None,
    };
    if let Some((on, why)) = forced {
        return Ok((on, why.to_string()));
    }
    if workers <= 1 {
        return Ok((false, "auto: W=1".to_string()));
    }
    let first = match profiles.first() {
        Some(p) => p,
        None => return Ok((false, "auto: no device profiles".to_string())),
    };
    // Workers sharing one device gain nothing from balancing and pay the replicas.
    if workers > profiles.len() {
        return Ok((
            false,
            format!(
                "auto: {workers} workers time-slice {} device{}",
                profiles.len(),
                if profiles.len() == 1 { "" } else { "s" }
            ),
        ));
    }
    // Same class = same SM count and L2 (the architecture/model); clocks within 10%,
    // because otherwise-identical cards from different vendors report different
    // nominal boost clocks (RTX 4090: 2520-2610 MHz) and the partition is worth
    // -12% on such a pair. A same-model card that is slower under load is not
    // detectable here (HSPZ_UNIT_PARTITION=0 restores whole-bin ownership).
    let same_class = |p: &DeviceProfile| {
        p.sms == first.sms
            && p.l2_bytes == first.l2_bytes
            && (p.clock_khz - first.clock_khz).abs() * 10 <= first.clock_khz.abs()
    };
    if let Some((i, p)) = profiles.iter().enumerate().find(|(_, p)| !same_class(p)) {
        return Ok((
            false,
            format!(
                "auto: device {i} differs from device 0 ({} vs {} SMs, {} vs {} MHz, {} vs {} MiB L2)",
                p.sms,
                first.sms,
                p.clock_khz / 1000,
                first.clock_khz / 1000,
                p.l2_bytes >> 20,
                first.l2_bytes >> 20,
            ),
        ));
    }
    Ok((
        true,
        format!(
            "auto: {} matching device{} ({} SMs, {} MHz, {} MiB L2; static attributes only, clocks within 10%)",
            profiles.len(),
            if profiles.len() == 1 { "" } else { "s" },
            first.sms,
            first.clock_khz / 1000,
            first.l2_bytes >> 20,
        ),
    ))
}

/// `HSPZ_UNIT_COST`: how the unit partition weighs units.
///
/// Unset (or `bp`, the default since 2026-10-27) weighs a unit by reference bp x
/// query bp, from the plan alone, and uses the cost split only when it models at
/// least [`plan::COST_SPLIT_MARGIN_BP_PCT`]% lighter than the count split.
/// `count` is the v0.0.4 count partition, unchanged. `hits:PATH` reads a
/// `hspZ hits-estimate` table for this exact plan and weighs a unit by its seed
/// hits plus [`plan::HITS_PER_QUERY_BP`] per query bp (margin
/// [`plan::COST_SPLIT_MARGIN_HITS_PCT`]%). Only *which worker runs which unit*
/// changes: units keep their ordinals and the emitter writes them in ordinal
/// order, so output bytes do not depend on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UnitCost {
    Count,
    Bp,
    Hits(std::path::PathBuf),
}

impl UnitCost {
    fn label(&self) -> String {
        match self {
            UnitCost::Count => "count".to_string(),
            UnitCost::Bp => "bp".to_string(),
            UnitCost::Hits(p) => format!("hits:{}", p.display()),
        }
    }

    /// The modelled gain the cost split must clear for this cost source.
    fn margin_pct(&self) -> u32 {
        match self {
            UnitCost::Hits(_) => plan::COST_SPLIT_MARGIN_HITS_PCT,
            UnitCost::Count | UnitCost::Bp => plan::COST_SPLIT_MARGIN_BP_PCT,
        }
    }
}

/// Parses `HSPZ_UNIT_COST`; anything but unset, `count`, `bp` or `hits:PATH` is
/// a startup error. Unset is `bp`. Pure over its input so the decision is
/// unit-testable.
pub(crate) fn unit_cost_policy(env: Option<&str>) -> Result<UnitCost, String> {
    match env {
        Some("count") => Ok(UnitCost::Count),
        None | Some("bp") => Ok(UnitCost::Bp),
        Some(v) => match v.strip_prefix("hits:") {
            Some(path) if !path.is_empty() => Ok(UnitCost::Hits(path.into())),
            _ => Err(format!(
                "HSPZ_UNIT_COST must be unset, count, bp or hits:PATH, got {v:?}"
            )),
        },
    }
}

/// Per-bin slot costs aligned with [`build_slot_lists`] (the coordinate the
/// unit partition cuts in): reference bp x query-bin bp, or, with `hits`
/// (single job, `hits[r][q]`), the unit's hits plus
/// [`plan::HITS_PER_QUERY_BP`] per query bp.
pub(crate) fn slot_costs(
    reference_bins: &[plan::Bin],
    jobs: &[BatchJob<'_>],
    hits: Option<&[Vec<u64>]>,
) -> Vec<Vec<u64>> {
    build_slot_lists(reference_bins, jobs)
        .iter()
        .enumerate()
        .map(|(r, entries)| {
            entries
                .iter()
                .map(|e| {
                    let qbp = jobs[e.job].plan.query_bins[e.unit.query_bin as usize].total_bp;
                    match hits {
                        Some(h) => h[e.unit.reference_bin as usize][e.unit.query_bin as usize]
                            .saturating_add(qbp.saturating_mul(plan::HITS_PER_QUERY_BP)),
                        None => reference_bins[r].total_bp.saturating_mul(qbp),
                    }
                })
                .collect()
        })
        .collect()
}

/// Slot costs for `cost` on the single-query path, or `None` for
/// [`UnitCost::Count`] (the caller then runs [`plan::unit_partition`] exactly as
/// before). A `hits:PATH` table that does not describe `plan` is an error.
pub(crate) fn single_query_slot_costs(
    cost: &UnitCost,
    hits_table: Option<&str>,
    plan: &plan::Plan,
    qry_records: &[(String, Vec<u8>)],
) -> Result<Option<Vec<Vec<u64>>>, String> {
    let jobs = [BatchJob { plan, qry_records }];
    match cost {
        UnitCost::Count => Ok(None),
        UnitCost::Bp => Ok(Some(slot_costs(&plan.reference_bins, &jobs, None))),
        UnitCost::Hits(_) => {
            let hits = plan::parse_unit_hits(hits_table.unwrap_or(""), plan)
                .map_err(|e| format!("HSPZ_UNIT_COST={}: {e}", cost.label()))?;
            Ok(Some(slot_costs(&plan.reference_bins, &jobs, Some(&hits))))
        }
    }
}

/// `HSPZ_WORKER_CAP`: how many workers a multi-GPU run may start.
///
/// Unset (or `units`, the default since round 106) allows up to one worker per
/// work unit, so with more GPUs than reference bins none sits idle: hg38 x mm39
/// on eight A100s has seven bins, and the eighth worker takes the run from
/// 136.9 to 126.2 s (two reversed pairs, same bytes). `bins` keeps at most one
/// worker per reference bin, the rule before. Under `units` several workers
/// share a reference bin, each running its own slice of the bin's query units and each
/// building its own copy of the bin. It takes effect only under the unit
/// partition; whole-bin ownership cannot use more workers than bins. Output does
/// not depend on it: units keep their ordinals and are emitted in ordinal order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkerCap {
    Bins,
    Units,
}

/// Parses `HSPZ_WORKER_CAP`; anything but unset, `bins` or `units` is a startup
/// error.
pub(crate) fn worker_cap_policy(env: Option<&str>) -> Result<WorkerCap, String> {
    match env {
        None | Some("units") => Ok(WorkerCap::Units),
        Some("bins") => Ok(WorkerCap::Bins),
        Some(v) => Err(format!(
            "HSPZ_WORKER_CAP must be unset, bins or units, got {v:?}"
        )),
    }
}

/// Parses `HSPZ_QUERY_PACK_AHEAD` (round 107): unset or `1` lets a worker pack
/// its next unit's query bin on a thread while the current unit runs, if the
/// host budget has room for one more packed bin per worker; `0` packs every bin
/// when its unit starts (rollback, and the control arm of a measurement).
/// Round 126: the query bins of a run, each packed once ([`PackedBin`], both
/// strands in both alphabets) and shared by every unit and worker that runs
/// it, indexed by query bin. Before it a bin was packed again for every
/// reference visit: 42 packs of mm39's six bins against hg38, the first of
/// each visit with the card idle (5.3 s of a one-card genome). Held to the end
/// of the run, so it is on only where the host has room for all the bins
/// (`HSPZ_QUERY_PACK_CACHE=0` turns it off).
pub(crate) type PackCache = Vec<std::sync::OnceLock<std::sync::Arc<PackedBin>>>;

pub(crate) fn pack_ahead_policy(env: Option<&str>) -> Result<bool, String> {
    match env {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(format!(
            "HSPZ_QUERY_PACK_AHEAD must be unset, 0 or 1, got {v:?}"
        )),
    }
}

/// Workers for `gpus` requested over `bins` reference bins and `units` work
/// units: `min(gpus, bins)` under [`WorkerCap::Bins`], `min(gpus, units)` under
/// [`WorkerCap::Units`]; always at least 1.
pub(crate) fn capped_workers(gpus: usize, bins: usize, units: usize, cap: WorkerCap) -> usize {
    let limit = match cap {
        WorkerCap::Bins => bins,
        WorkerCap::Units => units.max(bins),
    };
    gpus.max(1).min(limit.max(1))
}

/// One stderr line recording what the cost model chose (printed only when
/// `HSPZ_UNIT_COST` is set and the unit partition is active).
fn note_unit_cost(cost: &UnitCost, cp: &plan::CostPartition) {
    let share = |x: u128| {
        if cp.total == 0 {
            0.0
        } else {
            x as f64 / cp.total as f64
        }
    };
    eprintln!(
        "note: unit cost {}: busiest worker {:.4} of the modelled total with the count split, \
         {:.4} with the cost split; using the {} split",
        cost.label(),
        share(cp.count_makespan),
        share(cp.cost_makespan),
        match cp.pick {
            plan::CostPick::Count => "count",
            plan::CostPick::Cost => "cost",
        }
    );
}

/// Whether to generate the query seed stream on the device (round 69).
///
/// The trade reverses with GPU count. On one GPU the device seeder adds ~165 s of
/// device work against a host tail that pinned async H->D already hides (r39, r51); on
/// two T4s that tail is 397 s and exposed, and moving it is worth -20.3% of wall (r68).
/// So the worker count is the whole decision. `HSPZ_DEVICE_SEEDS=0|1` overrides it,
/// which is how the device path gets exercised on a one-GPU box.
pub fn device_seeds_for(workers: usize) -> bool {
    match std::env::var("HSPZ_DEVICE_SEEDS").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => workers > 1,
    }
}

/// Warns when one indexed bin takes longer to load than a CPU rebuild would
/// (slow filesystem). The run stays exact; it may just be slower than
/// building, so staging the index onto local NVMe is suggested.
fn note_slow_index_load(dir: &std::path::Path, id: u32, dt: Duration, bytes: u64) {
    if dt.as_secs_f64() > 10.0 {
        eprintln!(
            "note: index load of bin {id} took {:.1}s ({bytes} bytes). On a network FS, stage {} \
             onto local NVMe; a CPU rebuild is ~12-16s/bin on 4 cores and may be faster here.",
            dt.as_secs_f64(),
            dir.display()
        );
    }
}

/// Packs one reference bin's records and builds its seed table — the host half
/// of a reference build. The single-query worker and the batch executor both
/// call it inline for the first bin and from the prefetch thread for the next,
/// so the two paths cannot drift.
/// Round 122: what a run asks of an engine for the transition fold
/// (`gpu::FoldRequest`), or `None` where a batch must be the plain seeds:
/// `--dump-raw` shows their order, `--hit-stats` counts by seed (as the
/// engine's census does, under which it refuses the fold itself), and the
/// `counters` build counts by them. `--paired` builds its own configuration.
fn fold_request(
    args: &RunArgs,
    shape: &Shape,
    transitions: bool,
) -> Option<crate::gpu::FoldRequest> {
    let mode = seed::fold_request();
    if mode == seed::Fold::Off
        || !transitions
        || args.dump_raw.is_some()
        || args.hit_stats
        || cfg!(feature = "counters")
    {
        return None;
    }
    let bytes_per_hit =
        plan::device_bytes_per_hit(shape.kmer_size, args.step, args.wga_chunk_size, transitions)
            .ok()?;
    Some(crate::gpu::FoldRequest {
        mask: shape.transition_mask(),
        bytes_per_hit,
        check: mode == seed::Fold::Check,
    })
}

pub(crate) fn build_ref_bin(
    rbin: &plan::Bin,
    ref_records: &[(String, Vec<u8>)],
    target_prefix: &str,
    shape: &Shape,
    step: u32,
    threads: usize,
) -> (PackedBin, SeedTable) {
    let packed = PackedBin::build(
        rbin.record_ids.iter().map(|&id| {
            let (n, s) = &ref_records[id as usize];
            (n.as_str(), s.as_slice())
        }),
        target_prefix,
        false,
    );
    let table = SeedTable::build_parallel(&packed.buf[..packed.block_len], shape, step, threads);
    (packed, table)
}

/// One batch job's borrowed inputs for the shared executor (round 96).
///
/// The single-query caller supplies exactly one job, so both paths execute
/// through the same worker machinery.
pub(crate) struct BatchJob<'a> {
    pub(crate) plan: &'a plan::Plan,
    pub(crate) qry_records: &'a [(String, Vec<u8>)],
}

/// One scheduling slot: the job index plus that job's original [`plan::WorkUnit`].
///
/// A `Visit.queries` range indexes these per reference bin (see
/// [`build_slot_lists`]); the position is a scheduling coordinate only, and
/// execution uses the carried original unit (query-bin id, ordinal) unchanged.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SlotEntry {
    pub(crate) job: usize,
    pub(crate) unit: plan::WorkUnit,
}

/// Build per-bin scheduling lists for `jobs` against `reference_bins`:
/// job-list order, then that job's original unit order within the bin.
/// Single-job input reproduces that job's ordinal order per bin.
pub(crate) fn build_slot_lists(
    reference_bins: &[plan::Bin],
    jobs: &[BatchJob<'_>],
) -> Vec<Vec<SlotEntry>> {
    let mut out: Vec<Vec<SlotEntry>> = vec![Vec::new(); reference_bins.len()];
    for (job, j) in jobs.iter().enumerate() {
        for unit in &j.plan.units {
            out[unit.reference_bin as usize].push(SlotEntry { job, unit: *unit });
        }
    }
    // Plans are reference-outer Cartesian, so each bin's entries already run
    // in that job's ordinal order; keep first-seen order (job-list order,
    // then ordinal) rather than re-sorting.
    out
}

/// Runs one worker's visits on `device`, streaming finished units to the
/// emitter (build/upload each visited reference once, reuse it
/// across its slice; no GPU is shared for performance).
///
/// This is the serial executor, parameterised by which visits it owns: with one
/// worker (or the whole-bin policy) every visit is a whole bin, which is what
/// makes `serial == multi-GPU` a property of the assignment rather than
/// of two code paths. One engine per visit, reused across the slice.
///
/// Round 96: consumes tagged work — `visits` index `slots` (per-bin
/// `(job, original unit)` entries from [`build_slot_lists`]) and packs each
/// unit's query bin from its own job's borrowed records. One unchanged
/// `seed_and_filter_all` still runs per original unit; a replica visit simply
/// builds/loads its reference bin again on its own worker. The single-query
/// caller supplies one job, whose slot lists reproduce ordinal order per bin.
#[allow(clippy::too_many_arguments)]
fn run_bins(
    device: usize,
    worker: usize,
    visits: &[plan::Visit],
    reference_bins: &[plan::Bin],
    jobs: &[BatchJob<'_>],
    slots: &[Vec<SlotEntry>],
    // The parsed reference records. `None` on the `--index` path, where every
    // visit loads its bin from the index and the bytes are unreachable (the
    // background verifier checked the FASTA instead); `Some` otherwise.
    ref_records: Option<&[(String, Vec<u8>)]>,
    shape: &Shape,
    sub_mat: &[i32],
    transitions: bool,
    args: &RunArgs,
    prefetch: bool,
    // Round 107: pack the next unit's query bin on a thread while this unit runs.
    pack_ahead: bool,
    // Round 126: the run's query bins, packed once and kept ([`PackCache`]).
    pack_cache: Option<&PackCache>,
    threads: usize,
    // Round 69: the device seeder is worth -20.3% of 2-GPU wall and a loss on one GPU,
    // so the executor decides per run rather than the build deciding once.
    device_seeds: bool,
    contract: crate::gpu::ExecutionContract,
    // Round 95: when set, each visit loads its bin from this on-disk index
    // instead of building it. `None` is the unchanged build path.
    index: Option<(&std::path::Path, &crate::index::IndexManifest)>,
    tx: &std::sync::mpsc::SyncSender<UnitOutput>,
    run_started: Instant,
) -> Fallible<WorkerReport> {
    let mut rep = WorkerReport {
        job_stats: vec![Stats::default(); jobs.len()],
        job_hit_stats: (0..jobs.len()).map(|_| HitStats::default()).collect(),
        job_audits: (0..jobs.len()).map(|_| None).collect(),
        ..Default::default()
    };
    if visits.is_empty() {
        return Ok(rep);
    }
    let t = Instant::now();
    let ctx = CudaContext::new(device)?;
    rep.phases.add("CUDA context init", t.elapsed());
    // The kernels once for this worker's context, not once per
    // reference visit (about a second each where the driver cannot cache them).
    let kernels = crate::gpu::Kernels::load(&ctx, &mut rep.phases)?;

    // A reference bin's pack + seed table is host work the GPU cannot hide: it
    // all happens before that bin's first kernel (3.0 s of a 196 s L4 multi5 run
    // on 16 CPUs, 15.4 s of the same run on 4). Build bin k+1 on a worker thread
    // while bin k's work units run, so only the first build stays exposed.
    // Execution order, bin identity and the lifecycle counts are untouched: this
    // moves *when* the data is built, not what runs or in which order.
    let mut pending: Option<(PackedBin, SeedTable)> = None;

    for (visit_index, visit) in visits.iter().enumerate() {
        let rbin = &reference_bins[visit.bin];
        let t = Instant::now();
        let (mut packed_ref, table) = match pending.take() {
            Some(built) => built,
            None => {
                if let Some((dir, manifest)) = index {
                    let t0 = Instant::now();
                    let loaded = crate::index::load_bin(dir, manifest, rbin, &args.target_prefix)?;
                    let standalone = t0.elapsed();
                    let bytes = (loaded.1.index_table.len() * 4
                        + loaded.1.pos_table.len() * 4
                        + loaded.0.enc.len()) as u64;
                    note_slow_index_load(dir, rbin.id, standalone, bytes);
                    rep.index_standalone_ms += standalone;
                    loaded
                } else {
                    build_ref_bin(
                        rbin,
                        ref_records.expect("reference records are present without --index"),
                        &args.target_prefix,
                        shape,
                        args.step,
                        threads,
                    )
                }
            }
        };
        rep.seed_table_ms += t.elapsed();
        if index.is_some() {
            rep.lifecycle.index_loads += 1;
        } else {
            rep.lifecycle.seed_table_builds += 1;
        }

        let cfg = EngineConfig {
            index_table: &table.index_table,
            pos_table: &table.pos_table,
            ref_seq: &packed_ref.enc,
            sub_mat,
            seed_size: shape.size as u32,
            xdrop: args.xdrop,
            hspthresh: args.hspthresh,
            noentropy: args.noentropy,
            // Resolved once for the run (device 0 or the frozen manifest). Not
            // re-derived from this worker's device.
            max_hits: contract.max_hits,
            hit_capacity: contract.hit_capacity,
            timing: args.time,
            hsp_blocks: contract.hsp_blocks,
            fold: fold_request(args, shape, transitions),
        };
        let mut engine = Engine::new(&ctx, &kernels, cfg, &mut rep.phases)?;
        rep.lifecycle.engine_creations += 1;
        engine.dump_raw = args.dump_raw.is_some();
        engine.device_seeds = device_seeds;
        engine.collect_hit_stats = args.hit_stats;
        engine.ask_diagonal_runs(args.diagonal_runs);
        engine.persistent_seed_buffers = !args.no_persistent_seed_buffers;
        engine.async_stages = !args.no_async_stages;

        // The device owns the tables and the encoded reference now, and nothing
        // host-side reads them again — only the bin-local `Chr` table is still
        // needed, for coordinate mapping at emit. Release the rest before the GPU
        // phase: `pos_table` alone is 4 B/bp (300 MB for a 75 Mbp bin), and it is
        // what the prefetch would otherwise hold twice.
        let ref_chrs = std::mem::take(&mut packed_ref.chrs);
        drop(packed_ref);
        drop(table);

        // The next visit *this worker owns* rides along with this visit's GPU work.
        let next_bin = visits
            .get(visit_index + 1)
            .map(|v| &reference_bins[v.bin])
            .filter(|_| prefetch);
        // Census state is drained per unit above; this re-accumulates the
        // visit's share so the per-visit report below prints what the old
        // visit-end merge printed.
        let mut visit_census: Option<crate::census::SurvivorAudit> = None;
        std::thread::scope(|scope| -> Fallible<()> {
            let prefetch = next_bin.map(|nb| {
                scope.spawn(|| -> Result<((PackedBin, SeedTable), Duration), String> {
                    let t = Instant::now();
                    if let Some((dir, manifest)) = index {
                        let loaded = crate::index::load_bin(dir, manifest, nb, &args.target_prefix)
                            .map_err(|e| e.to_string())?;
                        Ok((loaded, t.elapsed()))
                    } else {
                        Ok((
                            build_ref_bin(
                                nb,
                                ref_records.expect("reference records are present without --index"),
                                &args.target_prefix,
                                shape,
                                args.step,
                                threads,
                            ),
                            t.elapsed(),
                        ))
                    }
                })
            });

            // Tagged work: this visit's slot range indexes the bin's
            // `(job, original unit)` scheduling list. One unchanged
            // `seed_and_filter_all` runs per original unit, packed from its
            // own job's records; the slot position itself never becomes a
            // query-bin id. Single-job slot lists run in ordinal order, so
            // the single-query path executes exactly as before.
            // A query bin's pack (both strands, both alphabets) is host work the
            // GPU cannot hide if it happens between two units. With prefetch on,
            // the next unit's bin is packed on a thread while this unit runs, so
            // only the first pack of a visit stays exposed; one more packed query
            // bin is alive meanwhile, which the host budget counts.
            let pack_query = |slot: usize| -> (std::sync::Arc<PackedBin>, Duration) {
                let entry = &slots[visit.bin][slot];
                let job_input = &jobs[entry.job];
                let qbin = &job_input.plan.query_bins[entry.unit.query_bin as usize];
                let t = Instant::now();
                let build = || {
                    std::sync::Arc::new(PackedBin::build(
                        qbin.record_ids.iter().map(|&id| {
                            let (n, s) = &job_input.qry_records[id as usize];
                            (n.as_str(), s.as_slice())
                        }),
                        &args.query_prefix,
                        true,
                    ))
                };
                // A pack depends on the query bin alone, and every reference
                // visit runs the same query bins: with the cache each is
                // packed once in the run, by whoever asks first (a second
                // asker waits for that pack instead of making its own).
                let packed = match pack_cache.and_then(|c| c.get(entry.unit.query_bin as usize)) {
                    Some(cell) => cell.get_or_init(build).clone(),
                    None => build(),
                };
                (packed, t.elapsed())
            };
            let mut packed_ahead = None;
            for slot in visit.queries.clone() {
                let entry = &slots[visit.bin][slot];
                let job_input = &jobs[entry.job];
                let unit = &entry.unit;
                let qbin = &job_input.plan.query_bins[unit.query_bin as usize];
                debug_assert_eq!(unit.reference_bin, rbin.id);
                let host_start_ms = run_started.elapsed().as_secs_f64() * 1000.0;
                let t = Instant::now();
                let packed_q = match packed_ahead.take() {
                    Some(ahead) => {
                        let ahead: std::thread::ScopedJoinHandle<
                            '_,
                            (std::sync::Arc<PackedBin>, Duration),
                        > = ahead;
                        let (packed, standalone) = ahead.join().expect("query pack panicked");
                        rep.phases
                            .add_overlapped("query pack (standalone)", standalone);
                        packed
                    }
                    None => pack_query(slot).0,
                };
                // What the unit waited for: the whole pack, or what was left of it.
                let pack_dur = t.elapsed();
                rep.phases.add("query pack", pack_dur);
                if pack_ahead && slot + 1 < visit.queries.end {
                    packed_ahead = Some(scope.spawn(move || pack_query(slot + 1)));
                }
                // Per-bin intervals + q_block_len. `intervals` is empty for a
                // block <= seed, and `q_block_len` is then never read; saturating
                // avoids the underflow the single-block path guards with an error.
                let intervals =
                    sequence::intervals(packed_q.block_len, shape.size, args.lastz_interval_size);
                let q_block_len = packed_q.block_len.saturating_sub(shape.size) as u32;

                let t = Instant::now();
                engine.swap_query(&packed_q.enc, &packed_q.enc_rc)?;
                let swap_dur = t.elapsed();
                rep.phases.add("swap_query", swap_dur);
                let qpass = QueryPass {
                    fwd: &packed_q.buf[..packed_q.block_len],
                    rc: &packed_q.rc,
                    intervals: &intervals,
                    q_block_len,
                };
                let gpu_before = engine.phases.gpu_ms();
                let pass =
                    seed_and_filter_all(&mut engine, &qpass, shape, transitions, args, threads)
                        .map_err(|e| {
                            if jobs.len() > 1 {
                                format!(
                                    "batch: job {:06} unit {} ref_bin {} query_bin {}: {e}",
                                    entry.job + 1,
                                    unit.ordinal,
                                    rbin.id,
                                    qbin.id
                                )
                            } else {
                                format!(
                                    "unit {} ref_bin {} query_bin {}: {e}",
                                    unit.ordinal, rbin.id, qbin.id
                                )
                            }
                        })?;
                let busy_ms = engine.phases.gpu_ms() - gpu_before;
                let host_end_ms = run_started.elapsed().as_secs_f64() * 1000.0;

                rep.stats.seeds += pass.stats.seeds;
                rep.stats.seed_hits += pass.stats.seed_hits;
                rep.stats.raw_hsps += pass.stats.raw_hsps;
                rep.stats.hsps += pass.stats.hsps;
                rep.job_stats[entry.job].seeds += pass.stats.seeds;
                rep.job_stats[entry.job].seed_hits += pass.stats.seed_hits;
                rep.job_stats[entry.job].raw_hsps += pass.stats.raw_hsps;
                rep.job_stats[entry.job].hsps += pass.stats.hsps;
                // Per-job diagnostic attribution (byte-neutral): drain what
                // this unit added into its job's accumulators as well as the
                // worker totals, so each job's `-D`/audit state holds exactly
                // its own units.
                if args.hit_stats {
                    let taken = std::mem::take(&mut engine.hit_stats);
                    rep.job_hit_stats[entry.job].merge(&taken);
                    rep.hit_stats.merge(&taken);
                }
                if let Some(c) = engine.census.as_mut() {
                    let taken = std::mem::take(c);
                    rep.job_audits[entry.job]
                        .get_or_insert_with(crate::census::SurvivorAudit::default)
                        .merge(&taken);
                    rep.audit
                        .get_or_insert_with(crate::census::SurvivorAudit::default)
                        .merge(&taken);
                    visit_census
                        .get_or_insert_with(crate::census::SurvivorAudit::default)
                        .merge(&taken);
                }
                rep.lifecycle.work_units_executed += 1;
                if args.time {
                    rep.ledger.push(UnitLedgerRow {
                        job: entry.job,
                        ordinal: unit.ordinal,
                        worker,
                        device,
                        reference_bin: rbin.id,
                        query_bin: qbin.id,
                        reference_bp: rbin.total_bp,
                        query_bp: qbin.total_bp,
                        gpu_ms: busy_ms,
                        host_start_ms,
                        host_end_ms,
                        pack_ms: pack_dur.as_secs_f64() * 1000.0,
                        swap_ms: swap_dur.as_secs_f64() * 1000.0,
                        seeds: pass.stats.seeds,
                        hits: pass.stats.seed_hits,
                        raw_hsps: pass.stats.raw_hsps,
                        hsps: pass.stats.hsps,
                    });
                }

                // A dead emitter means the run is already failing; propagate rather
                // than block forever on a channel nobody drains.
                tx.send(UnitOutput {
                    job: entry.job,
                    ordinal: unit.ordinal,
                    reference_bin: rbin.id,
                    query_bin: qbin.id,
                    ref_chrs: ref_chrs.clone(),
                    query_chrs: packed_q.chrs.clone(),
                    rc_chrs: packed_q.rc_chrs.clone(),
                    pass,
                })
                .map_err(|_| "emitter stopped receiving work units")?;
            }

            // Whatever is left of the prefetch after the GPU work is the exposed
            // part, and it is charged to `seed table build` like an inline build.
            if let Some(prefetch) = prefetch {
                let t = Instant::now();
                let (built, standalone) = prefetch.join().expect("reference prefetch panicked")?;
                rep.seed_table_ms += t.elapsed();
                if let Some((dir, _)) = index {
                    rep.index_standalone_ms += standalone;
                    if let Some(nb) = next_bin {
                        let bytes = (built.1.index_table.len() * 4
                            + built.1.pos_table.len() * 4
                            + built.0.enc.len()) as u64;
                        note_slow_index_load(dir, nb.id, standalone, bytes);
                    }
                } else {
                    rep.prefetched_ms += standalone;
                }
                pending = Some(built);
            }
            Ok(())
        })?;

        rep.lifecycle.reference_uploads += engine.reference_uploads();
        rep.lifecycle.query_swaps += engine.query_swaps();
        {
            let (g, n, _, _) = engine.stage_gaps();
            rep.gap_ms += g;
            rep.gap_n += n;
            for ((a, b), ms, c) in engine.gap_pairs() {
                match rep.gap_pairs.iter_mut().find(|e| e.0 == (a, b)) {
                    Some(e) => {
                        e.1 += ms;
                        e.2 += c;
                    }
                    None => rep.gap_pairs.push(((a, b), ms, c)),
                }
            }
            let (ln, lms) = engine.discarded_gaps();
            rep.gap_long_n += ln;
            rep.gap_long_ms += lms;
        }
        // Engine-end autotune ledger: still in Auto means the chunks ran
        // out before a decision, so say so under --time.
        engine.finish_bucket_autotune();
        rep.launches += engine.launches;
        rep.stage_syncs += engine.stage_syncs();
        rep.pipeline_syncs += engine.pipeline_syncs();
        let (u, st) = engine.seed_copy_stats();
        rep.uploads += u;
        rep.copy_stalls += st;
        rep.peak_used = rep.peak_used.max(engine.peak_used);
        // Hit statistics and census state were already drained per executed
        // unit into the worker totals and that job's accumulators above, so
        // the engine holds nothing here; the per-visit census report prints
        // the re-accumulated visit share instead.
        if engine.census.is_some() {
            eprintln!(
                "\n(reference bin) {}",
                visit_census.unwrap_or_default().report()
            );
        }
        rep.phases.merge(&engine.phases);
        #[cfg(feature = "counters")]
        {
            eprintln!(
                "\nFIND_HSPS COUNTERS (reference bin {})\n{}",
                rbin.id,
                engine.hsp_stats.report()
            );
            eprintln!(
                "\nRAW HSP PROVENANCE (reference bin {})\n{}",
                rbin.id,
                engine.groups.report()
            );
            let share = std::env::var("HSPZ_FIND_HSPS_SHARE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.55);
            eprintln!(
                "\nDIAGONAL STRUCTURE / REPEATED WORK\n{}",
                engine.hsp_stats.diagonal_report(share)
            );
        }
    }
    rep.finished_ms = run_started.elapsed().as_secs_f64() * 1000.0;
    Ok(rep)
}

// ---------------------------------------------------------------------------
// run

pub(crate) fn run(args: &RunArgs, pre_main_ms: f64, started: Instant) -> Fallible<Stats> {
    // A 2bit input is decoded on the run's threads.
    crate::sequence::set_reader_threads(resolve_threads(args.threads));
    if args.paired {
        return crate::paired::run(args, pre_main_ms, started);
    }
    // Round 90b gate, read once here and validated before the `--cpu-only`
    // branch returns (a bad value is a startup error there too). The auto arm
    // is resolved with the other scheduling decisions below, where W and the
    // per-device profiles are known; until then the env value is just carried.
    let unit_env = std::env::var("HSPZ_UNIT_PARTITION").ok();
    partition_policy(unit_env.as_deref(), 1, &[])?;
    // `HSPZ_UNIT_COST` is validated here too, so a bad value fails at startup.
    let unit_cost_env = std::env::var("HSPZ_UNIT_COST").ok();
    let unit_cost = unit_cost_policy(unit_cost_env.as_deref())?;
    let worker_cap = worker_cap_policy(std::env::var("HSPZ_WORKER_CAP").ok().as_deref())?;
    // Round 95: `--index` replaces only the reference-table producer. It needs
    // the planner's bins, so the automatic layout (device-dependent) and the
    // GPU-free path both reject it up front.
    if args.index.is_some() {
        if args.cpu_only {
            return Err("--index is not supported with --cpu-only".into());
        }
        if args.seq_block_size == 0 {
            return Err(
                "--index rejects -B 0 (automatic layout); give -B explicitly to match the index"
                    .into(),
            );
        }
    }
    let mut phases = Phases::new();
    phases.add_ms("process startup", pre_main_ms);

    if args.cpu_only {
        return run_cpu_only(args, &mut phases, pre_main_ms, started);
    }
    if args.query_list.is_some() {
        return run_batch(args, &mut phases, pre_main_ms, started);
    }
    // A `hits:PATH` table is read now so a missing file fails before any input
    // is loaded; it is checked against the plan once the plan exists.
    let unit_hits_table = match &unit_cost {
        UnitCost::Hits(p) => Some(
            std::fs::read_to_string(p)
                .map_err(|e| format!("HSPZ_UNIT_COST: cannot read {}: {e}", p.display()))?,
        ),
        _ => None,
    };

    // Shared config, parsed once.
    let shape = Shape::parse(&args.seed)?;
    let sub_mat = scoring::build_sub_mat(&args.ambiguous, args.xdrop, args.scoring.as_deref())?;
    let transitions = !args.notransition;

    // Load the query as raw records — no block-size guard. With `--index`
    // the MANIFEST supplies the reference records for planning, so the FASTA
    // is never read on the foreground path: it is verified against the index
    // in the background instead (or not read at all).
    let query_path = args
        .query
        .as_ref()
        .ok_or("--query is required without --query-list")?;
    // The owned reference records without `--index`; empty with it (the
    // executor's `None` says the bytes are unreachable there).
    let mut ref_records_owned: Vec<(String, Vec<u8>)> = Vec::new();
    // The preloaded index MANIFEST with `--index`, plus the background
    // verifier gate (`Some` whenever `--index` is given).
    let mut index_manifest_owned: Option<crate::index::IndexManifest> = None;
    let mut verify_gate: Option<VerifyGate> = None;
    let qry_records;
    if let Some(dir) = &args.index {
        let t = Instant::now();
        qry_records = sequence::read_records(query_path)?.1;
        phases.add("input.query", t.elapsed());
        let manifest = crate::index::load_manifest(dir)?;
        verify_gate = Some(match &args.reference {
            Some(reference) => VerifyGate::spawn(reference.clone(), dir.clone(), manifest.clone()),
            None => VerifyGate::open(),
        });
        index_manifest_owned = Some(manifest);
    } else {
        let reference = args
            .reference
            .as_ref()
            .ok_or("--reference is required without --index")?;
        // Round 107: the two inputs are read at the same time. Both must be in
        // memory before the plan exists, and neither read depends on the other;
        // a failure of the query is still the one reported first.
        let t = Instant::now();
        let (query_read, reference_read, standalone) = std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let t = Instant::now();
                (sequence::read_records(reference), t.elapsed())
            });
            let query_read = sequence::read_records(query_path);
            phases.add("input.query", t.elapsed());
            let t = Instant::now();
            let (reference_read, standalone) = reader.join().expect("reference reader panicked");
            // What the run still waited for after the query was in.
            phases.add("input.reference", t.elapsed());
            (query_read, reference_read, standalone)
        });
        phases.add_overlapped("input.reference (standalone)", standalone);
        qry_records = query_read?.1;
        ref_records_owned = reference_read?.1;
    }
    let ref_records: &[(String, Vec<u8>)] = &ref_records_owned;

    let ref_meta = match &index_manifest_owned {
        Some(manifest) => manifest.ref_record_meta(),
        None => record_meta(ref_records),
    };
    let qry_meta = record_meta(&qry_records);

    // Manifest replay: every check that does not need the GPU — format,
    // software fingerprint (now including the executable hash), input
    // hashes, command-line parameters and record topology — runs before any
    // CUDA context, fit estimation or bin indexing, so a bad replay fails
    // before it costs a context or a device probe. The loaded manifest is
    // kept so a `--dump-manifest` on a replay re-emits it unchanged rather
    // than rebuilding it from this command line's (possibly different) B/Q
    // defaults; frozen plan membership, ordinals, targets and caps stay
    // authoritative and are never replanned.
    let loaded_manifest: Option<plan::PlanManifest> = args
        .from_manifest
        .as_ref()
        .map(|path| -> Fallible<plan::PlanManifest> {
            let text = std::fs::read_to_string(path)?;
            let m = plan::PlanManifest::read(&text)?;
            m.check_software()?;
            match &index_manifest_owned {
                // With `--index` the reference identity comes from the index
                // MANIFEST (`ref_records_hash`), never the FASTA: same
                // `check_inputs` error texts, on the manifest's hashes.
                Some(index_manifest) => {
                    let rh = index_manifest.ref_records_hash();
                    if rh != m.ref_hash {
                        return Err(format!(
                            "manifest ref_hash {:016x} != this node's {:016x}",
                            m.ref_hash, rh
                        )
                        .into());
                    }
                    let qh = plan::records_hash(&qry_records);
                    if qh != m.qry_hash {
                        return Err(format!(
                            "manifest qry_hash {:016x} != this node's {:016x}",
                            m.qry_hash, qh
                        )
                        .into());
                    }
                }
                None => {
                    m.check_inputs(ref_records, &qry_records)?;
                }
            }
            check_manifest_params(&m, args, &sub_mat)?;
            m.validate_records(&ref_meta, &qry_meta)?;
            Ok(m)
        })
        .transpose()?;

    let t = Instant::now();
    let ctx = CudaContext::new(0)?;
    phases.add("CUDA context init", t.elapsed());

    let t = Instant::now();
    let devices = crate::gpu::device_count().max(1);
    let probe = args.gpus.max(1).min(devices);
    // Held to the end of the run, so that each worker finds its device's
    // context alive instead of building it again. They are opened after the
    // inputs are in memory. Opening them on a thread during the read was
    // tried: in some sessions the read beside it took a second longer and the
    // wall did not move, in others it was worth about 1% at eight cards, and
    // on one card it cost 0.2 s. Not enough for the exception it needs to "a
    // bad replay fails before it costs a context".
    let (_devices_open, free) = crate::gpu::open_devices(probe)?;
    // `min(gpus, n_records)` overcharges when the plan has fewer bins than records;
    // tighten it only if that is ever measured to reject a run that would have fit.
    // HSPZ_WORKER_CAP=units may start up to `--gpus` workers, so the budget assumes that many.
    let workers_upper = match worker_cap {
        WorkerCap::Bins => args.gpus.max(1).min(ref_meta.len().max(1)),
        WorkerCap::Units => args.gpus.max(1),
    };
    let budget = plan::worker_device_budget(free, workers_upper, devices);
    // `-B 0` is the automatic layout, resolved here before planning. It needs
    // LPT bins, so `--kegalign-bins` (sequential fill) is rejected in every
    // mode, including replay, where `-B` itself is otherwise ignored.
    if args.seq_block_size == 0 && args.kegalign_bins {
        return Err(plan::AUTO_KEGALIGN_ERROR.into());
    }
    let (plan, _worst, mut contract, res_seq, res_qry) = if let Some(m) = &loaded_manifest {
        let worst = m.check_fit(budget, shape.kmer_size)?;
        let contract = crate::gpu::ExecutionContract::from_resolved(m.max_hits, m.hsp_blocks);
        (
            m.plan.clone(),
            worst,
            contract,
            m.seq_block_size,
            m.query_block_size,
        )
    } else {
        let contract = crate::gpu::ExecutionContract::resolve(&ctx, args.max_hits, args.hsp_blocks);
        if args.seq_block_size == 0 {
            let w = layout_workers(args.gpus, devices, forced_layout_workers());
            if w <= 1 {
                // Trivial resolution: exactly today's default call, so a
                // one-worker `-B 0` run is byte-identical to `-B 500000000`.
                let q = args
                    .query_block_size
                    .map(u64::from)
                    .unwrap_or(plan::DEFAULT_BLOCK_TARGET);
                let (plan, worst) = plan::plan_within_budget(
                    &ref_meta,
                    &qry_meta,
                    plan::DEFAULT_BLOCK_TARGET,
                    q,
                    budget,
                    shape.kmer_size,
                    args.step,
                    contract.max_hits,
                    args.kegalign_bins,
                    args.wga_chunk_size,
                    transitions,
                )?;
                (plan, worst, contract, plan::DEFAULT_BLOCK_TARGET, q)
            } else {
                let auto = plan::auto_layout(
                    &ref_meta,
                    &qry_meta,
                    w,
                    args.gpus.max(1).min(ref_meta.len().max(1)),
                    budget,
                    timing::available_host_bytes().map(|b| b * 9 / 10),
                    args.query_block_size.map(u64::from),
                    &plan::AutoCtx {
                        kmer_size: shape.kmer_size,
                        step: args.step,
                        max_hits: contract.max_hits,
                        wga_chunk_size: args.wga_chunk_size,
                        transitions,
                        threads: resolve_threads(args.threads),
                        max_seeds: seed::max_seeds(args.wga_chunk_size, &shape, transitions),
                    },
                )?;
                match auto.fell_back {
                    Some((r, q)) => eprintln!(
                        "layout: auto W={w} -> default --seq-block-size {} --query-block-size {} \
                         (candidate R={r} Q={q} did not fit the device budget)",
                        plan::DEFAULT_BLOCK_TARGET,
                        plan::DEFAULT_BLOCK_TARGET
                    ),
                    None => eprintln!(
                        "{}",
                        plan::auto_layout_line(w, auto.seq_target, auto.query_target, &auto.plan)
                    ),
                }
                let (seq, qry) = (auto.seq_target, auto.query_target);
                (auto.plan, 0, contract, seq, qry)
            }
        } else {
            let q_target = args
                .query_block_size
                .map(u64::from)
                .unwrap_or(args.seq_block_size as u64);
            let (plan, worst) = plan::plan_within_budget(
                &ref_meta,
                &qry_meta,
                args.seq_block_size as u64,
                q_target,
                budget,
                shape.kmer_size,
                args.step,
                contract.max_hits,
                args.kegalign_bins,
                args.wga_chunk_size,
                transitions,
            )?;
            (plan, worst, contract, args.seq_block_size as u64, q_target)
        }
    };
    // Physical capacity from the frozen/chosen plan at H under the same
    // per-worker budget; never replans. Clamped to the kernel-safe ceiling.
    {
        let candidate = plan::max_hit_capacity(
            &plan,
            budget,
            shape.kmer_size,
            args.step,
            contract.max_hits,
            args.wga_chunk_size,
            transitions,
        )?;
        contract.hit_capacity =
            crate::gpu::clamp_hit_capacity(contract.max_hits, candidate, contract.hsp_blocks)?;
    }
    phases.add("plan", t.elapsed());

    // Round 95: `--index` does not change the planner. The plan above is
    // authoritative; its reference bins must equal the index's, or the run
    // errors here naming the mismatch, before any CUDA upload. `res_seq` is
    // the resolved target (the frozen manifest's on replay, where the CLI
    // default is meaningless). The MANIFEST was loaded before planning; only
    // the FASTA-free half runs here, while the FASTA half runs in the
    // background verifier. This check runs before the dumps below so an
    // incompatible index fails fast and leaves no dump behind (as in batch).
    let index_ctx: Option<(PathBuf, crate::index::IndexManifest)> = match &args.index {
        Some(dir) => {
            let manifest = index_manifest_owned
                .take()
                .expect("index manifest preloaded");
            crate::index::check_run_fasta_free(dir, &manifest, args, res_seq, &plan)?;
            Some((dir.clone(), manifest))
        }
        None => None,
    };

    // Output gate: every file below is created only after the background
    // reference verification passes (no-op without `--index`).
    let dump_gate = |gate: &Option<VerifyGate>| -> Fallible<()> {
        if let Some(g) = gate {
            g.wait_exposed()
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        }
        Ok(())
    };
    if let Some(path) = &args.dump_plan {
        dump_gate(&verify_gate)?;
        write_plan_dump(path, &plan, &ref_meta, &qry_records)?;
    }
    if let Some(path) = &args.dump_manifest {
        dump_gate(&verify_gate)?;
        match &loaded_manifest {
            // Replay + dump: re-emit exactly what was loaded and validated,
            // never a reconstruction from this run's B/Q CLI defaults.
            Some(m) => write_manifest_dump(path, m)?,
            None => {
                // Fresh dump only: this is the one place `plan::executable_hash`
                // runs, so an ordinary run pays no hashing overhead. The
                // reference identity is the FASTA's hash, or the index
                // MANIFEST's `ref_records_hash` on the `--index` path.
                let ref_hash = match &index_ctx {
                    Some((_, manifest)) => manifest.ref_records_hash(),
                    None => plan::records_hash(ref_records),
                };
                let m = plan_manifest(
                    args,
                    &contract,
                    &sub_mat,
                    res_seq,
                    res_qry,
                    ref_hash,
                    &qry_records,
                    &plan,
                    plan::executable_hash()?,
                );
                write_manifest_dump(path, &m)?;
            }
        }
    }

    let index_ref = index_ctx.as_ref().map(|(d, m)| (d.as_path(), m));
    if let Some((dir, manifest)) = &index_ctx {
        let (n_bins, seq, seed, step) = manifest.run_summary();
        eprintln!(
            "index: using {} ({n_bins} bins, seq-block-size {seq}, seed {seed} step {step})",
            dir.display(),
        );
    }

    // Reference bins to workers, deterministic LPT (whole-bin), or the
    // round-90 unit partition. `cost(R) = reference_bp x total_query_bp` is
    // monotone in the bin's own bp — LPT on `total_bp` is the same schedule with
    // less arithmetic (plan::assign_bins). W = 1 always takes today's path.
    let devices = crate::gpu::device_count().max(1);
    let bin_workers = capped_workers(args.gpus, plan.reference_bins.len(), 0, WorkerCap::Bins);
    let mut workers = capped_workers(
        args.gpus,
        plan.reference_bins.len(),
        plan.units.len(),
        worker_cap,
    );
    // Round 90b: query each device the run will use (worker `w` maps to
    // `w % devices`, so the used ordinals are `0..min(workers, devices)`) once,
    // before any worker spawns. Only auto needs the profiles; a forced value
    // short-circuits in `partition_policy` without them.
    let profiles: Vec<DeviceProfile> = if unit_env.is_none() && workers > 1 {
        (0..workers.min(devices))
            .map(|d| crate::gpu::device_profile(d as i32))
            .collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let (unit_enabled, reason) = partition_policy(unit_env.as_deref(), workers, &profiles)?;
    let use_units = unit_enabled && workers > 1;
    if !use_units && workers > bin_workers {
        // Only a request by name is worth a line; the default just falls back.
        if std::env::var("HSPZ_WORKER_CAP").is_ok() {
            eprintln!(
                "note: HSPZ_WORKER_CAP=units has no effect: the whole-bin policy is in use \
                 ({bin_workers} worker(s), one per reference bin)"
            );
        }
        workers = bin_workers;
    } else if workers > bin_workers {
        eprintln!(
            "note: {workers} workers over {} reference bins: workers share bins, each with its \
             own copy (HSPZ_WORKER_CAP=bins keeps one worker per bin)",
            plan.reference_bins.len()
        );
    }
    if !use_units && workers > 1 && unit_cost_env.is_some() && unit_cost != UnitCost::Count {
        eprintln!(
            "note: HSPZ_UNIT_COST={} has no effect: the whole-bin policy is in use",
            unit_cost.label()
        );
    }
    let part: Vec<Vec<plan::Visit>> = if use_units {
        match single_query_slot_costs(&unit_cost, unit_hits_table.as_deref(), &plan, &qry_records)?
        {
            // Unset / `count`: the v0.0.4 call, unchanged.
            None => plan::unit_partition(&plan, workers),
            Some(costs) => {
                let cp = plan::cost_unit_partition(
                    &plan.reference_bins,
                    &costs,
                    workers,
                    unit_cost.margin_pct(),
                );
                note_unit_cost(&unit_cost, &cp);
                cp.visits
            }
        }
    } else {
        let q = plan.query_bins.len();
        plan::assign_bins(&plan.reference_bins, workers)
            .into_iter()
            .map(|bins| {
                bins.into_iter()
                    .map(|id| plan::Visit {
                        bin: id as usize,
                        queries: 0..q,
                    })
                    .collect()
            })
            .collect()
    };
    // Distinct reference bins per worker: the host peak counts one bin build at
    // a time, never multiplied by the replica count.
    let visit_bins: Vec<Vec<u32>> = part
        .iter()
        .map(|visits| {
            let mut bins: Vec<u32> = visits.iter().map(|t| t.bin as u32).collect();
            bins.sort_unstable();
            bins.dedup();
            bins
        })
        .collect();
    let total_visits: usize = part.iter().map(Vec::len).sum();
    eprintln!(
        "schedule: policy={} W={workers} visits={total_visits} extra_replicas={} ({reason})",
        if use_units {
            "unit-partition"
        } else {
            "whole-bin"
        },
        total_visits.saturating_sub(plan.reference_bins.len())
    );
    for (x, visits) in part.iter().enumerate() {
        let units: usize = visits.iter().map(|t| t.queries.len()).sum();
        let desc = visits
            .iter()
            .map(|t| format!("R{}[{}..{})", t.bin, t.queries.start, t.queries.end))
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "schedule: worker {x} device {}: {desc} units={units} visits={}",
            x % devices,
            visits.len()
        );
    }
    eprintln!(
        "schedule: device mapping: {}",
        (0..workers)
            .map(|x| format!("worker{x}->device{}", x % devices))
            .collect::<Vec<_>>()
            .join(" ")
    );
    if workers > devices {
        eprintln!(
            "note: {workers} workers over {devices} device(s) — they time-slice one GPU. \
             That is a correctness configuration, not a performance one."
        );
    }

    // Phase 1: host-memory preflight. The GPU preflight only sized the device
    // side; here we size host RAM for `workers` each building their own
    // (prefetched) reference state, falling back to no-prefetch before failing.
    // Runs after plan_within_budget so it sees the accepted (possibly shrunk)
    // bin set.
    let ref_bp_total: u64 = ref_meta.iter().map(|r| r.len).sum();
    let qry_bp_total: u64 = qry_meta.iter().map(|r| r.len).sum();
    let est = plan::host_estimate(
        &plan,
        ref_bp_total,
        qry_bp_total,
        shape.kmer_size,
        args.step,
        resolve_threads(args.threads),
        seed::max_seeds(args.wga_chunk_size, &shape, transitions),
    );
    // Never budget to 100% — reserve 10% for runtime/allocator/output
    // overhead the model does not see.
    let prefetch_requested = !args.no_ref_prefetch;
    let mut prefetch = prefetch_requested;
    let mut host_budget = None;
    let mut host_status = "unknown (no cgroup/meminfo reading)";
    if let Some(available) = timing::available_host_bytes().map(|b| b * 9 / 10) {
        host_budget = Some(available);
        let fits = plan::host_preflight(&est, &visit_bins, available)?;
        host_status = if fits {
            "fits with prefetch"
        } else {
            "fits without prefetch"
        };
        if prefetch && !fits {
            eprintln!("note: host preflight disabled reference prefetch for {workers} worker(s)");
        }
        prefetch &= fits;
    }
    let pack_ahead = pack_ahead_policy(std::env::var("HSPZ_QUERY_PACK_AHEAD").ok().as_deref())?
        && plan::host_query_ahead(&est, &visit_bins, prefetch, host_budget);
    // Refuse a bad value here, before any unit runs; each pass resolves the count
    // for its own slot size.
    seed_producers(std::env::var("HSPZ_SEED_PRODUCERS").ok().as_deref(), 1, 1)?;
    // The estimate that the decision was made on, so a run can be checked
    // against its own measured RSS without re-deriving the model.
    // The last rung: all the pairs of a reference build at once.
    let pairs_at_once = seed::set_pairs_at_once(plan::host_pairs_at_once(
        &est,
        &visit_bins,
        prefetch,
        pack_ahead,
        host_budget,
    ));
    // Round 126: every query bin packed once and kept, where the host has room
    // for all of them beside everything above (each counted at the largest
    // bin's size, and on top of the bins the workers are already counted with).
    let pack_cache_bytes = plan.query_bins.len() as u64 * est.query_ahead;
    let pack_cache: Option<PackCache> = (pack_ahead
        && std::env::var("HSPZ_QUERY_PACK_CACHE").as_deref() != Ok("0")
        && host_budget.is_none_or(|a| {
            plan::host_peak(&est, &visit_bins, prefetch)
                + plan::host_query_ahead_bytes(&est, &visit_bins)
                + if pairs_at_once {
                    plan::host_pairs_at_once_bytes(&est, &visit_bins)
                } else {
                    0
                }
                + pack_cache_bytes
                <= a
        }))
    .then(|| {
        (0..plan.query_bins.len())
            .map(|_| std::sync::OnceLock::new())
            .collect()
    });
    let host_peak_est = plan::host_peak(&est, &visit_bins, prefetch)
        + if pack_cache.is_some() {
            pack_cache_bytes
        } else {
            0
        }
        + if pack_ahead {
            plan::host_query_ahead_bytes(&est, &visit_bins)
        } else {
            0
        }
        + if pairs_at_once {
            plan::host_pairs_at_once_bytes(&est, &visit_bins)
        } else {
            0
        };

    // The gated emitter creates no file or directory until the background
    // verification passes (first emit); the eager path is unchanged.
    let mut emitter = match &verify_gate {
        Some(gate) => Emitter::new_gated(
            &args.output,
            tarball_path(args).as_deref(),
            args.diagonal_partition,
            crate::census::SurvivorAudit::dump_path().as_deref(),
            gate.clone(),
        ),
        None => Emitter::new(args)?,
    };
    let mut raw_all: Vec<(char, Vec<SegmentPair>)> = Vec::new();
    // The emitter consumes units strictly in `WorkUnit.ordinal` order, so
    // `-D` history, file names and tar entry order never depend on which GPU
    // finished first. Workers push completed units into a bounded channel; the
    // main thread replays them in order, buffering whatever arrives early.
    // The thread budget is the machine's, not each worker's: `--threads` (or the
    // available parallelism) is divided once here. Resolving it inside every worker
    // gave a 2-GPU run 2x the host threads it asked for, which is exactly the
    // CPU starvation a small box would then be blamed for (Kaggle plan, amendment A).
    let per_worker = (resolve_threads(args.threads) / workers).max(1);
    // Round 68 measured the device seeder at -20.3% of 2-GPU wall and round 51 measured
    // the 1-GPU case as already hidden, so the worker count is the whole decision.
    // `HSPZ_DEVICE_SEEDS=0|1` overrides it, which is how the 1-GPU path gets tested.
    let device_seeds = device_seeds_for(workers);
    if device_seeds {
        eprintln!("note: generating query seeds on the device ({workers} workers)");
    }
    if workers > 1 {
        eprintln!(
            "note: {} host thread(s) per worker ({} workers)",
            per_worker, workers
        );
    }

    let (tx, rx) = std::sync::mpsc::sync_channel::<UnitOutput>(2 * workers);
    // Round 96: the single-query caller supplies one job to the shared
    // executor; its slot lists reproduce ordinal order per bin.
    let single_jobs = [BatchJob {
        plan: &plan,
        qry_records: &qry_records,
    }];
    let single_slots = build_slot_lists(&plan.reference_bins, &single_jobs);
    // With `--index` every visit loads its bin; the FASTA bytes are
    // unreachable, so the workers get `None` (the background verifier checked
    // the file instead).
    let ref_records_opt: Option<&[(String, Vec<u8>)]> = if index_ref.is_some() {
        None
    } else {
        Some(ref_records)
    };
    let reports = std::thread::scope(|scope| -> Fallible<Vec<WorkerReport>> {
        let mut handles = Vec::new();
        for (w, visits) in part.iter().enumerate() {
            let tx = tx.clone();
            let (reference_bins, jobs, slots, ref_records, shape, sub_mat) = (
                &plan.reference_bins,
                &single_jobs[..],
                &single_slots,
                ref_records_opt,
                &shape,
                &sub_mat,
            );
            // `Box<dyn Error>` is not `Send`, so a worker reports failure as a
            // string and the caller turns it back into an error.
            let pack_cache = pack_cache.as_ref();
            handles.push(scope.spawn(move || {
                run_bins(
                    w % devices,
                    w,
                    visits,
                    reference_bins,
                    jobs,
                    slots,
                    ref_records,
                    shape,
                    sub_mat,
                    transitions,
                    args,
                    prefetch,
                    pack_ahead,
                    pack_cache,
                    per_worker,
                    device_seeds,
                    contract,
                    index_ref,
                    &tx,
                    started,
                )
                .map_err(|e| e.to_string())
            }));
        }
        drop(tx);

        let mut buffered: std::collections::BTreeMap<u32, UnitOutput> =
            std::collections::BTreeMap::new();
        let mut next = 0u32;
        for unit in rx {
            debug_assert_eq!(unit.job, 0, "single-query path carries one job");
            let ord = unit.ordinal;
            // The ordinal alone is not identity: the unit must be the plan's unit.
            let pu = plan.units.get(ord as usize).ok_or_else(|| {
                format!(
                    "work unit ordinal {ord} is outside the plan ({} units)",
                    plan.units.len()
                )
            })?;
            if (pu.reference_bin, pu.query_bin) != (unit.reference_bin, unit.query_bin) {
                return Err(format!(
                    "work unit ordinal {ord} arrived as R{} Q{} but the plan has R{} Q{}",
                    unit.reference_bin, unit.query_bin, pu.reference_bin, pu.query_bin
                )
                .into());
            }
            if ord < next || buffered.insert(ord, unit).is_some() {
                return Err(format!("duplicate work unit ordinal {ord} from a worker").into());
            }
            while let Some(u) = buffered.remove(&next) {
                emitter.emit_unit(
                    u.reference_bin,
                    u.query_bin,
                    &u.ref_chrs,
                    &u.query_chrs,
                    &u.rc_chrs,
                    &u.pass,
                )?;
                if args.dump_raw.is_some() {
                    raw_all.extend_from_slice(&u.pass.raw);
                }
                next += 1;
            }
        }
        let mut out = Vec::new();
        for h in handles {
            out.push(h.join().expect("gpu worker panicked")?);
        }
        // Join first so a worker's own error (OOM, CUDA failure) is reported
        // instead of the completeness check it also trips (codex review, round 90).
        if !buffered.is_empty() {
            return Err(format!(
                "emitter has {} unit(s) it can never reach: expected ordinal {next}, \
                 hold {:?} — a worker died without sending",
                buffered.len(),
                buffered.keys().collect::<Vec<_>>()
            )
            .into());
        }
        if next != plan.units.len() as u32 {
            return Err(format!(
                "emitter reached ordinal {next} of {} work units — a unit ran twice or never",
                plan.units.len()
            )
            .into());
        }
        Ok(out)
    })?;

    // Round 70: per-worker load, because the aggregate cannot show imbalance. Units are
    // assigned by reference bin, and a bin count that does not divide the worker count
    // leaves one worker holding the tail while the others idle — 7 bins over 2 workers is
    // 4/3, over 4 workers 2/2/2/1. The wall is set by the slowest worker, so the spread
    // here is the ceiling on any further multi-GPU scaling.
    if workers > 1 {
        let busy: Vec<f64> = reports.iter().map(|r| r.phases.gpu_ms()).collect();
        let units: Vec<u32> = reports
            .iter()
            .map(|r| r.lifecycle.work_units_executed)
            .collect();
        let (lo, hi) = (
            busy.iter().cloned().fold(f64::MAX, f64::min),
            busy.iter().cloned().fold(0.0, f64::max),
        );
        let gaps: Vec<f32> = reports.iter().map(|r| r.gap_ms).collect();
        let gapn: Vec<u64> = reports.iter().map(|r| r.gap_n).collect();
        eprintln!("note: per-worker stage-gap ms {gaps:?} over {gapn:?} pairs");
        eprintln!(
            "note: per-worker gpu-busy ms {busy:?} over units {units:?}; \
             spread {:.1}% of the busiest worker",
            if hi > 0.0 {
                100.0 * (hi - lo) / hi
            } else {
                0.0
            }
        );
    }
    // Residual attribution: per-worker notes that keep every existing line
    // above unchanged (cycle-4/5 report scripts still parse). Printed under
    // --time for any worker count, so a single-worker run still shows them.
    if args.time {
        let pairs: Vec<String> = reports
            .iter()
            .map(|r| {
                let mut v = r.gap_pairs.clone();
                v.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top: Vec<String> = v
                    .iter()
                    .take(5)
                    .map(|((a, b), ms, n)| format!("({a}->{b}, {ms:.1}, {n})"))
                    .collect();
                format!("[{}]", top.join(", "))
            })
            .collect();
        eprintln!("note: per-worker gap pairs: {pairs:?}");
        let long_n: Vec<u64> = reports.iter().map(|r| r.gap_long_n).collect();
        let long_ms: Vec<f32> = reports.iter().map(|r| r.gap_long_ms).collect();
        eprintln!("note: per-worker long transitions: n={long_n:?} sum={long_ms:?} ms");
        let qp: Vec<f64> = reports.iter().map(|r| r.phases.ms("query pack")).collect();
        let sq: Vec<f64> = reports.iter().map(|r| r.phases.ms("swap_query")).collect();
        let cp: Vec<f64> = reports
            .iter()
            .map(|r| r.phases.ms("chunk prep (lower_bound)"))
            .collect();
        let st: Vec<f64> = reports
            .iter()
            .map(|r| r.seed_table_ms.as_secs_f64() * 1000.0)
            .collect();
        // Standalone (non-overlapped) reference prep lives in the worker report,
        // not in the worker Phases (that name is added globally after this note).
        let rp: Vec<f64> = reports
            .iter()
            .map(|r| r.prefetched_ms.as_secs_f64() * 1000.0)
            .collect();
        eprintln!(
            "note: per-worker host phases ms: [query pack={qp:?}, swap_query={sq:?}, \
             chunk prep (lower_bound)={cp:?}, seed table build={st:?}, \
             reference bin prep (standalone)={rp:?}]"
        );
        // Round 90 unit ledger: one tab-separated line per executed unit in
        // ordinal order, then per-worker totals. The summed unit busy must agree
        // with the per-worker gpu-busy note within 1% (warning only).
        let mut rows: Vec<&UnitLedgerRow> = reports.iter().flat_map(|r| r.ledger.iter()).collect();
        rows.sort_by_key(|r| r.ordinal);
        eprintln!(
            "unit ledger:\tordinal\tworker\tdevice\tref_bin\tquery_bin\tref_bp\tquery_bp\t\
             gpu_ms\thost_start_ms\thost_end_ms\tpack_ms\tswap_ms\tseeds\thits\traw_hsps\thsps"
        );
        for r in &rows {
            eprintln!(
                "unit ledger:\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{}\t{}",
                r.ordinal,
                r.worker,
                r.device,
                r.reference_bin,
                r.query_bin,
                r.reference_bp,
                r.query_bp,
                r.gpu_ms,
                r.host_start_ms,
                r.host_end_ms,
                r.pack_ms,
                r.swap_ms,
                r.seeds,
                r.hits,
                r.raw_hsps,
                r.hsps
            );
        }
        for (x, rep) in reports.iter().enumerate() {
            let busy: f64 = rep.ledger.iter().map(|r| r.gpu_ms).sum();
            let host: f64 = rep
                .ledger
                .iter()
                .map(|r| r.host_end_ms - r.host_start_ms)
                .sum();
            let end: f64 = rep.ledger.iter().map(|r| r.host_end_ms).fold(0.0, f64::max);
            let gpu = rep.phases.gpu_ms();
            eprintln!(
                "unit ledger: worker {x} finished at {:.2} ms (last unit end {end:.2}), busy {busy:.2} ms, unit-host {host:.2} ms",
                rep.finished_ms
            );
            eprintln!(
                "unit ledger: worker {x} self-check unit_busy_sum={busy:.2} ms gpu_busy={gpu:.2} ms"
            );
            let tol = 0.01 * gpu.max(1e-9);
            if (busy - gpu).abs() > tol {
                eprintln!(
                    "unit ledger: worker {x} WARNING unit busy and gpu-busy differ by over 1%"
                );
            }
            debug_assert!((busy - gpu).abs() <= tol, "unit ledger self-check");
        }
    }

    for (x, r) in reports.iter().enumerate() {
        let vw = part[x].len() as u32;
        let uw: u32 = part[x].iter().map(|t| t.queries.len() as u32).sum();
        r.lifecycle
            .check(vw, uw)
            .map_err(|e| format!("worker {x}: {e}"))?;
    }

    let mut stats = Stats::default();
    let mut lifecycle = Lifecycle::default();
    let mut hit_stats = HitStats::default();
    let mut audit: Option<crate::census::SurvivorAudit> = None;
    let mut launches = 0u64;
    let (mut stage_syncs, mut pipeline_syncs) = (0u64, 0u64);
    let (mut uploads, mut copy_stalls) = (0u64, 0u64);
    let mut seed_table_ms = Duration::ZERO;
    let mut prefetched_ms = Duration::ZERO;
    let mut index_standalone_ms = Duration::ZERO;
    let mut peak_used = 0usize;
    for r in &reports {
        stats.seeds += r.stats.seeds;
        stats.seed_hits += r.stats.seed_hits;
        stats.raw_hsps += r.stats.raw_hsps;
        stats.hsps += r.stats.hsps;
        lifecycle.seed_table_builds += r.lifecycle.seed_table_builds;
        lifecycle.index_loads += r.lifecycle.index_loads;
        lifecycle.engine_creations += r.lifecycle.engine_creations;
        lifecycle.reference_uploads += r.lifecycle.reference_uploads;
        lifecycle.query_swaps += r.lifecycle.query_swaps;
        lifecycle.work_units_executed += r.lifecycle.work_units_executed;
        launches += r.launches;
        stage_syncs += r.stage_syncs;
        pipeline_syncs += r.pipeline_syncs;
        uploads += r.uploads;
        copy_stalls += r.copy_stalls;
        seed_table_ms += r.seed_table_ms;
        prefetched_ms += r.prefetched_ms;
        index_standalone_ms += r.index_standalone_ms;
        peak_used = peak_used.max(r.peak_used);
        hit_stats.merge(&r.hit_stats);
        if let Some(a) = r.audit.as_ref() {
            audit
                .get_or_insert_with(crate::census::SurvivorAudit::default)
                .merge(a);
        }
        // With more than one worker these phase sums overlap in wall time: the
        // table is then "summed across workers", not a timeline.
        phases.merge(&r.phases);
    }
    let _ = peak_used;

    phases.add("seed table build", seed_table_ms);
    if prefetched_ms > Duration::ZERO {
        phases.add_overlapped("reference bin prep (standalone)", prefetched_ms);
    }
    if index_ctx.is_some() {
        phases.add_overlapped("index load", index_standalone_ms);
    }
    lifecycle.check(total_visits as u32, plan.units.len() as u32)?;
    if let Some((dir, _)) = &index_ctx {
        // Without `-r` nothing checked the stored hash or the record
        // lengths, so the line must not claim they were validated.
        let validated = if verify_gate
            .as_ref()
            .map(|g| g.is_background())
            .unwrap_or(false)
        {
            "validated: records_hash, lengths, checksums, monotone ends"
        } else {
            "validated: checksums, monotone ends; reference: not given, index trusted"
        };
        eprintln!(
            "index: loaded {} bins from {} in {:.0} ms ({validated})",
            lifecycle.index_loads,
            dir.display(),
            index_standalone_ms.as_secs_f64() * 1000.0,
        );
    }

    if let Some(path) = &args.dump_raw {
        // Output gate: the dump file is created only after verification.
        dump_gate(&verify_gate)?;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        for (strand, raw) in &raw_all {
            for h in raw {
                writeln!(
                    f,
                    "{strand}\t{}\t{}\t{}\t{}",
                    h.ref_start, h.query_start, h.len, h.score
                )?;
            }
        }
        // `BufWriter::drop` discards a failed final flush (a truncated dump).
        f.flush()?;
    }

    let out = emitter.finish(&mut phases)?;
    // Output gate: the run joins the verifier before returning success even
    // if nothing was emitted (a failed verification returns its error here,
    // and no `.segments` file, archive or dump has been created).
    if let Some(gate) = &verify_gate {
        let parse = gate
            .wait_exposed()
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        if gate.is_background() {
            // The verifier ran concurrently with the foreground: its parse is
            // overlapped. Joins outside the worker scope stalled the whole run
            // and are accounted; an emitter's first-emit wait ran alongside
            // worker phases, so it is reported overlapped (never counted twice).
            phases.add_overlapped("input.reference (background)", parse);
            phases.add("index.verify wait", gate.exposed_waited());
            phases.add_overlapped("index.verify wait (emitter)", gate.waited());
        }
    }
    report_counts(&stats);
    if args.time {
        let wall = pre_main_ms + started.elapsed().as_secs_f64() * 1000.0;
        TimeFooter {
            phases: &phases,
            wall_ms: wall,
            launches,
            stage_syncs,
            pipeline_syncs,
            contract: &contract,
            ref_bins: plan.reference_bins.len(),
            units: plan.units.len(),
            lifecycle: &lifecycle,
            uploads,
            copy_stalls,
            files: out.files,
            bytes_in: out.bytes_in,
            bytes_out: out.bytes_out,
            diagonal: args.diagonal_partition,
            host_peak_est,
            est_shared: est.shared,
            workers,
            est_prefetch: est.per_worker_prefetch,
            est_no_prefetch: est.per_worker_no_prefetch,
            host_budget,
            host_status,
            prefetch_requested,
            prefetch,
            est_query_ahead: est.query_ahead,
            pack_ahead,
            est_pairs_at_once: est.pairs_at_once,
            pairs_at_once,
        }
        .print();
    }
    if let Some(a) = audit.as_ref() {
        eprintln!("\n(ALL REFERENCE BINS) {}", a.report());
    }
    if args.hit_stats {
        eprintln!("\nHITS PER SEED\n{}", hit_stats.report());
    }
    Ok(stats)
}

// ---------------------------------------------------------------------------
// Multi-GPU batch: one reference × many queries (`--query-list`).
//
// Every job is planned independently exactly as `run -q --gpus 1` would (same
// `plan_within_budget` call at the same planning budget, same once-resolved
// `--max-hits`), and the batch aborts before any GPU work unless all jobs
// share identical reference bins. Execution goes through the shared executor:
// each reference bin holds M = Σ Q_j scheduling slots (job-list order, then
// that job's original unit order), the round-90 partition core runs with
// Q := M, and every worker runs its visits with one CUDA context, one engine
// per visit, one unchanged `seed_and_filter_all` per original unit and
// next-visit prefetch; replicas build/load the bin again. A W=1 batch takes
// the same path (one worker, whole-bin visits), reproducing the round-94
// outputs exactly. Each job owns one receiver-side `Emitter` (+ `-D` history)
// fed in its standalone ordinal order via the buffering `JobRouter`.
//
// A batch is all-or-nothing: any job's failure (`?`, OOM, CUDA, router, pack)
// unwinds `run_batch`. Per-job directories are left with whatever files were
// already written, a `-Z` archive is left truncated (`TarGzSink::finish` never
// runs), later jobs on later bins never run, and `OUT/queries.tsv` is only
// written after every emitter finishes. This is documented in the
// `--query-list` CLI help as well.

/// Batch-mode flag validation, pure so it is unit-testable without a GPU.
pub(crate) fn validate_batch_args(args: &RunArgs) -> Result<(), String> {
    if args.seq_block_size == 0 {
        return Err("batch mode rejects -B 0 (automatic layout): give -B explicitly".into());
    }
    if args.kegalign_bins {
        return Err("batch mode rejects --kegalign-bins".into());
    }
    if args.from_manifest.is_some() {
        return Err("batch mode rejects --from-manifest".into());
    }
    Ok(())
}

/// Reads a `--query-list` file: one query FASTA path per line, blank lines and
/// `#` comments ignored. Relative paths resolve against the list file's dir.
pub(crate) fn read_query_list(path: &std::path::Path) -> Fallible<Vec<PathBuf>> {
    let text = std::fs::read_to_string(path)?;
    let base = path.parent().filter(|p| !p.as_os_str().is_empty());
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let p = PathBuf::from(line);
        out.push(match base {
            Some(dir) if p.is_relative() => dir.join(p),
            _ => p,
        });
    }
    if out.is_empty() {
        return Err(format!("query list {} has no queries", path.display()).into());
    }
    Ok(out)
}

/// Reference-bin compatibility across batch jobs: identical count, ids,
/// membership and sizes. Anything else would silently replan one job into a
/// different dedup scope, so the batch aborts naming the job instead.
pub(crate) fn check_reference_bins_compatible(
    first: &[plan::Bin],
    job: &[plan::Bin],
    job_index: usize,
    job_path: &std::path::Path,
) -> Result<(), String> {
    if first.len() != job.len()
        || first
            .iter()
            .zip(job.iter())
            .any(|(a, b)| a.id != b.id || a.total_bp != b.total_bp || a.record_ids != b.record_ids)
    {
        return Err(format!(
            "batch: job {:06} ({}): reference bins differ from job 000001; \
             batch only admits jobs with identical reference bins",
            job_index + 1,
            job_path.display()
        ));
    }
    Ok(())
}

/// Output router: one next-ordinal cursor plus one pending map per job
/// (round 96). Workers on several GPUs complete units in whatever order their
/// GPU gets to them; the receiver buffers early arrivals per job and drains
/// only consecutive ordinals, so every job's `-D` history, file names and tar
/// entry order never depend on completion order.
///
/// Validation runs against that job's plan *before* buffering: an unknown job,
/// an ordinal outside the plan, or a `(reference_bin, query_bin)` tuple that
/// is not the plan's unit at that ordinal all fail immediately. Duplicates
/// fail whether already emitted (below the cursor) or already buffered.
/// Completeness is checked after joining workers, so a worker's own error
/// (OOM, CUDA failure) is reported instead of the missing unit it also trips.
pub(crate) struct JobRouter {
    next: Vec<u32>,
    totals: Vec<u32>,
    pending: Vec<std::collections::BTreeMap<u32, BufferedUnit>>,
    pending_units: usize,
    pending_bytes: u64,
    peak_units: usize,
    peak_bytes: u64,
}

/// One buffered result waiting for its job's cursor to reach it.
#[derive(Debug)]
pub(crate) struct BufferedUnit {
    pub(crate) ordinal: u32,
    pub(crate) reference_bin: u32,
    pub(crate) query_bin: u32,
    pub(crate) ref_chrs: Vec<Chr>,
    pub(crate) query_chrs: Vec<Chr>,
    pub(crate) rc_chrs: Vec<Chr>,
    pub(crate) pass: Pass,
}

/// Logical payload bytes of one result for the pending-result memory policy:
/// 16 bytes per `SegmentPair` in the emitted intervals and raw dumps, plus the
/// bin-local chromosome table bytes held per unit (`name.len() + 16` per `Chr`).
///
/// This is a lower bound of retained memory, not its size: excluded are `Vec`
/// capacity (intervals, raw dumps and chr tables all over-allocate), `Pass`
/// metadata (`Stats`), `Pass.audit` (the census dump), `HitStats.counts` held
/// on the worker, in-flight channel items (up to `2 * W` `UnitOutput`s, each
/// cloning the reference chr table), `job_raw` retained after emit, and the
/// emitter buffers. The byte allowance derived from this is therefore
/// optimistic about RAM: it bounds logical HSP payload, not RSS.
pub(crate) fn result_payload_bytes(
    pass: &Pass,
    ref_chrs: &[Chr],
    query_chrs: &[Chr],
    rc_chrs: &[Chr],
) -> u64 {
    let mut hsps: u64 = 0;
    for (fw, rc) in &pass.intervals {
        hsps += (fw.len() + rc.len()) as u64;
    }
    for (_, raw) in &pass.raw {
        hsps += raw.len() as u64;
    }
    let chrs: u64 = [ref_chrs, query_chrs, rc_chrs]
        .iter()
        .map(|t| t.iter().map(|c| c.name.len() as u64 + 16).sum::<u64>())
        .sum();
    hsps.saturating_mul(16).saturating_add(chrs)
}

/// Finite pending-result allowance from the remaining host headroom (round 96).
///
/// `available` is the discounted host budget and `peak_est` the preflight's
/// estimated peak: the allowance is what is left for buffered results. Units
/// are additionally capped at `total_units` (buffering can never legitimately
/// hold more). Both caps are finite even when `available` is unknown, in which
/// case a fixed conservative byte cap applies. Exceeding either fails the
/// batch explicitly; the receiver never stops draining the channel to apply
/// backpressure, because the worker carrying the missing ordinal would then
/// block forever.
///
/// The byte allowance never reaches 0 after a successful host preflight: it
/// is floored at `max(remaining headroom, 256 MiB, 5% of available)`, so a
/// preflight-accepted batch with tight headroom still buffers its first
/// out-of-order unit instead of failing it. The 2 GiB fallback when headroom
/// is unknown is kept.
pub(crate) fn pending_allowance(
    available: Option<u64>,
    peak_est: u64,
    total_units: usize,
) -> (usize, u64) {
    const UNKNOWN_HEADROOM_BYTES: u64 = 1 << 31;
    const MIN_ALLOWANCE_BYTES: u64 = 256 << 20;
    let bytes = match available {
        Some(a) => {
            let remaining = a.saturating_sub(peak_est);
            let floor = MIN_ALLOWANCE_BYTES.max(a / 20);
            remaining.max(floor)
        }
        None => UNKNOWN_HEADROOM_BYTES,
    };
    (total_units, bytes)
}

/// The batch receiver loop's plan lookup: range-checks `job` and returns the
/// existing `JobRouter` "unknown job" error BEFORE the caller indexes
/// `plans[j]`, so a bad `UnitOutput.job` is an explicit batch error rather
/// than an indexing panic. Workers only ever send `entry.job`, so this fires
/// on internal bugs, not on CLI input.
pub(crate) fn batch_plan_for_job(plans: &[plan::Plan], job: usize) -> Result<&plan::Plan, String> {
    plans
        .get(job)
        .ok_or_else(|| format!("batch router: unknown job {job}"))
}

impl JobRouter {
    pub(crate) fn new(totals: Vec<u32>) -> Self {
        let n = totals.len();
        Self {
            next: vec![0; n],
            totals,
            pending: (0..n).map(|_| std::collections::BTreeMap::new()).collect(),
            pending_units: 0,
            pending_bytes: 0,
            peak_units: 0,
            peak_bytes: 0,
        }
    }

    /// Buffers `(job, ordinal)` after validating it against that job's plan,
    /// then drains and returns every newly consecutive unit for the job in
    /// ordinal order. The caller emits the returned units immediately.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push(
        &mut self,
        job: usize,
        ordinal: u32,
        reference_bin: u32,
        query_bin: u32,
        plan: &plan::Plan,
        ref_chrs: Vec<Chr>,
        query_chrs: Vec<Chr>,
        rc_chrs: Vec<Chr>,
        pass: Pass,
    ) -> Result<Vec<BufferedUnit>, String> {
        if job >= self.next.len() {
            return Err(format!("batch router: unknown job {job}"));
        }
        if ordinal >= self.totals[job] {
            return Err(format!(
                "batch router: work unit ordinal {ordinal} is outside job {:06}'s plan ({} units)",
                job + 1,
                self.totals[job]
            ));
        }
        let pu = &plan.units[ordinal as usize];
        if (pu.reference_bin, pu.query_bin) != (reference_bin, query_bin) {
            return Err(format!(
                "batch router: job {:06} ordinal {ordinal} arrived as R{reference_bin} Q{query_bin} \
                 but the plan has R{} Q{}",
                job + 1,
                pu.reference_bin,
                pu.query_bin
            ));
        }
        let want = self.next[job];
        if ordinal < want {
            return Err(format!(
                "batch router: duplicate work unit ordinal {ordinal} for job {:06}",
                job + 1
            ));
        }
        if self.pending[job].contains_key(&ordinal) {
            return Err(format!(
                "batch router: duplicate work unit ordinal {ordinal} for job {:06} \
                 (already buffered)",
                job + 1
            ));
        }
        // Buffer out-of-order arrivals: draining below starts at the cursor,
        // so a gap never emits early.
        let bytes = result_payload_bytes(&pass, &ref_chrs, &query_chrs, &rc_chrs);
        self.pending[job].insert(
            ordinal,
            BufferedUnit {
                ordinal,
                reference_bin,
                query_bin,
                ref_chrs,
                query_chrs,
                rc_chrs,
                pass,
            },
        );
        self.pending_units += 1;
        self.pending_bytes = self.pending_bytes.saturating_add(bytes);
        self.peak_units = self.peak_units.max(self.pending_units);
        self.peak_bytes = self.peak_bytes.max(self.pending_bytes);
        let mut ready = Vec::new();
        while let Some(u) = self.pending[job].remove(&self.next[job]) {
            debug_assert_eq!(u.ordinal, self.next[job]);
            self.pending_units -= 1;
            self.pending_bytes = self.pending_bytes.saturating_sub(result_payload_bytes(
                &u.pass,
                &u.ref_chrs,
                &u.query_chrs,
                &u.rc_chrs,
            ));
            self.next[job] += 1;
            ready.push(u);
        }
        Ok(ready)
    }

    /// Fails when the buffered results exceed the finite allowance. Called
    /// after every push; the caller turns this into an explicit batch error
    /// (dropping the receiver so blocked sends fail) rather than stalling.
    pub(crate) fn check_allowance(&self, max_units: usize, max_bytes: u64) -> Result<(), String> {
        if self.pending_units > max_units {
            return Err(format!(
                "batch router: {} pending result units exceed the allowance of {max_units}; \
                 an early ordinal is delayed and the batch does not fit host memory",
                self.pending_units
            ));
        }
        if self.pending_bytes > max_bytes {
            return Err(format!(
                "batch router: {} pending result bytes exceed the allowance of {max_bytes}; \
                 an early ordinal is delayed and the batch does not fit host memory",
                self.pending_bytes
            ));
        }
        Ok(())
    }

    /// True once every job's cursor reached its plan length (and nothing is
    /// still buffered, which follows from the drain rule).
    pub(crate) fn complete(&self) -> bool {
        self.next == self.totals
            && self.pending.iter().all(|m| m.is_empty())
            && self.pending_units == 0
    }

    /// Names the first missing unit per unfinished job for the completeness
    /// error, reported only after workers have been joined.
    pub(crate) fn missing_report(&self) -> String {
        let mut parts = Vec::new();
        for (job, (next, total)) in self.next.iter().zip(&self.totals).enumerate() {
            if next != total {
                parts.push(format!(
                    "job {:06}: expected ordinal {next} of {total}",
                    job + 1
                ));
            }
        }
        parts.join("; ")
    }

    pub(crate) fn peak_units(&self) -> usize {
        self.peak_units
    }

    pub(crate) fn peak_bytes(&self) -> u64 {
        self.peak_bytes
    }
}

/// Per-job sibling of a batch dump path: append `.{job:06}` to the full file
/// name, so `--dump-manifest out.manifest` writes `out.manifest.000001` and
/// `--dump-plan`/`--dump-raw`/the `HSPZ_ANCHOR_CENSUS` dump all agree. Never
/// `Path::with_extension`, which would replace `.manifest` with `.000001`.
/// `job` is the zero-based loop index.
pub(crate) fn job_sibling(path: &std::path::Path, job: usize) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".{:06}", job + 1));
    PathBuf::from(name)
}

/// SHA-256 of a file via the existing `sha256sum` binary (no new crates).
pub(crate) fn sha256_file(path: &std::path::Path) -> Fallible<String> {
    let out = std::process::Command::new("sha256sum").arg(path).output()?;
    if !out.status.success() {
        return Err(format!("sha256sum failed for {}", path.display()).into());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.split_whitespace()
        .next()
        .map(str::to_string)
        .ok_or_else(|| format!("sha256sum gave no digest for {}", path.display()).into())
}

#[allow(clippy::too_many_lines)]
fn run_batch(
    args: &RunArgs,
    phases: &mut Phases,
    pre_main_ms: f64,
    started: Instant,
) -> Fallible<Stats> {
    validate_batch_args(args).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    let list_path = args
        .query_list
        .as_ref()
        .ok_or("--query-list is required for batch mode")?;
    let job_paths = read_query_list(list_path)?;

    let shape = Shape::parse(&args.seed)?;
    let sub_mat = scoring::build_sub_mat(&args.ambiguous, args.xdrop, args.scoring.as_deref())?;
    let transitions = !args.notransition;

    // With `--index` the MANIFEST supplies the reference records for planning;
    // the FASTA is verified in the background instead (or not read at all).
    let mut ref_records_owned: Vec<(String, Vec<u8>)> = Vec::new();
    let mut ref_bytes: u64 = 0;
    let mut index_manifest_owned: Option<crate::index::IndexManifest> = None;
    let mut verify_gate: Option<VerifyGate> = None;
    if let Some(dir) = &args.index {
        let manifest = crate::index::load_manifest(dir)?;
        verify_gate = Some(match &args.reference {
            Some(reference) => VerifyGate::spawn(reference.clone(), dir.clone(), manifest.clone()),
            None => VerifyGate::open(),
        });
        index_manifest_owned = Some(manifest);
    } else {
        let t = Instant::now();
        let reference = args
            .reference
            .as_ref()
            .ok_or("--reference is required without --index")?;
        let (_, ref_records, bytes) = sequence::read_records(reference)?;
        phases.add("input.reference", t.elapsed());
        ref_records_owned = ref_records;
        ref_bytes = bytes;
    }
    let ref_records: &[(String, Vec<u8>)] = &ref_records_owned;
    let ref_meta = match &index_manifest_owned {
        Some(manifest) => manifest.ref_record_meta(),
        None => record_meta(ref_records),
    };
    let ref_bp_total: u64 = ref_meta.iter().map(|r| r.len).sum();

    // Round 90b gate, read once here as in `run` (a bad value is a startup
    // error before any input is read).
    let unit_env = std::env::var("HSPZ_UNIT_PARTITION").ok();
    partition_policy(unit_env.as_deref(), 1, &[])?;
    // A hits-estimate table describes one plan; a batch has one per job.
    let unit_cost_env = std::env::var("HSPZ_UNIT_COST").ok();
    let unit_cost = unit_cost_policy(unit_cost_env.as_deref())?;
    let worker_cap = worker_cap_policy(std::env::var("HSPZ_WORKER_CAP").ok().as_deref())?;
    if let UnitCost::Hits(_) = unit_cost {
        return Err(
            "HSPZ_UNIT_COST=hits:PATH needs a single --query (a hits-estimate table \
             describes one plan); use HSPZ_UNIT_COST=bp with --query-list"
                .into(),
        );
    }
    let workers_req = args.gpus.max(1);

    // Resolve `--max-hits 0` ONCE for the whole batch (design: never from
    // whichever worker happens to run a unit).
    let t = Instant::now();
    let ctx = CudaContext::new(0)?;
    phases.add("CUDA context init", t.elapsed());
    // `plan` mirrors the single-query path exactly: device probe, worker budget
    // and contract resolution, then each job's own `plan_within_budget`, then
    // the shared hit capacity. Never the CUDA context or the query loads — the
    // query reads are charged to `input.query` (once per job), as standalone.
    let t = Instant::now();
    let devices = crate::gpu::device_count().max(1);
    // Planning budget: the standalone-equivalent derivation (`run -q --gpus 1`
    // probes one device with one worker's share), so every job's plan is the
    // standalone plan byte for byte. The W-aware execution budget below only
    // validates and sizes the physical allowance; it never replans.
    let plan_free = crate::gpu::min_free_bytes(1)?;
    let plan_budget = plan::worker_device_budget(plan_free, 1, devices);
    let mut contract = crate::gpu::ExecutionContract::resolve(&ctx, args.max_hits, args.hsp_blocks);
    let resolved_max_hits = contract.max_hits;
    let q_target = args
        .query_block_size
        .map(u64::from)
        .unwrap_or(args.seq_block_size as u64);
    let res_seq = args.seq_block_size as u64;
    let mut plan_ms = t.elapsed();

    // Plan EVERY job independently with the same call the single path uses.
    let mut qry_records_list: Vec<Vec<(String, Vec<u8>)>> = Vec::with_capacity(job_paths.len());
    let mut plans: Vec<plan::Plan> = Vec::with_capacity(job_paths.len());
    let mut worsts: Vec<u64> = Vec::with_capacity(job_paths.len());
    for path in &job_paths {
        let tq = Instant::now();
        let (_, recs, _) = sequence::read_records(path)?;
        phases.add("input.query", tq.elapsed());
        let tp = Instant::now();
        let meta = record_meta(&recs);
        let (p, worst) = plan::plan_within_budget(
            &ref_meta,
            &meta,
            res_seq,
            q_target,
            plan_budget,
            shape.kmer_size,
            args.step,
            resolved_max_hits,
            false,
            args.wga_chunk_size,
            transitions,
        )
        .map_err(|e| {
            format!(
                "batch: job {} ({}): {e}",
                qry_records_list.len() + 1,
                path.display()
            )
        })?;
        qry_records_list.push(recs);
        plans.push(p);
        worsts.push(worst);
        plan_ms += tp.elapsed();
    }
    let tp = Instant::now();
    // The reference bins must be identical across all jobs — abort before any
    // GPU work, naming the job.
    for (j, (p, path)) in plans.iter().zip(&job_paths).enumerate().skip(1) {
        check_reference_bins_compatible(&plans[0].reference_bins, &p.reference_bins, j, path)?;
    }

    // Round 95: like the single-query path, `--index` leaves planning alone
    // and requires the shared reference bins to equal the index's. The
    // MANIFEST was loaded before planning; only the FASTA-free half runs
    // here, while the FASTA half runs in the background verifier.
    let index_ctx: Option<(PathBuf, crate::index::IndexManifest)> = match &args.index {
        Some(dir) => {
            let manifest = index_manifest_owned
                .take()
                .expect("index manifest preloaded");
            crate::index::check_run_fasta_free(dir, &manifest, args, res_seq, &plans[0])?;
            Some((dir.clone(), manifest))
        }
        None => None,
    };

    // Execution budget: probe every used device and size one conservative
    // per-worker share, exactly as the single-query path does at this worker
    // count. The frozen standalone plans above must still be what this budget
    // would plan — otherwise a device would silently change a job's dedup
    // scope — so replan each job here and reject on any difference (or on
    // insufficient capacity, which never lowers the semantic cap).
    let exec_probe = workers_req.min(devices);
    // Held to the end of the batch, as in a single run.
    let (_devices_open, exec_free) = crate::gpu::open_devices(exec_probe)?;
    let exec_upper = match worker_cap {
        WorkerCap::Bins => workers_req.min(ref_meta.len().max(1)),
        WorkerCap::Units => workers_req,
    };
    let exec_budget = plan::worker_device_budget(exec_free, exec_upper, devices);
    for (j, (p, path)) in plans.iter().zip(&job_paths).enumerate() {
        let meta = record_meta(&qry_records_list[j]);
        let (replanned, _) = plan::plan_within_budget(
            &ref_meta,
            &meta,
            res_seq,
            q_target,
            exec_budget,
            shape.kmer_size,
            args.step,
            resolved_max_hits,
            false,
            args.wga_chunk_size,
            transitions,
        )
        .map_err(|e| {
            format!(
                "batch: job {:06} ({}): execution budget cannot admit the standalone plan: {e}",
                j + 1,
                path.display()
            )
        })?;
        if replanned != *p {
            return Err(format!(
                "batch: job {:06} ({}): a device budget would replan the standalone plan \
                 (R={} Q={} vs R={} Q={}); refusing rather than changing output",
                j + 1,
                path.display(),
                p.reference_bins.len(),
                p.query_bins.len(),
                replanned.reference_bins.len(),
                replanned.query_bins.len()
            )
            .into());
        }
    }

    // Physical capacity shared by the batch's engines from the limiting
    // budget: per-plan candidates never lower the semantic cap, so take the
    // minimum that still fits every job (success/failure only, never output
    // bytes). Insufficient capacity fails here via `max_hit_capacity`.
    {
        let mut shared: Option<u32> = None;
        for (j, p) in plans.iter().enumerate() {
            let candidate = plan::max_hit_capacity(
                p,
                exec_budget,
                shape.kmer_size,
                args.step,
                resolved_max_hits,
                args.wga_chunk_size,
                transitions,
            )
            .map_err(|e| format!("batch: job {:06}: {e}", j + 1))?;
            shared = Some(shared.map_or(candidate, |s: u32| s.min(candidate)));
        }
        contract.hit_capacity = crate::gpu::clamp_hit_capacity(
            contract.max_hits,
            shared.unwrap_or(contract.max_hits),
            contract.hsp_blocks,
        )?;
    }
    plan_ms += tp.elapsed();
    phases.add("plan", plan_ms);

    // Output gate: every file below is created only after the background
    // reference verification passes (no-op without `--index`).
    let dump_gate = |gate: &Option<VerifyGate>| -> Fallible<()> {
        if let Some(g) = gate {
            g.wait_exposed()
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        }
        Ok(())
    };
    if let Some(path) = &args.dump_plan {
        dump_gate(&verify_gate)?;
        for (j, p) in plans.iter().enumerate() {
            write_plan_dump(&job_sibling(path, j), p, &ref_meta, &qry_records_list[j])?;
        }
    }
    if let Some(path) = &args.dump_manifest {
        dump_gate(&verify_gate)?;
        // One executable hash for every job's manifest. Batch rejects
        // `--from-manifest`, so every manifest here is a fresh dump. The
        // reference identity is the FASTA's hash, or the index MANIFEST's
        // `ref_records_hash` on the `--index` path.
        let executable_hash = plan::executable_hash()?;
        let batch_ref_hash: Option<u64> = index_ctx
            .as_ref()
            .map(|(_, manifest)| manifest.ref_records_hash());
        for (j, p) in plans.iter().enumerate() {
            // Without `--index` this hashes the reference records per job, as
            // `plan_manifest` always did; with `--index` it is the MANIFEST's
            // hash (same value, no FASTA).
            let ref_hash = match batch_ref_hash {
                Some(h) => h,
                None => plan::records_hash(ref_records),
            };
            let m = plan_manifest(
                args,
                &contract,
                &sub_mat,
                res_seq,
                q_target,
                ref_hash,
                &qry_records_list[j],
                p,
                executable_hash,
            );
            write_manifest_dump(&job_sibling(path, j), &m)?;
        }
    }

    // Scheduling: every reference bin holds M = Σ_jobs Q_j slots (job-list
    // order, then that job's original unit order), N = R × M units total. The
    // round-90 partition core runs with Q := M; visits execute in ascending
    // reference-bin order per worker. A slot position is a scheduling
    // coordinate only — each entry carries `(job, original WorkUnit)`.
    let m_slots: usize = plans.iter().map(|p| p.query_bins.len()).sum();
    let total_units: usize = plans.iter().map(|p| p.units.len()).sum();
    let r_bins = plans[0].reference_bins.len();
    debug_assert_eq!(total_units, r_bins.saturating_mul(m_slots));
    let bin_workers = capped_workers(workers_req, r_bins, 0, WorkerCap::Bins);
    let mut workers = capped_workers(workers_req, r_bins, total_units, worker_cap);
    // Round 90b: query each device the run will use once, before any worker
    // spawns — the same `partition_policy` / `HSPZ_UNIT_PARTITION` decision
    // as single queries (auto on matching dedicated devices, whole-bin
    // fallback, forced 0/1).
    let profiles: Vec<DeviceProfile> = if unit_env.is_none() && workers > 1 {
        (0..workers.min(devices))
            .map(|d| crate::gpu::device_profile(d as i32))
            .collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let (unit_enabled, reason) = partition_policy(unit_env.as_deref(), workers, &profiles)?;
    let use_units = unit_enabled && workers > 1;
    if !use_units && workers > bin_workers {
        if std::env::var("HSPZ_WORKER_CAP").is_ok() {
            eprintln!(
                "note: HSPZ_WORKER_CAP=units has no effect: the whole-bin policy is in use \
                 ({bin_workers} worker(s), one per reference bin)"
            );
        }
        workers = bin_workers;
    } else if workers > bin_workers {
        eprintln!(
            "note: {workers} workers over {r_bins} reference bins: workers share bins, each with \
             its own copy (HSPZ_WORKER_CAP=bins keeps one worker per bin)"
        );
    }
    if !use_units && workers > 1 && unit_cost_env.is_some() && unit_cost != UnitCost::Count {
        eprintln!(
            "note: HSPZ_UNIT_COST={} has no effect: the whole-bin policy is in use",
            unit_cost.label()
        );
    }
    let part: Vec<Vec<plan::Visit>> = if use_units && unit_cost == UnitCost::Bp {
        // Same slot coordinate as the executor's lists (job-list order, then
        // each job's unit order), one reference bp x query-bin bp per slot.
        let jobs: Vec<BatchJob<'_>> = plans
            .iter()
            .zip(&qry_records_list)
            .map(|(p, recs)| BatchJob {
                plan: p,
                qry_records: recs,
            })
            .collect();
        let costs = slot_costs(&plans[0].reference_bins, &jobs, None);
        let cp = plan::cost_unit_partition(
            &plans[0].reference_bins,
            &costs,
            workers,
            unit_cost.margin_pct(),
        );
        note_unit_cost(&unit_cost, &cp);
        cp.visits
    } else if use_units {
        plan::unit_partition_dims(&plans[0].reference_bins, m_slots, workers)
    } else {
        plan::assign_bins(&plans[0].reference_bins, workers)
            .into_iter()
            .map(|bins| {
                bins.into_iter()
                    .map(|id| plan::Visit {
                        bin: id as usize,
                        queries: 0..m_slots,
                    })
                    .collect()
            })
            .collect()
    };
    // Distinct reference bins per worker: the host peak counts one bin build at
    // a time, never multiplied by the replica count.
    let visit_bins: Vec<Vec<u32>> = part
        .iter()
        .map(|visits| {
            let mut bins: Vec<u32> = visits.iter().map(|t| t.bin as u32).collect();
            bins.sort_unstable();
            bins.dedup();
            bins
        })
        .collect();
    let total_visits: usize = part.iter().map(Vec::len).sum();
    eprintln!(
        "schedule: policy={} W={workers} visits={total_visits} extra_replicas={} ({reason})",
        if use_units {
            "unit-partition"
        } else {
            "whole-bin"
        },
        total_visits.saturating_sub(r_bins)
    );
    for (x, visits) in part.iter().enumerate() {
        let units: usize = visits.iter().map(|t| t.queries.len()).sum();
        let desc = visits
            .iter()
            .map(|t| format!("R{}[{}..{})", t.bin, t.queries.start, t.queries.end))
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "schedule: worker {x} device {}: {desc} units={units} visits={}",
            x % devices,
            visits.len()
        );
    }
    eprintln!(
        "schedule: device mapping: {}",
        (0..workers)
            .map(|x| format!("worker{x}->device{}", x % devices))
            .collect::<Vec<_>>()
            .join(" ")
    );
    if workers > devices {
        eprintln!(
            "note: {workers} workers over {devices} device(s) — they time-slice one GPU. \
             That is a correctness configuration, not a performance one."
        );
    }
    // Borrowed per-job inputs for the shared executor (slots own their units).
    let batch_jobs: Vec<BatchJob<'_>> = plans
        .iter()
        .zip(&qry_records_list)
        .map(|(p, recs)| BatchJob {
            plan: p,
            qry_records: recs,
        })
        .collect();
    let slot_lists = build_slot_lists(&plans[0].reference_bins, &batch_jobs);

    // Host preflight over the WHOLE batch: all queries' records stay in RAM,
    // packed per unit from the held records (never re-read per bin). The host
    // thread budget is the machine's, divided across workers as `run` does.
    let qry_bp_sum: u64 = qry_records_list
        .iter()
        .map(|recs| recs.iter().map(|(_, s)| s.len() as u64).sum::<u64>())
        .sum();
    let largest_ref = plans[0]
        .reference_bins
        .iter()
        .map(|b| b.total_bp)
        .max()
        .unwrap_or(0);
    let largest_qry = plans
        .iter()
        .flat_map(|p| p.query_bins.iter().map(|b| b.total_bp))
        .max()
        .unwrap_or(0);
    let threads = resolve_threads(args.threads);
    let per_worker = (threads / workers).max(1);
    let max_seeds = seed::max_seeds(args.wga_chunk_size, &shape, transitions);
    // Shared formula with the single-query path; the two maxima span every
    // job here, because the batch holds all of them in RAM at once.
    let est = plan::host_estimate_sizes(
        largest_ref,
        largest_qry,
        ref_bp_total,
        qry_bp_sum,
        shape.kmer_size,
        args.step,
        threads,
        max_seeds,
    );
    let prefetch_requested = !args.no_ref_prefetch;
    let mut prefetch = prefetch_requested;
    let mut host_budget = None;
    let mut host_status = "unknown (no cgroup/meminfo reading)";
    if let Some(available) = timing::available_host_bytes().map(|b| b * 9 / 10) {
        host_budget = Some(available);
        let fits = plan::host_preflight(&est, &visit_bins, available)?;
        host_status = if fits {
            "fits with prefetch"
        } else {
            "fits without prefetch"
        };
        if prefetch && !fits {
            eprintln!(
                "note: host preflight disabled reference prefetch for {workers} worker(s) (batch)"
            );
        }
        prefetch &= fits;
    }
    let pack_ahead = pack_ahead_policy(std::env::var("HSPZ_QUERY_PACK_AHEAD").ok().as_deref())?
        && plan::host_query_ahead(&est, &visit_bins, prefetch, host_budget);
    // Refuse a bad value here, before any unit runs; each pass resolves the count
    // for its own slot size.
    seed_producers(std::env::var("HSPZ_SEED_PRODUCERS").ok().as_deref(), 1, 1)?;
    // Round 112, the last rung: all the pairs of a reference build at once.
    let pairs_at_once = seed::set_pairs_at_once(plan::host_pairs_at_once(
        &est,
        &visit_bins,
        prefetch,
        pack_ahead,
        host_budget,
    ));
    let host_peak_est = plan::host_peak(&est, &visit_bins, prefetch)
        + if pack_ahead {
            plan::host_query_ahead_bytes(&est, &visit_bins)
        } else {
            0
        }
        + if pairs_at_once {
            plan::host_pairs_at_once_bytes(&est, &visit_bins)
        } else {
            0
        };

    // One emitter (+ `-D` history) per job, each starting empty. With
    // `--index` the emitters are gated (no file or directory is created until
    // the background verification passes on the first emit), so the top-level
    // output directory is not created here either; the per-job lazy sinks
    // create their own parents, and `queries.tsv` creates it after the final
    // join when nothing was emitted.
    if verify_gate.is_none() {
        std::fs::create_dir_all(&args.output)?;
    }
    let batch_tarball = args.tarball.is_some();
    if let Some(p) = &args.tarball {
        // Bare `-Z` (clap's `-` sentinel) and an empty value mean the default
        // per-job archive layout; any other path cannot be honoured because a
        // batch writes one archive per job.
        if !p.as_os_str().is_empty() && p.as_os_str() != "-" {
            eprintln!(
                "note: batch mode writes one archive per job (OUT/000001.tar.gz …); \
                 the -Z path value is ignored"
            );
        }
    }
    let audit_base = crate::census::SurvivorAudit::dump_path();
    let mut emitters: Vec<Emitter> = Vec::with_capacity(job_paths.len());
    for (j, _) in job_paths.iter().enumerate() {
        let tag = format!("{:06}", j + 1);
        let (dir, tar) = if batch_tarball {
            (
                args.output.join(&tag),
                Some(args.output.join(format!("{tag}.tar.gz"))),
            )
        } else {
            (args.output.join(&tag), None)
        };
        let audit_path = audit_base.as_ref().map(|p| job_sibling(p, j));
        emitters.push(match &verify_gate {
            Some(gate) => Emitter::new_gated(
                &dir,
                tar.as_deref(),
                args.diagonal_partition,
                audit_path.as_deref(),
                gate.clone(),
            ),
            None => Emitter::new_at(
                &dir,
                tar.as_deref(),
                args.diagonal_partition,
                audit_path.as_deref(),
            )?,
        });
    }
    let mut router = JobRouter::new(plans.iter().map(|p| p.units.len() as u32).collect());
    // Per-unit completion times and raw dumps are receiver-side (emission
    // order is ordinal order per job); counts and diagnostics come from the
    // workers' per-job accumulators, summed after the join.
    let mut job_raw: Vec<Vec<(char, Vec<SegmentPair>)>> =
        (0..job_paths.len()).map(|_| Vec::new()).collect();
    let mut job_first_ms: Vec<Option<f64>> = vec![None; job_paths.len()];
    let mut job_done_ms: Vec<f64> = vec![0.0; job_paths.len()];

    // (Schedule lines are printed with the partition above, before preflight.)

    let device_seeds = device_seeds_for(workers);
    if device_seeds {
        eprintln!("note: generating query seeds on the device ({workers} workers)");
    }
    if workers > 1 {
        eprintln!(
            "note: {} host thread(s) per worker ({} workers)",
            per_worker, workers
        );
    }

    let index_ref = index_ctx.as_ref().map(|(d, m)| (d.as_path(), m));
    if let Some((dir, manifest)) = &index_ctx {
        let (n_bins, seq, seed, step) = manifest.run_summary();
        eprintln!(
            "index: using {} ({n_bins} bins, seq-block-size {seq}, seed {seed} step {step})",
            dir.display(),
        );
    }

    // Finite pending-result allowance from the remaining host headroom: the
    // receiver never stops draining to apply backpressure (the worker carrying
    // the missing ordinal would block forever), so exceeding this fails the
    // batch explicitly instead. Peaks are recorded for the ledger.
    let (allow_units, allow_bytes) = pending_allowance(host_budget, host_peak_est, total_units);

    // Shared executor: one CUDA context per worker, one engine per visit,
    // receiver-side routing into per-job emitters. W=1 takes the same path
    // (one worker, whole-bin visits), reproducing the round-94 outputs.
    let (tx, rx) = std::sync::mpsc::sync_channel::<UnitOutput>(2 * workers);
    // Time spent inside `emit_unit` on the receiver thread (fix 5: the
    // multi-GPU attribution needs it separate from GPU-busy). Added to the
    // `--time` phase table after the join.
    let mut receiver_emit = Duration::ZERO;
    let reports = std::thread::scope(|scope| -> Fallible<Vec<WorkerReport>> {
        let mut handles = Vec::new();
        // With `--index` the FASTA bytes are unreachable (the background
        // verifier checked the file instead); every visit loads its bin.
        let batch_ref_records: Option<&[(String, Vec<u8>)]> = if index_ref.is_some() {
            None
        } else {
            Some(ref_records)
        };
        for (w, visits) in part.iter().enumerate() {
            let tx = tx.clone();
            // Fresh shared borrows per iteration (as in `run`): the `move`
            // closure below then captures only `Copy` references, so every
            // worker can hold them for the whole scope.
            let (reference_bins, jobs, slots, ref_records, shape, sub_mat) = (
                &plans[0].reference_bins,
                &batch_jobs[..],
                &slot_lists[..],
                batch_ref_records,
                &shape,
                &sub_mat,
            );
            handles.push(scope.spawn(move || {
                run_bins(
                    w % devices,
                    w,
                    visits,
                    reference_bins,
                    jobs,
                    slots,
                    ref_records,
                    shape,
                    sub_mat,
                    transitions,
                    args,
                    prefetch,
                    pack_ahead,
                    None,
                    per_worker,
                    device_seeds,
                    contract,
                    index_ref,
                    &tx,
                    started,
                )
                .map_err(|e| e.to_string())
            }));
        }
        drop(tx);

        // Receiver-side routing: buffer out-of-order arrivals per job, emit
        // consecutive ordinals into each job's own emitter/history/archive.
        // `rx` is owned by this loop, so any error below drops the receiver
        // and blocked worker sends fail instead of hanging the join.
        for unit in rx {
            let j = unit.job;
            // Range-check BEFORE indexing `plans[j]`: a bad job id is the
            // existing "unknown job" batch error, never an indexing panic.
            let plan = batch_plan_for_job(&plans, j)
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            let ready = router
                .push(
                    j,
                    unit.ordinal,
                    unit.reference_bin,
                    unit.query_bin,
                    plan,
                    unit.ref_chrs,
                    unit.query_chrs,
                    unit.rc_chrs,
                    unit.pass,
                )
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            router
                .check_allowance(allow_units, allow_bytes)
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            for u in ready {
                let t_emit = Instant::now();
                emitters[j].emit_unit(
                    u.reference_bin,
                    u.query_bin,
                    &u.ref_chrs,
                    &u.query_chrs,
                    &u.rc_chrs,
                    &u.pass,
                )?;
                receiver_emit += t_emit.elapsed();
                if args.dump_raw.is_some() {
                    job_raw[j].extend_from_slice(&u.pass.raw);
                }
                let now_ms = started.elapsed().as_secs_f64() * 1000.0;
                if job_first_ms[j].is_none() {
                    job_first_ms[j] = Some(now_ms);
                }
                job_done_ms[j] = now_ms;
            }
        }
        let mut out = Vec::new();
        for h in handles {
            out.push(h.join().expect("gpu worker panicked")?);
        }
        // Join first so a worker's own error (OOM, CUDA failure) is reported
        // instead of the completeness check it also trips.
        if !router.complete() {
            return Err(format!(
                "batch: emitter did not reach every job's final ordinal: {}",
                router.missing_report()
            )
            .into());
        }
        Ok(out)
    })?;
    let (pending_peak_units, pending_peak_bytes) = (router.peak_units(), router.peak_bytes());

    for (x, r) in reports.iter().enumerate() {
        let vw = part[x].len() as u32;
        let uw: u32 = part[x].iter().map(|t| t.queries.len() as u32).sum();
        r.lifecycle
            .check(vw, uw)
            .map_err(|e| format!("batch: worker {x}: {e}"))?;
    }

    // Round 70, per batch worker: the aggregate cannot show imbalance, and the
    // wall is set by the slowest worker.
    if workers > 1 {
        let busy: Vec<f64> = reports.iter().map(|r| r.phases.gpu_ms()).collect();
        let units: Vec<u32> = reports
            .iter()
            .map(|r| r.lifecycle.work_units_executed)
            .collect();
        let (lo, hi) = (
            busy.iter().cloned().fold(f64::MAX, f64::min),
            busy.iter().cloned().fold(0.0, f64::max),
        );
        eprintln!(
            "note: per-worker gpu-busy ms {busy:?} over units {units:?}; \
             spread {:.1}% of the busiest worker",
            if hi > 0.0 {
                100.0 * (hi - lo) / hi
            } else {
                0.0
            }
        );
    }
    // Batch unit ledger under `--time`: one tab-separated line per executed
    // unit, now carrying the job id (1-based, as in the `job` lines), then
    // per-worker totals with the same self-check as the single-query path.
    if args.time {
        let mut rows: Vec<&UnitLedgerRow> = reports.iter().flat_map(|r| r.ledger.iter()).collect();
        rows.sort_by_key(|r| (r.job, r.ordinal));
        eprintln!(
            "unit ledger:\tjob\tordinal\tworker\tdevice\tref_bin\tquery_bin\tref_bp\tquery_bp\t\
             gpu_ms\thost_start_ms\thost_end_ms\tpack_ms\tswap_ms\tseeds\thits\traw_hsps\thsps"
        );
        for r in &rows {
            eprintln!(
                "unit ledger:\t{:06}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{}\t{}",
                r.job + 1,
                r.ordinal,
                r.worker,
                r.device,
                r.reference_bin,
                r.query_bin,
                r.reference_bp,
                r.query_bp,
                r.gpu_ms,
                r.host_start_ms,
                r.host_end_ms,
                r.pack_ms,
                r.swap_ms,
                r.seeds,
                r.hits,
                r.raw_hsps,
                r.hsps
            );
        }
        for (x, rep) in reports.iter().enumerate() {
            let busy: f64 = rep.ledger.iter().map(|r| r.gpu_ms).sum();
            let host: f64 = rep
                .ledger
                .iter()
                .map(|r| r.host_end_ms - r.host_start_ms)
                .sum();
            let end: f64 = rep.ledger.iter().map(|r| r.host_end_ms).fold(0.0, f64::max);
            let gpu = rep.phases.gpu_ms();
            eprintln!(
                "unit ledger: worker {x} finished at {:.2} ms (last unit end {end:.2}), busy {busy:.2} ms, unit-host {host:.2} ms",
                rep.finished_ms
            );
            eprintln!(
                "unit ledger: worker {x} self-check unit_busy_sum={busy:.2} ms gpu_busy={gpu:.2} ms"
            );
            let tol = 0.01 * gpu.max(1e-9);
            if (busy - gpu).abs() > tol {
                eprintln!(
                    "unit ledger: worker {x} WARNING unit busy and gpu-busy differ by over 1%"
                );
            }
            debug_assert!((busy - gpu).abs() <= tol, "unit ledger self-check");
        }
    }

    let mut lifecycle = Lifecycle::default();
    let mut launches = 0u64;
    let (mut stage_syncs, mut pipeline_syncs) = (0u64, 0u64);
    let (mut uploads, mut copy_stalls) = (0u64, 0u64);
    let mut seed_table_ms = Duration::ZERO;
    let mut prefetched_ms = Duration::ZERO;
    let mut index_standalone_ms = Duration::ZERO;
    let mut job_stats: Vec<Stats> = vec![Stats::default(); job_paths.len()];
    let mut job_hit_stats: Vec<HitStats> =
        (0..job_paths.len()).map(|_| HitStats::default()).collect();
    let mut job_audits: Vec<Option<crate::census::SurvivorAudit>> =
        (0..job_paths.len()).map(|_| None).collect();
    for r in &reports {
        lifecycle.seed_table_builds += r.lifecycle.seed_table_builds;
        lifecycle.index_loads += r.lifecycle.index_loads;
        lifecycle.engine_creations += r.lifecycle.engine_creations;
        lifecycle.reference_uploads += r.lifecycle.reference_uploads;
        lifecycle.query_swaps += r.lifecycle.query_swaps;
        lifecycle.work_units_executed += r.lifecycle.work_units_executed;
        launches += r.launches;
        stage_syncs += r.stage_syncs;
        pipeline_syncs += r.pipeline_syncs;
        uploads += r.uploads;
        copy_stalls += r.copy_stalls;
        seed_table_ms += r.seed_table_ms;
        prefetched_ms += r.prefetched_ms;
        index_standalone_ms += r.index_standalone_ms;
        for (j, s) in r.job_stats.iter().enumerate() {
            job_stats[j].seeds += s.seeds;
            job_stats[j].seed_hits += s.seed_hits;
            job_stats[j].raw_hsps += s.raw_hsps;
            job_stats[j].hsps += s.hsps;
        }
        for (j, h) in r.job_hit_stats.iter().enumerate() {
            job_hit_stats[j].merge(h);
        }
        for (j, a) in r.job_audits.iter().enumerate() {
            if let Some(a) = a {
                job_audits[j]
                    .get_or_insert_with(crate::census::SurvivorAudit::default)
                    .merge(a);
            }
        }
        // With more than one worker these phase sums overlap in wall time: the
        // table is then "summed across workers", not a timeline.
        phases.merge(&r.phases);
    }
    // `builds + loads = engines = uploads = Σ visits`, `swaps = N`.
    lifecycle.check(total_visits as u32, total_units as u32)?;

    phases.add("seed table build", seed_table_ms);
    // The receiver's `emit_unit` blocks in the output gate on each job's
    // first emit; that blocked time is the overlapped `index.verify wait
    // (emitter)` row below, not emit work, so it is excluded here.
    let gate_wait = verify_gate
        .as_ref()
        .map(|g| g.waited())
        .unwrap_or(Duration::ZERO);
    let pure_emit = receiver_emit
        .checked_sub(gate_wait)
        .unwrap_or(Duration::ZERO);
    if pure_emit > Duration::ZERO {
        phases.add("receiver emit", pure_emit);
    }
    if prefetched_ms > Duration::ZERO {
        phases.add_overlapped("reference bin prep (standalone)", prefetched_ms);
    }
    if index_ctx.is_some() {
        phases.add_overlapped("index load", index_standalone_ms);
    }
    if let Some((dir, _)) = &index_ctx {
        // Without `-r` nothing checked the stored hash or the record
        // lengths, so the line must not claim they were validated.
        let validated = if verify_gate
            .as_ref()
            .map(|g| g.is_background())
            .unwrap_or(false)
        {
            "validated: records_hash, lengths, checksums, monotone ends"
        } else {
            "validated: checksums, monotone ends; reference: not given, index trusted"
        };
        eprintln!(
            "index: loaded {} bins from {} in {:.0} ms ({validated})",
            lifecycle.index_loads,
            dir.display(),
            index_standalone_ms.as_secs_f64() * 1000.0,
        );
    }

    if let Some(path) = &args.dump_raw {
        // Output gate: each dump file is created only after verification.
        if let Some(gate) = &verify_gate {
            gate.wait_exposed()
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        }
        for (j, raw) in job_raw.iter().enumerate() {
            let mut f = std::io::BufWriter::new(std::fs::File::create(job_sibling(path, j))?);
            for (strand, hsps) in raw {
                for h in hsps {
                    writeln!(
                        f,
                        "{strand}\t{}\t{}\t{}\t{}",
                        h.ref_start, h.query_start, h.len, h.score
                    )?;
                }
            }
            f.flush()?;
        }
    }

    let mut total_files = 0usize;
    let mut total_bytes_in = 0u64;
    let mut total_bytes_out = 0u64;
    for emitter in emitters {
        let out = emitter.finish(&mut *phases)?;
        total_files += out.files;
        total_bytes_in += out.bytes_in;
        total_bytes_out += out.bytes_out;
    }

    // OUT/queries.tsv: per-job identity and completion. Output gate: written
    // only after the background verification passes (a failed verification
    // returns its error here, with no per-job output created).
    if let Some(gate) = &verify_gate {
        let parse = gate
            .wait_exposed()
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        if gate.is_background() {
            // The verifier ran concurrently with the foreground: its parse is
            // overlapped. Joins outside the worker scope stalled the whole run
            // and are accounted; an emitter's first-emit wait ran alongside
            // worker phases, so it is reported overlapped (never counted twice).
            phases.add_overlapped("input.reference (background)", parse);
            phases.add("index.verify wait", gate.exposed_waited());
            phases.add_overlapped("index.verify wait (emitter)", gate.waited());
        }
        // The top-level output directory was not created up front on the
        // gated path; nothing was emitted, so create it for the tsv.
        std::fs::create_dir_all(&args.output)?;
    }
    {
        let mut f =
            std::io::BufWriter::new(std::fs::File::create(args.output.join("queries.tsv"))?);
        writeln!(
            f,
            "job\tpath\tbytes\tsha256\tblocks\tunits\thsps\tcompletion_ms"
        )?;
        for (j, path) in job_paths.iter().enumerate() {
            let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let sha = sha256_file(path)?;
            writeln!(
                f,
                "{:06}\t{}\t{bytes}\t{sha}\t{}\t{}\t{}\t{:.2}",
                j + 1,
                path.display(),
                plans[j].query_bins.len(),
                plans[j].units.len(),
                job_stats[j].hsps,
                job_done_ms[j],
            )?;
        }
        f.flush()?;
    }

    let mut stats = Stats::default();
    for s in &job_stats {
        stats.seeds += s.seeds;
        stats.seed_hits += s.seed_hits;
        stats.raw_hsps += s.raw_hsps;
        stats.hsps += s.hsps;
    }
    report_counts(&stats);
    for (j, s) in job_stats.iter().enumerate() {
        eprintln!(
            "job {:06}: blocks={} units={} hsps={} first_output_ms={:.2} completed_ms={:.2}",
            j + 1,
            plans[j].query_bins.len(),
            plans[j].units.len(),
            s.hsps,
            job_first_ms[j].unwrap_or(job_done_ms[j]),
            job_done_ms[j],
        );
    }
    eprintln!(
        "batch: jobs={} units={total_units} wall_ms={:.2} W={workers} visits={total_visits} \
         extra_replicas={} pending_peak_units={pending_peak_units} \
         pending_peak_bytes={pending_peak_bytes}",
        job_paths.len(),
        started.elapsed().as_secs_f64() * 1000.0,
        total_visits.saturating_sub(r_bins),
    );
    if args.time {
        let wall = pre_main_ms + started.elapsed().as_secs_f64() * 1000.0;
        TimeFooter {
            phases,
            wall_ms: wall,
            launches,
            stage_syncs,
            pipeline_syncs,
            contract: &contract,
            ref_bins: r_bins,
            units: total_units,
            lifecycle: &lifecycle,
            uploads,
            copy_stalls,
            files: total_files,
            bytes_in: total_bytes_in,
            bytes_out: total_bytes_out,
            diagonal: args.diagonal_partition,
            host_peak_est,
            est_shared: est.shared,
            workers,
            est_prefetch: est.per_worker_prefetch,
            est_no_prefetch: est.per_worker_no_prefetch,
            host_budget,
            host_status,
            prefetch_requested,
            prefetch,
            est_query_ahead: est.query_ahead,
            pack_ahead,
            est_pairs_at_once: est.pairs_at_once,
            pairs_at_once,
        }
        .print();
        for (j, a) in job_audits.iter().flatten().enumerate() {
            eprintln!("\n(job {:06}, ALL REFERENCE BINS) {}", j + 1, a.report());
        }
        if args.hit_stats {
            let mut merged = crate::gpu::HitStats::default();
            for h in &job_hit_stats {
                merged.merge(h);
            }
            eprintln!("\nHITS PER SEED\n{}", merged.report());
        }
    }
    let _ = (ref_bytes, worsts);
    Ok(stats)
}

/// The `--cpu-only` path: reader-attributable digests and seed/hit counts, no
/// GPU. Kept on `prepare`, so it still rejects oversized single-block input —
/// the whole-genome reader check is a separate concern from the executor.
fn run_cpu_only(
    args: &RunArgs,
    phases: &mut Phases,
    pre_main_ms: f64,
    started: Instant,
) -> Fallible<Stats> {
    let p = prepare(args, phases)?;
    eprintln!(
        "reference: {:16x}  {} ({} bytes, {} records)",
        p.reference.digest(),
        p.reference.format.label(),
        p.reference.bytes_read,
        p.reference.chrs.len()
    );
    eprintln!(
        "query:     {:16x}  {} ({} bytes, {} records)",
        p.query.digest(),
        p.query.format.label(),
        p.query.bytes_read,
        p.query.chrs.len()
    );
    let stats = cpu_stats(&p, args);
    report_counts(&stats);
    if args.time {
        let wall = pre_main_ms + started.elapsed().as_secs_f64() * 1000.0;
        eprintln!("\nWALL-TIME ACCOUNTING\n{}", phases.report(wall));
        eprintln!("  peak RSS: {:>10} KiB", timing::peak_rss_kib());
    }
    Ok(stats)
}

/// `--threads 0` means "as many as the machine will usefully give us".
pub(crate) fn resolve_threads(requested: usize) -> usize {
    if requested > 0 {
        return requested;
    }
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

pub(crate) fn report_counts(stats: &Stats) {
    eprintln!("#seeds: {}", stats.seeds);
    eprintln!("#seed hits: {}", stats.seed_hits);
    eprintln!("#raw HSPs: {}", stats.raw_hsps);
    eprintln!("#HSPs: {}", stats.hsps);
    if crate::gpu::host_trace::on() {
        use crate::gpu::host_trace as t;
        use std::sync::atomic::Ordering::Relaxed;
        let s = |ns: &std::sync::atomic::AtomicU64| ns.load(Relaxed) as f64 / 1e9;
        let (batch, blocked, lull) = (s(&t::BATCH_NS), s(&t::BLOCKED_NS), s(&t::LULL_NS));
        eprintln!(
            "host trace: {} batch calls, {batch:.3} s inside them: {blocked:.3} s blocked on the card, \
             {lull:.3} s of host work under queued kernels, {:.3} s of host work with nothing queued",
            t::BATCHES.load(Relaxed),
            batch - blocked - lull
        );
    }
    #[cfg(feature = "gate-sieve")]
    for line in crate::gpu::sieve_totals::report() {
        eprintln!("{line}");
    }
    #[cfg(all(
        feature = "find-hits-groups",
        feature = "ref-loc-buckets",
        feature = "gate-sieve"
    ))]
    {
        use crate::gpu::hits_bucketed_totals as t;
        use std::sync::atomic::Ordering::Relaxed;
        let (chunks, hits) = (t::CHUNKS.load(Relaxed), t::HITS.load(Relaxed));
        if chunks > 0 {
            eprintln!("bucket order from the seeds: {chunks} chunks, {hits} hits");
        }
        {
            use crate::hsp::settle_totals as t;
            let (chunks, threaded) = (t::CHUNKS.load(Relaxed), t::THREADED.load(Relaxed));
            if chunks > 0 {
                eprintln!(
                    "settle thread: {chunks} chunks sorted and deduplicated off the batch loop, \
                     {threaded} of them on more than one thread"
                );
            }
        }
        {
            use crate::gpu::tail_totals as t;
            let (small, scanned) = (t::SMALL.load(Relaxed), t::SCANNED.load(Relaxed));
            if small > 0 {
                eprintln!(
                    "batch tail: {small} chunks had their HSPs filtered on the host, {scanned} took the \
                     done scan"
                );
            }
        }
        {
            use crate::gpu::diagonal_totals as d;
            let chunks = d::CHUNKS.load(Relaxed);
            if chunks > 0 {
                eprintln!(
                    "diagonal runs check: {chunks} chunks, {} survivors, {} of {} accepted records not made, \
                     {} chunks whose kept HSPs differ",
                    d::SURVIVORS.load(Relaxed),
                    d::NOT_MADE.load(Relaxed),
                    d::ACCEPTED.load(Relaxed),
                    d::DIFFERENT.load(Relaxed)
                );
            }
        }
        {
            use crate::gpu::fold_totals as f;
            let bins = f::BINS.load(Relaxed);
            if bins > 0 {
                eprintln!(
                    "transition fold: {bins} reference tables folded, {} batches on them, {} sent again \
                     with their plain seeds, {} tables dropped",
                    f::BATCHES.load(Relaxed),
                    f::REISSUED.load(Relaxed),
                    f::RELEASED.load(Relaxed)
                );
            }
        }
        let (chunks, hits) = (
            t::CHECKED_CHUNKS.load(Relaxed),
            t::CHECKED_HITS.load(Relaxed),
        );
        if chunks > 0 {
            eprintln!(
                "bucket order from the seeds check: {chunks} chunks, {hits} hits, every bucket the same anchors as the scatter's"
            );
            let (seeds, saturated) = (
                t::CHECKED_SEEDS.load(Relaxed),
                t::SATURATED_SEEDS.load(Relaxed),
            );
            eprintln!(
                "bucket order from the seeds check: {saturated} of {seeds} seeds read a row of the table ({:.3}%)",
                100.0 * saturated as f64 / seeds.max(1) as f64
            );
        }
    }
    #[cfg(feature = "find-hits-groups")]
    {
        use crate::gpu::find_hits_groups_totals as t;
        use std::sync::atomic::Ordering::Relaxed;
        let (chunks, hits) = (t::CHUNKS.load(Relaxed), t::HITS.load(Relaxed));
        if chunks > 0 {
            eprintln!("find_hits by groups: {chunks} chunks, {hits} hits");
        }
        let (chunks, hits) = (
            t::CHECKED_CHUNKS.load(Relaxed),
            t::CHECKED_HITS.load(Relaxed),
        );
        if chunks > 0 {
            eprintln!(
                "find_hits by groups check: {chunks} chunks, {hits} hits, every anchor equal to the per-seed kernel's"
            );
        }
    }
}

/// Seed and hit counts without a GPU: `find_num_hits` is just a lookup into the
/// reference index table.
fn cpu_stats(p: &Prepared, args: &RunArgs) -> Stats {
    let mut stats = Stats::default();
    let mut tally = |seq: &[u8], range: (u32, u32)| {
        for chunk in seed::chunks(range.0, range.1, args.wga_chunk_size) {
            let seeds = seed::chunk_seeds(seq, &p.shape, p.transitions, chunk);
            stats.seeds += seeds.len() as u64;
            stats.seed_hits += seeds
                .iter()
                .map(|s| p.table.hit_count((s >> 32) as u32) as u64)
                .sum::<u64>();
        }
    };
    for &(start, end) in &p.intervals {
        if p.plus {
            tally(p.enc_query_source(), (start, end));
        }
        if p.minus {
            tally(&p.query_rc, (p.q_block_len - end, p.q_block_len - start));
        }
    }
    // Diagnostic only: exact production counts above are untouched. When
    // HSPZ_N1_CENSUS is set, a second CPU-only pass reports the hit-weighted
    // fraction of seeds whose query END is N1-certified.
    if std::env::var("HSPZ_N1_CENSUS").is_ok() {
        let c = n1_census(p, args);
        eprintln!("{}", n1_report_line(&c));
    }
    stats
}

/// Per-column maximum of the resolved substitution matrix over all rows.
///
/// `sub_mat` is the `NUC x NUC` matrix from `scoring::build_sub_mat` on this
/// command line; `colmax[q] = max_r SUB[r * NUC + q]`.
pub(crate) fn n1_colmax(sub_mat: &[i32]) -> [i32; crate::sequence::NUC] {
    let mut colmax = [i32::MIN; crate::sequence::NUC];
    for r in 0..crate::sequence::NUC {
        for q in 0..crate::sequence::NUC {
            let v = sub_mat[r * crate::sequence::NUC + q];
            if v > colmax[q] {
                colmax[q] = v;
            }
        }
    }
    colmax
}

/// N1 eligibility bitset over query ENDs for one orientation.
///
/// `enc` is the encoded whole query block (`E_NT` separators included) in the
/// same coordinate frame the seeds use. STOP iff `colmax < -xdrop` over the
/// actual matrix; positive mass per position is `max(0, colmax)`. A legal END
/// `e` belongs to the maximal stop-free gap containing `e - 1`; it is
/// certified iff that gap's mass is strictly below `hspthresh`. Returned
/// `eligible[e]` is indexed by END (`0..=n`); index 0 is always false.
pub(crate) fn n1_eligibility(enc: &[u8], sub_mat: &[i32], xdrop: i32, hspthresh: i32) -> Vec<bool> {
    let colmax = n1_colmax(sub_mat);
    let neg_xdrop = xdrop.checked_neg().unwrap_or(i32::MIN);
    let mut is_stop = [false; crate::sequence::NUC];
    let mut posmass = [0i64; crate::sequence::NUC];
    for q in 0..crate::sequence::NUC {
        is_stop[q] = colmax[q] < neg_xdrop;
        posmass[q] = colmax[q].max(0) as i64;
    }
    let n = enc.len();
    let mut eligible = vec![false; n.checked_add(1).expect("query block too large")];
    let mut lo: usize = 0;
    let mut mass: i64 = 0;
    for i in 0..n {
        let q = enc[i] as usize;
        let (stop, pm) = if q < crate::sequence::NUC {
            (is_stop[q], posmass[q])
        } else {
            (true, 0)
        };
        if stop {
            if mass < hspthresh as i64 && lo.saturating_add(1) <= i {
                eligible[lo + 1..=i].fill(true);
            }
            lo = i.checked_add(1).expect("query block too large");
            mass = 0;
        } else {
            mass = mass.checked_add(pm).expect("N1 gap mass overflow");
        }
    }
    if mass < hspthresh as i64 && lo.saturating_add(1) <= n {
        eligible[lo + 1..=n].fill(true);
    }
    eligible
}

/// Hit-weighted N1 census counts, per orientation and total.
#[derive(Default, Debug)]
pub(crate) struct N1Census {
    pub seeds_plus: u64,
    pub elig_plus: u64,
    pub hits_plus: u64,
    pub hits_elig_plus: u64,
    pub seeds_minus: u64,
    pub elig_minus: u64,
    pub hits_minus: u64,
    pub hits_elig_minus: u64,
}

/// Second CPU-only pass over the same seeds `cpu_stats` counts. Production
/// totals are recomputed identically here only for the report denominators;
/// `cpu_stats` itself is untouched.
pub(crate) fn n1_census(p: &Prepared, args: &RunArgs) -> N1Census {
    let mut c = N1Census::default();
    let plus_elig = if p.plus {
        Some(n1_eligibility(
            &p.enc_query,
            &p.sub_mat,
            args.xdrop,
            args.hspthresh,
        ))
    } else {
        None
    };
    let minus_elig = if p.minus {
        Some(n1_eligibility(
            &p.enc_query_rc,
            &p.sub_mat,
            args.xdrop,
            args.hspthresh,
        ))
    } else {
        None
    };
    for &(start, end) in &p.intervals {
        if p.plus {
            let elig = plus_elig.as_ref().expect("plus eligibility built");
            for chunk in seed::chunks(start, end, args.wga_chunk_size) {
                let seeds = seed::chunk_seeds(p.enc_query_source(), &p.shape, p.transitions, chunk);
                for s in &seeds {
                    let hc = p.table.hit_count((s >> 32) as u32) as u64;
                    c.seeds_plus = c.seeds_plus.checked_add(1).expect("seed count overflow");
                    c.hits_plus = c.hits_plus.checked_add(hc).expect("hit count overflow");
                    let pos = (*s & 0xffff_ffff) as usize;
                    let e = pos.checked_add(p.shape.size).expect("END overflow");
                    if *elig.get(e).unwrap_or(&false) {
                        c.elig_plus = c.elig_plus.checked_add(1).expect("seed count overflow");
                        c.hits_elig_plus = c
                            .hits_elig_plus
                            .checked_add(hc)
                            .expect("hit count overflow");
                    }
                }
            }
        }
        if p.minus {
            let elig = minus_elig.as_ref().expect("minus eligibility built");
            for chunk in seed::chunks(
                p.q_block_len - end,
                p.q_block_len - start,
                args.wga_chunk_size,
            ) {
                let seeds = seed::chunk_seeds(&p.query_rc, &p.shape, p.transitions, chunk);
                for s in &seeds {
                    let hc = p.table.hit_count((s >> 32) as u32) as u64;
                    c.seeds_minus = c.seeds_minus.checked_add(1).expect("seed count overflow");
                    c.hits_minus = c.hits_minus.checked_add(hc).expect("hit count overflow");
                    let pos = (*s & 0xffff_ffff) as usize;
                    let e = pos.checked_add(p.shape.size).expect("END overflow");
                    if *elig.get(e).unwrap_or(&false) {
                        c.elig_minus = c.elig_minus.checked_add(1).expect("seed count overflow");
                        c.hits_elig_minus = c
                            .hits_elig_minus
                            .checked_add(hc)
                            .expect("hit count overflow");
                    }
                }
            }
        }
    }
    c
}

/// One stderr line for the env-gated census. Percentages are eligible/total.
pub(crate) fn n1_report_line(c: &N1Census) -> String {
    let t_seeds = c
        .seeds_plus
        .checked_add(c.seeds_minus)
        .expect("seed count overflow");
    let t_elig = c
        .elig_plus
        .checked_add(c.elig_minus)
        .expect("seed count overflow");
    let t_hits = c
        .hits_plus
        .checked_add(c.hits_minus)
        .expect("hit count overflow");
    let t_ehits = c
        .hits_elig_plus
        .checked_add(c.hits_elig_minus)
        .expect("hit count overflow");
    let pct = |a: u64, b: u64| {
        if b > 0 {
            a as f64 / b as f64 * 100.0
        } else {
            0.0
        }
    };
    format!(
        "#n1 census: eligible seeds {} of {} ({:.4}%), eligible hits {} of {} ({:.4}%) \
[plus: {} of {} ({:.4}%), {} of {} ({:.4}%); minus: {} of {} ({:.4}%), {} of {} ({:.4}%)]",
        t_elig,
        t_seeds,
        pct(t_elig, t_seeds),
        t_ehits,
        t_hits,
        pct(t_ehits, t_hits),
        c.elig_plus,
        c.seeds_plus,
        pct(c.elig_plus, c.seeds_plus),
        c.hits_elig_plus,
        c.hits_plus,
        pct(c.hits_elig_plus, c.hits_plus),
        c.elig_minus,
        c.seeds_minus,
        pct(c.elig_minus, c.seeds_minus),
        c.hits_elig_minus,
        c.hits_minus,
        pct(c.hits_elig_minus, c.hits_minus),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use crate::plan::{Bin, PlanManifest, WorkUnit};
    use clap::Parser;

    /// Real CLI defaults, not a hand-maintained struct literal: the parser is
    /// the actual entry point every flag test below claims to exercise, so a
    /// new field gets its real default here instead of a second, driftable copy.
    fn base_args() -> RunArgs {
        match Cli::try_parse_from(["hspz", "run", "-r", "ref.fa", "-q", "qry.fa"])
            .unwrap()
            .command
        {
            Command::Run(args) => args,
            _ => unreachable!("parsed `run` subcommand"),
        }
    }

    /// A minimal, otherwise-valid format2 manifest fixture — one reference bin,
    /// one query bin, one work unit — just enough for `check_manifest_params`,
    /// which never looks past the scalar fields it compares.
    fn base_manifest(sub_mat: Vec<i32>) -> PlanManifest {
        PlanManifest {
            version: PlanManifest::FORMAT,
            hspz_version: env!("CARGO_PKG_VERSION").into(),
            features: plan::compiled_features(),
            max_hits: 16_711_680,
            hsp_blocks: 16384,
            seed: "12of19".into(),
            step: 1,
            transitions: true,
            xdrop: 910,
            hspthresh: 3000,
            noentropy: false,
            wga_chunk_size: 250_000,
            lastz_interval_size: 10_000_000,
            kegalign_bins: false,
            seq_block_size: 500_000_000,
            query_block_size: 500_000_000,
            ref_hash: 1,
            qry_hash: 2,
            executable_hash: 0xdead_beef_cafe_1234,
            sub_mat,
            strand: "both".into(),
            target_prefix: String::new(),
            query_prefix: String::new(),
            plan: plan::Plan {
                reference_bins: vec![Bin {
                    id: 0,
                    record_ids: vec![0],
                    total_bp: 100,
                }],
                query_bins: vec![Bin {
                    id: 0,
                    record_ids: vec![0],
                    total_bp: 50,
                }],
                units: vec![WorkUnit {
                    ordinal: 0,
                    reference_bin: 0,
                    query_bin: 0,
                }],
            },
        }
    }

    /// The frozen identity is the actual 64-cell matrix, not the `--ambiguous`/
    /// `--scoring` text that produced it: an equal matrix must replay even from
    /// different flags, and a matrix that differs only because of ambiguous
    /// handling must still be rejected.
    #[test]
    fn matrix_identity_not_scoring_text_decides_replay() {
        let args = base_args();
        let plus = scoring::build_sub_mat(&args.ambiguous, args.xdrop, None).unwrap();
        let mut other = args.clone();
        other.ambiguous = "iupac".into();
        let iupac = scoring::build_sub_mat(&other.ambiguous, other.xdrop, None).unwrap();
        assert_ne!(plus, iupac, "fixture must actually differ");

        let m = base_manifest(plus.clone());
        assert!(check_manifest_params(&m, &args, &plus).is_ok());

        let err = check_manifest_params(&m, &args, &iupac).unwrap_err();
        assert!(err.contains("substitution matrix"), "{err}");
    }

    #[test]
    fn strand_and_prefix_mismatches_are_rejected() {
        let args = base_args();
        let sub_mat = scoring::build_sub_mat(&args.ambiguous, args.xdrop, None).unwrap();
        let m = base_manifest(sub_mat.clone());
        assert!(check_manifest_params(&m, &args, &sub_mat).is_ok());

        let mut strand = args.clone();
        strand.strand = "plus".into();
        let err = check_manifest_params(&m, &strand, &sub_mat).unwrap_err();
        assert!(err.contains("strand"), "{err}");

        let mut target = args.clone();
        target.target_prefix = "chrT_".into();
        let err = check_manifest_params(&m, &target, &sub_mat).unwrap_err();
        assert!(err.contains("target_prefix"), "{err}");

        let mut query = args.clone();
        query.query_prefix = "chrQ_".into();
        let err = check_manifest_params(&m, &query, &sub_mat).unwrap_err();
        assert!(err.contains("query_prefix"), "{err}");
    }

    /// A nonzero CLI cap is a pin and must agree with the frozen plan; `0`
    /// (unset) silently adopts the manifest's resolved cap instead.
    #[test]
    fn nonzero_caps_must_match_zero_adopts_the_manifest() {
        let args = base_args();
        let sub_mat = scoring::build_sub_mat(&args.ambiguous, args.xdrop, None).unwrap();
        let m = base_manifest(sub_mat.clone());
        assert!(check_manifest_params(&m, &args, &sub_mat).is_ok());

        let mut hits_conflict = args.clone();
        hits_conflict.max_hits = 1;
        let err = check_manifest_params(&m, &hits_conflict, &sub_mat).unwrap_err();
        assert!(err.contains("max_hits"), "{err}");

        let mut hits_agree = args.clone();
        hits_agree.max_hits = m.max_hits;
        assert!(check_manifest_params(&m, &hits_agree, &sub_mat).is_ok());

        let mut blocks_conflict = args.clone();
        blocks_conflict.hsp_blocks = 1;
        let err = check_manifest_params(&m, &blocks_conflict, &sub_mat).unwrap_err();
        assert!(err.contains("hsp_blocks"), "{err}");
    }

    /// `iupac` and the equivalent `<field>,<reward>,<penalty>` spelling resolve
    /// to the same matrix, which is the property `matrix_identity_not_scoring_
    /// text_decides_replay` above relies on to allow replay across flag spellings.
    #[test]
    fn equal_matrix_from_different_ambiguity_spellings() {
        let bare = scoring::build_sub_mat("iupac", 910, None).unwrap();
        let spelled_out = scoring::build_sub_mat("iupac,0,0", 910, None).unwrap();
        assert_eq!(bare, spelled_out);
    }

    /// `-B 0` needs LPT bins, so `--kegalign-bins` (sequential fill) is
    /// rejected before any input is read; the GPU `run` path repeats the
    /// check before planning.
    #[test]
    fn prepare_rejects_kegalign_with_auto_layout() {
        let mut phases = Phases::new();
        let mut auto = base_args();
        auto.reference = Some(PathBuf::from("/nonexistent/ref.fa"));
        auto.query = Some(PathBuf::from("/nonexistent/qry.fa"));
        auto.seq_block_size = 0;
        auto.kegalign_bins = true;
        let err = prepare(&auto, &mut phases).err().unwrap();
        assert!(err.to_string().contains("automatic layout"), "{err}");
    }

    #[test]
    fn layout_workers_clamps_to_devices_with_env_override() {
        assert_eq!(layout_workers(0, 0, None), 1);
        assert_eq!(layout_workers(1, 1, None), 1);
        assert_eq!(layout_workers(2, 1, None), 1);
        assert_eq!(layout_workers(2, 2, None), 2);
        assert_eq!(layout_workers(8, 2, None), 2);
        assert_eq!(layout_workers(1, 4, Some(2)), 2);
        assert_eq!(layout_workers(2, 2, Some(0)), 2, "zero override is ignored");
    }

    /// Batch validation is pure: `-B 0`, `--kegalign-bins` and
    /// `--from-manifest` are rejected with clear messages, while `--gpus W`
    /// is accepted (round 96 multi-GPU batch).
    #[test]
    fn batch_rejects_unsupported_combinations() {
        let mut multi_gpu = base_args();
        multi_gpu.query = None;
        multi_gpu.query_list = Some(PathBuf::from("q.txt"));
        multi_gpu.gpus = 2;
        assert!(validate_batch_args(&multi_gpu).is_ok());
        multi_gpu.gpus = 3;
        assert!(validate_batch_args(&multi_gpu).is_ok());

        let mut bad_b = base_args();
        bad_b.query_list = Some(PathBuf::from("q.txt"));
        bad_b.seq_block_size = 0;
        assert!(validate_batch_args(&bad_b).unwrap_err().contains("-B 0"));

        let mut bad_k = base_args();
        bad_k.query_list = Some(PathBuf::from("q.txt"));
        bad_k.kegalign_bins = true;
        assert!(
            validate_batch_args(&bad_k)
                .unwrap_err()
                .contains("kegalign")
        );

        let mut bad_m = base_args();
        bad_m.query_list = Some(PathBuf::from("q.txt"));
        bad_m.from_manifest = Some(PathBuf::from("m.txt"));
        assert!(
            validate_batch_args(&bad_m)
                .unwrap_err()
                .contains("from-manifest")
        );

        let ok = base_args();
        assert!(validate_batch_args(&ok).is_ok());
    }

    /// `--query-list` parsing: blank lines and `#` comments are ignored;
    /// relative paths resolve against the list file's directory.
    #[test]
    fn query_list_ignores_blanks_comments_and_resolves_relative() {
        let dir = std::env::temp_dir().join(format!("hspz-qlist-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let list = dir.join("list.txt");
        std::fs::write(&list, "# comment\n\na.fa\n  \n# another\nsub/b.fa\n").unwrap();
        let got = read_query_list(&list).unwrap();
        assert_eq!(got, vec![dir.join("a.fa"), dir.join("sub/b.fa")]);
        std::fs::remove_dir_all(&dir).unwrap();

        let dir2 = std::env::temp_dir().join(format!("hspz-qlist-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir2).unwrap();
        let empty = dir2.join("empty.txt");
        std::fs::write(&empty, "# only comments\n\n").unwrap();
        assert!(read_query_list(&empty).is_err());
        std::fs::remove_dir_all(&dir2).unwrap();
    }

    /// Round 95: `--index` is rejected with `--cpu-only` and with `-B 0`
    /// before any input is read or device touched (no GPU needed to test).
    #[test]
    fn index_rejects_cpu_only_and_auto_layout() {
        let mut cpu = base_args();
        cpu.cpu_only = true;
        cpu.index = Some(PathBuf::from("idx"));
        let err = run(&cpu, 0.0, Instant::now()).unwrap_err();
        assert!(
            err.to_string().contains("--cpu-only"),
            "{}",
            err.to_string()
        );

        let mut auto = base_args();
        auto.index = Some(PathBuf::from("idx"));
        auto.seq_block_size = 0;
        let err = run(&auto, 0.0, Instant::now()).unwrap_err();
        assert!(err.to_string().contains("-B 0"), "{}", err.to_string());
    }

    /// The `--time` footer omits `loads` without `--index` (byte-identical to
    /// pre-index HEAD) and prints it on indexed runs.
    #[test]
    fn lifecycle_footer_hides_loads_without_index() {
        use crate::gpu::Lifecycle;
        let plain = Lifecycle {
            seed_table_builds: 7,
            index_loads: 0,
            engine_creations: 7,
            reference_uploads: 7,
            query_swaps: 15,
            work_units_executed: 15,
        };
        let line = format_lifecycle_line(7, 15, &plain);
        assert_eq!(
            line,
            "  lifecycle: 7 ref bins, 15 work units, 7 builds, 7 engines, \
             7 ref uploads, 15 query swaps"
        );
        assert!(!line.contains(" loads"), "{line}");
        let indexed = Lifecycle {
            index_loads: 6,
            seed_table_builds: 0,
            ..plain
        };
        let iline = format_lifecycle_line(5, 15, &indexed);
        assert_eq!(
            iline,
            "  lifecycle: 5 ref bins, 15 work units, 0 builds, 6 loads, 7 engines, \
             7 ref uploads, 15 query swaps"
        );
        assert!(iline.contains("6 loads"), "{iline}");
    }

    /// Per-job dump siblings append `.{job:06}` to the full file name, so all
    /// four batch dump paths agree. The old `Path::with_extension` form dropped
    /// `.manifest`/`.raw` and wrote `out.000001` instead of `out.manifest.000001`.
    #[test]
    fn batch_dump_siblings_append_to_the_full_file_name() {
        assert_eq!(
            job_sibling(PathBuf::from("out.manifest").as_path(), 0),
            PathBuf::from("out.manifest.000001")
        );
        assert_eq!(
            job_sibling(PathBuf::from("/tmp/out.plan").as_path(), 41),
            PathBuf::from("/tmp/out.plan.000042")
        );
        assert_eq!(
            job_sibling(PathBuf::from("dump.raw").as_path(), 2),
            PathBuf::from("dump.raw.000003")
        );
        // The HSPZ_ANCHOR_CENSUS dump uses the same helper, not `format!("{}.{}")`.
        assert_eq!(
            job_sibling(PathBuf::from("out/queries.tsv").as_path(), 9),
            PathBuf::from("out/queries.tsv.000010")
        );
    }

    /// Reference-bin compatibility: identical bins pass; any difference in
    /// count, membership or size aborts naming the job.
    #[test]
    fn reference_bin_compatibility_names_the_job() {
        use crate::plan::Bin;
        let bins = vec![
            Bin {
                id: 0,
                record_ids: vec![0, 1],
                total_bp: 100,
            },
            Bin {
                id: 1,
                record_ids: vec![2],
                total_bp: 50,
            },
        ];
        assert!(
            check_reference_bins_compatible(
                &bins,
                &bins.clone(),
                1,
                PathBuf::from("b.fa").as_path()
            )
            .is_ok()
        );
        let fewer = vec![Bin {
            id: 0,
            record_ids: vec![0, 1],
            total_bp: 100,
        }];
        let err =
            check_reference_bins_compatible(&bins, &fewer, 1, PathBuf::from("b.fa").as_path())
                .unwrap_err();
        assert!(err.contains("job 000002") && err.contains("b.fa"), "{err}");
        let mut moved = bins.clone();
        moved[0].record_ids = vec![0, 2];
        let err =
            check_reference_bins_compatible(&bins, &moved, 2, PathBuf::from("c.fa").as_path())
                .unwrap_err();
        assert!(err.contains("job 000003"), "{err}");
        let mut resized = bins.clone();
        resized[1].total_bp = 51;
        assert!(
            check_reference_bins_compatible(&bins, &resized, 1, PathBuf::from("b.fa").as_path())
                .is_err()
        );
    }

    /// Scheduling lists are job-list order, then that job's original unit
    /// order per bin; slot positions stay coordinates (the carried units keep
    /// their original query-bin ids and ordinals). Single-job input runs in
    /// ordinal order per bin, which is what makes the single-query path
    /// execute exactly as before.
    #[test]
    fn build_slot_lists_are_job_major_then_ordinal() {
        use crate::plan::{Bin, Plan, WorkUnit};
        let bins = || {
            vec![
                Bin {
                    id: 0,
                    record_ids: vec![0],
                    total_bp: 10,
                },
                Bin {
                    id: 1,
                    record_ids: vec![1],
                    total_bp: 10,
                },
            ]
        };
        let plan0 = Plan {
            reference_bins: bins(),
            query_bins: vec![Bin {
                id: 0,
                record_ids: vec![0],
                total_bp: 5,
            }],
            units: vec![
                WorkUnit {
                    ordinal: 0,
                    reference_bin: 0,
                    query_bin: 0,
                },
                WorkUnit {
                    ordinal: 1,
                    reference_bin: 1,
                    query_bin: 0,
                },
            ],
        };
        let plan1 = Plan {
            reference_bins: bins(),
            query_bins: vec![
                Bin {
                    id: 0,
                    record_ids: vec![0],
                    total_bp: 5,
                },
                Bin {
                    id: 1,
                    record_ids: vec![1],
                    total_bp: 5,
                },
            ],
            units: vec![
                WorkUnit {
                    ordinal: 0,
                    reference_bin: 0,
                    query_bin: 0,
                },
                WorkUnit {
                    ordinal: 1,
                    reference_bin: 0,
                    query_bin: 1,
                },
                WorkUnit {
                    ordinal: 2,
                    reference_bin: 1,
                    query_bin: 0,
                },
                WorkUnit {
                    ordinal: 3,
                    reference_bin: 1,
                    query_bin: 1,
                },
            ],
        };
        let empty: Vec<(String, Vec<u8>)> = Vec::new();
        let jobs = [
            BatchJob {
                plan: &plan0,
                qry_records: &empty,
            },
            BatchJob {
                plan: &plan1,
                qry_records: &empty,
            },
        ];
        let slots = build_slot_lists(&plan0.reference_bins, &jobs);
        assert_eq!(slots.len(), 2);
        for (b, (want_jobs, want_ords)) in [
            (vec![0, 1, 1], vec![0, 0, 1]),
            (vec![0, 1, 1], vec![1, 2, 3]),
        ]
        .into_iter()
        .enumerate()
        {
            let got_jobs: Vec<usize> = slots[b].iter().map(|e| e.job).collect();
            let got_ords: Vec<u32> = slots[b].iter().map(|e| e.unit.ordinal).collect();
            assert_eq!(got_jobs, want_jobs, "bin {b}");
            assert_eq!(got_ords, want_ords, "bin {b}");
        }
        assert_eq!(slots[0][1].unit.query_bin, 0);
        assert_eq!(slots[0][2].unit.query_bin, 1);
        // Single-job input reproduces ordinal order per bin.
        let one = [BatchJob {
            plan: &plan1,
            qry_records: &empty,
        }];
        let single = build_slot_lists(&plan1.reference_bins, &one);
        assert_eq!(
            single[0].iter().map(|e| e.unit.ordinal).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert!(single[0].iter().all(|e| e.job == 0));
    }

    /// The batch router keeps one next-ordinal cursor plus one pending map per
    /// job: out-of-order arrivals buffer and drain in order, while duplicates
    /// (emitted or buffered), skips reported after the join, swapped bins,
    /// unknown ordinals and unknown jobs all fail.
    #[test]
    fn job_router_buffers_out_of_order_and_validates_identity() {
        use crate::plan::{Bin, Plan, WorkUnit};
        // Two jobs sharing R=2 bins: job 0 has Q=1 (2 units), job 1 has Q=2
        // (4 units). Ordinals are ref-outer per job.
        let bins = || {
            vec![
                Bin {
                    id: 0,
                    record_ids: vec![0],
                    total_bp: 10,
                },
                Bin {
                    id: 1,
                    record_ids: vec![1],
                    total_bp: 10,
                },
            ]
        };
        let plan0 = Plan {
            reference_bins: bins(),
            query_bins: vec![Bin {
                id: 0,
                record_ids: vec![0],
                total_bp: 5,
            }],
            units: vec![
                WorkUnit {
                    ordinal: 0,
                    reference_bin: 0,
                    query_bin: 0,
                },
                WorkUnit {
                    ordinal: 1,
                    reference_bin: 1,
                    query_bin: 0,
                },
            ],
        };
        let plan1 = Plan {
            reference_bins: bins(),
            query_bins: vec![
                Bin {
                    id: 0,
                    record_ids: vec![0],
                    total_bp: 5,
                },
                Bin {
                    id: 1,
                    record_ids: vec![1],
                    total_bp: 5,
                },
            ],
            units: vec![
                WorkUnit {
                    ordinal: 0,
                    reference_bin: 0,
                    query_bin: 0,
                },
                WorkUnit {
                    ordinal: 1,
                    reference_bin: 0,
                    query_bin: 1,
                },
                WorkUnit {
                    ordinal: 2,
                    reference_bin: 1,
                    query_bin: 0,
                },
                WorkUnit {
                    ordinal: 3,
                    reference_bin: 1,
                    query_bin: 1,
                },
            ],
        };
        fn chrs() -> (Vec<Chr>, Vec<Chr>, Vec<Chr>, Pass) {
            (Vec::new(), Vec::new(), Vec::new(), Pass::default())
        }
        // In-order interleave drains immediately, one unit at a time.
        let mut r = JobRouter::new(vec![2, 4]);
        let (a, b, c, p) = chrs();
        assert_eq!(
            r.push(0, 0, 0, 0, &plan0, a, b, c, p)
                .unwrap()
                .iter()
                .map(|u| u.ordinal)
                .collect::<Vec<_>>(),
            vec![0]
        );
        let (a, b, c, p) = chrs();
        assert_eq!(
            r.push(1, 0, 0, 0, &plan1, a, b, c, p)
                .unwrap()
                .iter()
                .map(|u| u.ordinal)
                .collect::<Vec<_>>(),
            vec![0]
        );
        let (a, b, c, p) = chrs();
        assert_eq!(
            r.push(1, 1, 0, 1, &plan1, a, b, c, p)
                .unwrap()
                .iter()
                .map(|u| u.ordinal)
                .collect::<Vec<_>>(),
            vec![1]
        );
        let (a, b, c, p) = chrs();
        r.push(0, 1, 1, 0, &plan0, a, b, c, p).unwrap();
        let (a, b, c, p) = chrs();
        r.push(1, 2, 1, 0, &plan1, a, b, c, p).unwrap();
        let (a, b, c, p) = chrs();
        r.push(1, 3, 1, 1, &plan1, a, b, c, p).unwrap();
        assert!(r.complete());

        // Out-of-order arrival buffers and drains consecutive ordinals only.
        let mut r = JobRouter::new(vec![2, 4]);
        let (a, b, c, p) = chrs();
        assert!(r.push(1, 1, 0, 1, &plan1, a, b, c, p).unwrap().is_empty());
        assert!(!r.complete());
        // A duplicate of the buffered ordinal fails without emitting.
        let (a, b, c, p) = chrs();
        let err = r.push(1, 1, 0, 1, &plan1, a, b, c, p).unwrap_err();
        assert!(
            err.contains("duplicate") && err.contains("buffered"),
            "{err}"
        );
        let (a, b, c, p) = chrs();
        let drained: Vec<u32> = r
            .push(1, 0, 0, 0, &plan1, a, b, c, p)
            .unwrap()
            .iter()
            .map(|u| u.ordinal)
            .collect();
        assert_eq!(drained, vec![0, 1]);
        // A duplicate of an emitted ordinal fails too.
        let (a, b, c, p) = chrs();
        let err = r.push(1, 0, 0, 0, &plan1, a, b, c, p).unwrap_err();
        assert!(err.contains("duplicate"), "{err}");
        assert!(r.missing_report().contains("job 000001"));
        assert!(r.missing_report().contains("job 000002"));

        // Swapped bin tuple at a buffered ordinal still fails validation
        // before buffering.
        let mut r = JobRouter::new(vec![2, 4]);
        let (a, b, c, p) = chrs();
        let err = r.push(0, 0, 1, 0, &plan0, a, b, c, p).unwrap_err();
        assert!(err.contains("R1 Q0") && err.contains("R0 Q0"), "{err}");

        // Unknown ordinal past the plan end, and unknown job.
        let mut r = JobRouter::new(vec![2, 4]);
        let (a, b, c, p) = chrs();
        r.push(0, 0, 0, 0, &plan0, a, b, c, p).unwrap();
        let (a, b, c, p) = chrs();
        r.push(0, 1, 1, 0, &plan0, a, b, c, p).unwrap();
        let (a, b, c, p) = chrs();
        let err = r.push(0, 2, 0, 0, &plan0, a, b, c, p).unwrap_err();
        assert!(err.contains("outside"), "{err}");
        let (a, b, c, p) = chrs();
        assert!(
            r.push(7, 0, 0, 0, &plan0, a, b, c, p)
                .unwrap_err()
                .contains("unknown job")
        );
        assert!(!r.complete());
    }

    /// The receiver loop range-checks `unit.job` BEFORE indexing `plans[j]`:
    /// an out-of-range job id is the existing "unknown job" error, never an
    /// indexing panic.
    #[test]
    fn batch_receiver_rejects_out_of_range_job_before_indexing() {
        use crate::plan::{Bin, Plan};
        let plan = Plan {
            reference_bins: vec![Bin {
                id: 0,
                record_ids: vec![0],
                total_bp: 10,
            }],
            query_bins: vec![Bin {
                id: 0,
                record_ids: vec![0],
                total_bp: 5,
            }],
            units: vec![],
        };
        let plans = vec![plan];
        assert!(batch_plan_for_job(&plans, 0).is_ok());
        let err = batch_plan_for_job(&plans, 7).unwrap_err();
        assert!(err.contains("unknown job"), "{err}");
    }

    /// The pending-result memory policy: a finite allowance from the remaining
    /// host headroom, exceeded explicitly rather than by stalling the channel.
    /// Peaks are recorded for the ledger.
    #[test]
    fn job_router_memory_allowance_is_explicit_and_finite() {
        use crate::plan::{Bin, Plan, WorkUnit};
        let plan = Plan {
            reference_bins: vec![Bin {
                id: 0,
                record_ids: vec![0],
                total_bp: 10,
            }],
            query_bins: vec![
                Bin {
                    id: 0,
                    record_ids: vec![0],
                    total_bp: 5,
                },
                Bin {
                    id: 1,
                    record_ids: vec![1],
                    total_bp: 5,
                },
                Bin {
                    id: 2,
                    record_ids: vec![2],
                    total_bp: 5,
                },
            ],
            units: vec![
                WorkUnit {
                    ordinal: 0,
                    reference_bin: 0,
                    query_bin: 0,
                },
                WorkUnit {
                    ordinal: 1,
                    reference_bin: 0,
                    query_bin: 1,
                },
                WorkUnit {
                    ordinal: 2,
                    reference_bin: 0,
                    query_bin: 2,
                },
            ],
        };
        // The allowance is finite with or without a known host budget, and
        // never 0 after a successful preflight: tight headroom is floored at
        // max(256 MiB, 5% of available) so the first out-of-order unit still
        // buffers instead of failing.
        let (u, b) = pending_allowance(Some(1_000_000), 900_000, 3);
        assert_eq!(u, 3);
        assert_eq!(b, 256 << 20, "tight headroom floors at 256 MiB");
        // Exact-fit preflight (headroom 0) still yields a non-zero allowance.
        let (u, b) = pending_allowance(Some(900_000), 900_000, 3);
        assert_eq!(u, 3);
        assert!(b > 0, "exact fit must not fail the first buffered unit");
        // Generous headroom passes through unfloored.
        let (u, b) = pending_allowance(Some(1_000_000_000), 100_000_000, 3);
        assert_eq!((u, b), (3, 900_000_000));
        let (u, b) = pending_allowance(None, 0, 3);
        assert_eq!(u, 3);
        assert!(b > 0 && b < u64::MAX, "finite even when unknown");
        // Buffer two of three units out of order: peaks count them.
        let mut r = JobRouter::new(vec![3]);
        let empty = || (Vec::new(), Vec::new(), Vec::new(), Pass::default());
        fn seg() -> SegmentPair {
            SegmentPair {
                ref_start: 1,
                query_start: 2,
                len: 3,
                score: 4,
            }
        }
        let payload = Pass {
            intervals: vec![(vec![seg(); 10], Vec::new())],
            ..Default::default()
        };
        let (a, b, c, _) = empty();
        r.push(0, 2, 0, 2, &plan, a, b, c, payload).unwrap();
        let (a, b, c, p) = empty();
        r.push(0, 1, 0, 1, &plan, a, b, c, p).unwrap();
        assert_eq!(r.peak_units(), 2);
        assert!(r.peak_bytes() >= 160, "10 HSPs at 16 bytes");
        // Zero-unit allowance fails explicitly while draining continues to
        // work: the missing ordinal still completes the job afterwards.
        let err = r.check_allowance(0, u64::MAX).unwrap_err();
        assert!(err.contains("allowance"), "{err}");
        let err = r.check_allowance(usize::MAX, 100).unwrap_err();
        assert!(err.contains("allowance"), "{err}");
        let (a, b, c, p) = empty();
        let drained: Vec<u32> = r
            .push(0, 0, 0, 0, &plan, a, b, c, p)
            .unwrap()
            .iter()
            .map(|u| u.ordinal)
            .collect();
        assert_eq!(drained, vec![0, 1, 2]);
        assert!(r.complete());
    }

    /// `prepare` is the GPU-free path `benchmark` and `--cpu-only` share; neither
    /// implements frozen-plan replay or manifest dumps, so both flags must fail
    /// fast here rather than being silently dropped. Both paths point at inputs
    /// that do not exist, so a pass would only be possible by never reading them.
    #[test]
    fn prepare_rejects_manifest_flags_before_input_reads() {
        let mut phases = Phases::new();

        let mut from_manifest = base_args();
        from_manifest.reference = Some(PathBuf::from("/nonexistent/ref.fa"));
        from_manifest.query = Some(PathBuf::from("/nonexistent/qry.fa"));
        from_manifest.from_manifest = Some(PathBuf::from("/nonexistent/plan.manifest"));
        let err = prepare(&from_manifest, &mut phases).err().unwrap();
        assert!(err.to_string().contains("--from-manifest"), "{err}");

        let mut dump_manifest = base_args();
        dump_manifest.reference = Some(PathBuf::from("/nonexistent/ref.fa"));
        dump_manifest.query = Some(PathBuf::from("/nonexistent/qry.fa"));
        dump_manifest.dump_manifest = Some(PathBuf::from("/nonexistent/out.manifest"));
        let err = prepare(&dump_manifest, &mut phases).err().unwrap();
        assert!(err.to_string().contains("--dump-manifest"), "{err}");
    }

    /// The emitter's replay buffers units by ordinal so a worker's completion order
    /// never changes what lands on disk: drives a hand-built `Emitter` (not
    /// `Emitter::new`, which would resolve `HSPZ_ANCHOR_CENSUS` from the
    /// inherited environment) through all `3! = 6` orderings of three
    /// `UnitOutput`s and diffs each permutation's filename -> bytes map
    /// against the first one. `is_identity_permutation`'s four negative cases
    /// prove a count-only check (rejected by a prior review) would miss a
    /// same-count duplicate/miss, a dropped empty-output unit, a swapped bin,
    /// or an unknown ordinal.
    #[test]
    fn emitter_output_is_independent_of_unit_emission_order() {
        fn seg(ref_start: u32, query_start: u32, len: u32, score: i32) -> SegmentPair {
            SegmentPair {
                ref_start,
                query_start,
                len,
                score,
            }
        }

        // Two bin-local chromosomes per table, boundary at offset 100, so
        // fixtures below can freely land HSPs in either half.
        fn chrs(names: &[&str]) -> Vec<Chr> {
            names
                .iter()
                .enumerate()
                .map(|(i, &name)| Chr {
                    name: name.into(),
                    start: i * 100,
                    len: 100,
                })
                .collect()
        }

        let units = [
            // Empty unit: a real work unit with zero HSPs on both strands, the
            // completeness gap a count-only check would miss.
            UnitOutput {
                job: 0,
                ordinal: 7,
                reference_bin: 3,
                query_bin: 8,
                ref_chrs: Vec::new(),
                query_chrs: Vec::new(),
                rc_chrs: Vec::new(),
                pass: Pass {
                    intervals: Vec::new(),
                    ..Pass::default()
                },
            },
            UnitOutput {
                job: 0,
                ordinal: 2,
                reference_bin: 11,
                query_bin: 4,
                ref_chrs: chrs(&["b_r0", "b_r1"]),
                query_chrs: chrs(&["b_q0", "b_q1"]),
                rc_chrs: chrs(&["b_rc0", "b_rc1"]),
                pass: Pass {
                    intervals: vec![
                        (vec![seg(5, 5, 10, 100)], vec![seg(150, 150, 5, 50)]),
                        (vec![seg(120, 20, 8, 77)], vec![seg(30, 130, 12, 33)]),
                    ],
                    ..Pass::default()
                },
            },
            UnitOutput {
                job: 0,
                ordinal: 5,
                reference_bin: 6,
                query_bin: 13,
                ref_chrs: chrs(&["c_r0", "c_r1"]),
                query_chrs: chrs(&["c_q0", "c_q1"]),
                rc_chrs: chrs(&["c_rc0", "c_rc1"]),
                pass: Pass {
                    intervals: vec![
                        (vec![seg(2, 60, 6, 11)], vec![seg(70, 3, 4, 22)]),
                        (vec![seg(65, 65, 9, 44)], vec![seg(5, 175, 3, 66)]),
                    ],
                    ..Pass::default()
                },
            },
        ];
        let expected_identity: Vec<(u32, u32, u32)> = units
            .iter()
            .map(|u| (u.ordinal, u.reference_bin, u.query_bin))
            .collect();

        /// Test-only specification oracle, not a runtime guard: true only if
        /// `got` is an exact rearrangement of `expected` — same length,
        /// unique ordinals, and every (ordinal, reference_bin, query_bin)
        /// tuple actually belongs to `expected`. `expected` is itself
        /// ordinal-unique, so matching count plus that membership already
        /// forces full coverage; there is nothing left to check.
        fn is_identity_permutation(expected: &[(u32, u32, u32)], got: &[(u32, u32, u32)]) -> bool {
            if got.len() != expected.len() {
                return false;
            }
            let mut seen = std::collections::BTreeSet::new();
            for &(ordinal, reference_bin, query_bin) in got {
                if !seen.insert(ordinal) {
                    return false;
                }
                match expected.iter().find(|&&(o, ..)| o == ordinal) {
                    Some(&(_, rb, qb)) if (rb, qb) == (reference_bin, query_bin) => {}
                    _ => return false,
                }
            }
            true
        }

        // Negative cases the prior review flagged as unexecuted: each must be
        // rejected for a distinct reason.
        assert!(
            !is_identity_permutation(&expected_identity, &[(7, 3, 8), (7, 3, 8), (2, 11, 4)]),
            "duplicate ordinal at the expected count must still fail identity"
        );
        assert!(
            !is_identity_permutation(&expected_identity, &[(2, 11, 4), (5, 6, 13)]),
            "dropping the empty-output unit must fail identity"
        );
        assert!(
            !is_identity_permutation(&expected_identity, &[(7, 3, 8), (2, 999, 4), (5, 6, 13)]),
            "wrong bin tuple must fail identity"
        );
        assert!(
            !is_identity_permutation(&expected_identity, &[(7, 3, 8), (2, 11, 4), (99, 6, 13)]),
            "unknown ordinal must fail identity"
        );

        const PERMS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        const EXPECTED_FILES: [&str; 8] = [
            "tmp1.block4.r11.plus.segments",
            "tmp1.block4.r11.minus.segments",
            "tmp2.block4.r11.plus.segments",
            "tmp2.block4.r11.minus.segments",
            "tmp1.block13.r6.plus.segments",
            "tmp1.block13.r6.minus.segments",
            "tmp2.block13.r6.plus.segments",
            "tmp2.block13.r6.minus.segments",
        ];

        let mut baseline: Option<std::collections::BTreeMap<String, Vec<u8>>> = None;
        for (p, order) in PERMS.iter().enumerate() {
            let permuted_identity: Vec<(u32, u32, u32)> = order
                .iter()
                .map(|&i| (units[i].ordinal, units[i].reference_bin, units[i].query_bin))
                .collect();
            assert!(is_identity_permutation(
                &expected_identity,
                &permuted_identity
            ));

            // Never pre-deleted: a leftover dir from a crashed prior run must
            // fail loudly here, not get silently wiped.
            let dir =
                std::env::temp_dir().join(format!("hspz-emitter-order-{}-{p}", std::process::id()));
            std::fs::create_dir(&dir).unwrap();

            let mut emitter = Emitter {
                sink: Some(Box::new(DirectorySink::new(&dir).unwrap())),
                part: Partitioner::default(),
                diagonal: false,
                partition_ms: 0.0,
                format_ms: 0.0,
                archive_ms: 0.0,
                files: 0,
                bytes_in: 0,
                audit: None,
                gate: None,
                pending_output: None,
                pending_tarball: None,
                pending_audit: None,
            };

            for &i in order {
                let u = &units[i];
                emitter
                    .emit_unit(
                        u.reference_bin,
                        u.query_bin,
                        &u.ref_chrs,
                        &u.query_chrs,
                        &u.rc_chrs,
                        &u.pass,
                    )
                    .unwrap();
            }
            let mut phases = Phases::new();
            emitter.finish(&mut phases).unwrap();

            let mut got = std::collections::BTreeMap::new();
            for entry in std::fs::read_dir(&dir).unwrap() {
                let entry = entry.unwrap();
                got.insert(
                    entry.file_name().to_string_lossy().into_owned(),
                    std::fs::read(entry.path()).unwrap(),
                );
            }
            std::fs::remove_dir_all(&dir).unwrap();

            match &baseline {
                None => {
                    assert_eq!(
                        got.len(),
                        8,
                        "expected file count changed under the fixtures above"
                    );
                    for name in EXPECTED_FILES {
                        assert!(got.contains_key(name), "missing expected file {name}");
                    }
                    // Formatted strand/chromosome values actually present,
                    // not just an empty file of the right name.
                    let plus_b =
                        String::from_utf8(got["tmp1.block4.r11.plus.segments"].clone()).unwrap();
                    assert!(
                        plus_b.contains("b_r0")
                            && plus_b.contains("b_q0")
                            && plus_b.contains("\t+\t")
                    );
                    let minus_c =
                        String::from_utf8(got["tmp2.block13.r6.minus.segments"].clone()).unwrap();
                    assert!(minus_c.contains("c_rc1") && minus_c.contains("\t-\t"));
                    baseline = Some(got);
                }
                Some(base) => assert_eq!(
                    &got, base,
                    "permutation {order:?} produced a different filename->bytes map than permutation 0"
                ),
            }
        }
    }

    /// Env-gated N1 census: a 300 bp query with a 25-bp uppercase island
    /// (mass 25*91 = 2275 < 3000, eligible) bounded by lowercase stops inside
    /// two long uppercase runs (masses 9100 and 14105, not eligible).
    /// Reference `N + A*20 + N + T*20` (step 1, transitions off) indexes
    /// exactly two pure-A and two pure-T windows, so every plus (all-A) and
    /// minus (all-T) seed hits twice. Hand-derived, both orientations:
    /// 82 + 7 + 137 = 226 seeds, 7 eligible; 452 hits, 14 eligible hits.
    #[test]
    fn n1_census_island_eligible_long_runs_not() {
        use crate::seed::SeedTable;
        use crate::sequence::{self, Genome};

        let mut q = Vec::new();
        q.extend_from_slice(&[b'A'; 100]);
        q.extend_from_slice(&[b'a'; 10]);
        q.extend_from_slice(&[b'A'; 25]);
        q.extend_from_slice(&[b'a'; 10]);
        q.extend_from_slice(&[b'A'; 155]);
        assert_eq!(q.len(), 300);

        let r = [b"N".as_slice(), &[b'A'; 20], b"N", &[b'T'; 20]].concat();
        assert_eq!(r.len(), 42);

        let shape = Shape::parse("12of19").unwrap();
        assert_eq!(shape.size, 19);
        let sub_mat = scoring::build_sub_mat("", 910, None).unwrap();
        // Default colmax: A/T 91, C/G 100, L/N stop, X zero-mass non-stop.
        let cm = n1_colmax(&sub_mat);
        assert_eq!([cm[0], cm[1], cm[2], cm[3]], [91, 100, 100, 91]);
        assert!(cm[4] < -910 && cm[5] < -910 && cm[7] < -910);
        assert!((cm[6] >= -910));

        let (qbuf, qchrs, qblock) = sequence::pack([("q", q.as_slice())], "");
        let (rbuf, rchrs, rblock) = sequence::pack([("r", r.as_slice())], "");
        let query = Genome {
            buf: qbuf,
            chrs: qchrs,
            block_len: qblock,
            format: sequence::Format::Fasta,
            bytes_read: 0,
        };
        let reference = Genome {
            buf: rbuf,
            chrs: rchrs,
            block_len: rblock,
            format: sequence::Format::Fasta,
            bytes_read: 0,
        };
        let (query_rc, rc_chrs) = query.reverse_complement();
        let enc_query = sequence::encode(&query.buf[..query.block_len]);
        let enc_query_rc = sequence::encode(&query_rc);
        let table = SeedTable::build(&reference.buf[..reference.block_len], &shape, 1);
        let intervals = sequence::intervals(query.block_len, shape.size, 10_000_000);
        assert_eq!(intervals, vec![(0, 281)]);
        let q_block_len = (query.block_len - shape.size) as u32;

        let mut args = base_args();
        args.xdrop = 910;
        args.hspthresh = 3000;
        args.wga_chunk_size = 250_000;

        let p = Prepared {
            shape,
            sub_mat,
            reference,
            query,
            rc_chrs,
            query_rc,
            table,
            intervals,
            q_block_len,
            transitions: false,
            plus: true,
            minus: true,
            enc_ref: Vec::new(),
            enc_query,
            enc_query_rc,
        };

        // Spot-check the bitsets: island ENDs eligible, long-run ENDs not.
        let pe = n1_eligibility(&p.enc_query, &p.sub_mat, args.xdrop, args.hspthresh);
        assert_eq!(pe.len(), 301);
        assert!(!pe[19], "pos 0 in the 100-bp run");
        assert!(!pe[100], "END on the run/stop boundary");
        assert!(pe[129], "island pos 110");
        assert!(
            pe[135],
            "island END on the stop boundary stays with its gap"
        );
        assert!(!pe[164], "tail pos 145");
        assert!(!pe[300], "tail END");
        let me = n1_eligibility(&p.enc_query_rc, &p.sub_mat, args.xdrop, args.hspthresh);
        assert_eq!(me.len(), 301);
        assert!(!me[19], "RC head run");
        assert!(me[184], "RC island");
        assert!(!me[300], "RC tail run");

        let c = n1_census(&p, &args);
        assert_eq!((c.seeds_plus, c.elig_plus), (226, 7), "plus seeds");
        assert_eq!((c.hits_plus, c.hits_elig_plus), (452, 14), "plus hits");
        assert_eq!((c.seeds_minus, c.elig_minus), (226, 7), "minus seeds");
        assert_eq!((c.hits_minus, c.hits_elig_minus), (452, 14), "minus hits");

        // Production counting agrees with the census denominators.
        let stats = cpu_stats(&p, &args);
        assert_eq!(stats.seeds, 452);
        assert_eq!(stats.seed_hits, 904);

        // Report line carries eligible/total with 4 decimals.
        let line = n1_report_line(&c);
        assert!(line.starts_with("#n1 census: eligible seeds 14 of 452 (3.0973%)"));
        assert!(line.contains("eligible hits 28 of 904 (3.0973%)"));
    }
}

/// Round 90b: the `HSPZ_UNIT_PARTITION` auto arm and its forced overrides are
/// pure, so every branch (W=1, identical, one attribute differing, forced
/// either way, invalid) is covered without CUDA or env access.
#[cfg(test)]
mod partition_policy_tests {
    use super::partition_policy;
    use super::{VerifyGate, VerifyState};
    use crate::gpu::DeviceProfile;

    fn p(sms: i32, mhz: i32, mib: u64) -> DeviceProfile {
        DeviceProfile {
            sms,
            clock_khz: mhz * 1000,
            l2_bytes: mib << 20,
        }
    }

    #[test]
    fn w1_stays_whole_bin() {
        assert_eq!(
            partition_policy(None, 1, &[p(128, 2520, 72)]),
            Ok((false, "auto: W=1".to_string()))
        );
    }

    #[test]
    fn identical_devices_partition() {
        assert_eq!(
            partition_policy(None, 2, &[p(128, 2520, 72), p(128, 2520, 72)]),
            Ok((
                true,
                "auto: 2 matching devices (128 SMs, 2520 MHz, 72 MiB L2; static attributes only, clocks within 10%)".to_string()
            ))
        );
        // Vendor OC variants of one model report different nominal clocks; within 10% is the same class.
        assert!(
            partition_policy(None, 2, &[p(128, 2520, 72), p(128, 2610, 72)])
                .unwrap()
                .0
        );
    }

    #[test]
    fn time_sliced_workers_stay_whole_bin() {
        let (on, why) = partition_policy(None, 2, &[p(128, 2520, 72)]).unwrap();
        assert!(!on);
        assert_eq!(why, "auto: 2 workers time-slice 1 device");
    }

    #[test]
    fn any_differing_attribute_forces_whole_bin() {
        let base = p(40, 1590, 4);
        for other in [p(48, 1590, 4), p(40, 1200, 4), p(40, 1590, 8)] {
            let (on, why) = partition_policy(None, 2, &[base, other]).unwrap();
            assert!(!on);
            assert!(
                why.starts_with("auto: device 1 differs from device 0 ("),
                "{why}"
            );
        }
        // The tuple is (differing device) vs (device 0), differing first.
        let (_, why) = partition_policy(None, 2, &[base, p(48, 1500, 8)]).unwrap();
        assert_eq!(
            why,
            "auto: device 1 differs from device 0 \
             (48 vs 40 SMs, 1500 vs 1590 MHz, 8 vs 4 MiB L2)"
        );
    }

    #[test]
    fn forced_values_override_the_profiles() {
        let same = [p(128, 2520, 72), p(128, 2520, 72)];
        let diff = [p(40, 1590, 4), p(48, 1500, 8)];
        assert_eq!(
            partition_policy(Some("1"), 2, &diff),
            Ok((true, "forced by HSPZ_UNIT_PARTITION=1".to_string()))
        );
        assert_eq!(
            partition_policy(Some("0"), 2, &same),
            Ok((false, "forced by HSPZ_UNIT_PARTITION=0".to_string()))
        );
    }

    #[test]
    fn invalid_value_is_an_error() {
        assert_eq!(
            partition_policy(Some("2"), 2, &[]).unwrap_err(),
            "HSPZ_UNIT_PARTITION must be unset, 0 or 1, got \"2\""
        );
    }

    /// Two threads racing `wait()` on one spawned gate both get the same
    /// result: the join holds the lock, so the handle is taken exactly once
    /// and the second waiter sees the cached result instead of panicking.
    #[test]
    fn verify_gate_concurrent_wait_shares_one_result() {
        let gate = VerifyGate {
            shared: std::sync::Arc::new(std::sync::Mutex::new(VerifyState {
                handle: Some(std::thread::spawn(|| {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    Ok(std::time::Duration::from_millis(1))
                })),
                result: None,
            })),
            waited: std::sync::Arc::new(std::sync::Mutex::new(std::time::Duration::ZERO)),
            exposed_waited: std::sync::Arc::new(std::sync::Mutex::new(std::time::Duration::ZERO)),
            background: true,
        };
        let other = gate.clone();
        let h = std::thread::spawn(move || other.wait());
        let a = gate.wait();
        let b = h.join().expect("waiter panicked");
        assert_eq!(a, b);
        assert!(a.is_ok());
    }
}

/// `HSPZ_UNIT_COST`: parsing, the bp default, and slot costs in the executor's
/// slot coordinate.
#[cfg(test)]
mod unit_cost_tests {
    use super::{
        BatchJob, UnitCost, WorkerCap, capped_workers, pack_ahead_policy, seed_producers,
        single_query_slot_costs, slot_costs, unit_cost_policy, worker_cap_policy,
    };
    use crate::plan::{self, Bin, Plan, WorkUnit};

    #[test]
    fn worker_cap_parses_and_defaults_to_units() {
        assert_eq!(worker_cap_policy(None), Ok(WorkerCap::Units));
        assert_eq!(worker_cap_policy(Some("bins")), Ok(WorkerCap::Bins));
        assert_eq!(worker_cap_policy(Some("units")), Ok(WorkerCap::Units));
        for bad in ["", "Units", "unit", "1", "units "] {
            assert_eq!(
                worker_cap_policy(Some(bad)).unwrap_err(),
                format!("HSPZ_WORKER_CAP must be unset, bins or units, got {bad:?}"),
            );
        }
    }

    /// Round 107: one producer per thread up to six and up to 512 MiB of
    /// worst-case slots; `0` is the shape before it; a pinned count is taken as
    /// given.
    #[test]
    fn seed_producers_follow_threads_and_the_slot_budget() {
        let slot = 26 << 20; // a 250 kbp chunk of 12of19 with transitions
        assert_eq!(seed_producers(None, 1, slot), Ok((1, 1)));
        assert_eq!(seed_producers(None, 2, slot), Ok((2, 1)));
        assert_eq!(seed_producers(None, 4, slot), Ok((4, 1)));
        assert_eq!(seed_producers(None, 24, slot), Ok((6, 1)));
        assert_eq!(seed_producers(None, 0, slot), Ok((1, 1)));
        // 512 MiB / 200 MiB = 2 slots; a slot larger than the budget still gets one.
        assert_eq!(seed_producers(None, 24, 200 << 20), Ok((2, 1)));
        assert_eq!(seed_producers(None, 24, 1 << 30), Ok((1, 1)));
        assert_eq!(seed_producers(Some("0"), 24, slot), Ok((1, 24)));
        assert_eq!(seed_producers(Some("1"), 24, slot), Ok((1, 1)));
        assert_eq!(seed_producers(Some("64"), 2, 1 << 30), Ok((64, 1)));
        for bad in ["", "65", "-1", "auto", "08", " 4"] {
            assert_eq!(
                seed_producers(Some(bad), 8, slot).unwrap_err(),
                format!("HSPZ_SEED_PRODUCERS must be unset or an integer in 0..=64, got {bad:?}"),
            );
        }
    }

    #[test]
    fn pack_ahead_parses_and_defaults_to_on() {
        assert_eq!(pack_ahead_policy(None), Ok(true));
        assert_eq!(pack_ahead_policy(Some("1")), Ok(true));
        assert_eq!(pack_ahead_policy(Some("0")), Ok(false));
        for bad in ["", "on", "true", "2", "0 "] {
            assert_eq!(
                pack_ahead_policy(Some(bad)).unwrap_err(),
                format!("HSPZ_QUERY_PACK_AHEAD must be unset, 0 or 1, got {bad:?}"),
            );
        }
    }

    #[test]
    fn capped_workers_follow_the_cap() {
        // (gpus, bins, units) -> (bins cap, units cap)
        for (gpus, bins, units, by_bins, by_units) in [
            (8, 3, 177, 3, 8),
            (8, 2, 6, 2, 6),
            (2, 1, 8, 1, 2),
            (4, 7, 42, 4, 4),
            (8, 2, 2, 2, 2),
            (1, 5, 25, 1, 1),
            (0, 3, 9, 1, 1),
            (3, 0, 0, 1, 1),
        ] {
            assert_eq!(capped_workers(gpus, bins, units, WorkerCap::Bins), by_bins);
            assert_eq!(
                capped_workers(gpus, bins, units, WorkerCap::Units),
                by_units
            );
        }
    }

    #[test]
    fn unset_is_bp_and_count_restores_the_count_partition() {
        assert_eq!(unit_cost_policy(None), Ok(UnitCost::Bp));
        assert_eq!(unit_cost_policy(Some("count")), Ok(UnitCost::Count));
        assert_eq!(unit_cost_policy(Some("bp")), Ok(UnitCost::Bp));
        assert_eq!(UnitCost::Bp.margin_pct(), plan::COST_SPLIT_MARGIN_BP_PCT);
        assert_eq!(
            UnitCost::Hits("/tmp/h.tsv".into()).margin_pct(),
            plan::COST_SPLIT_MARGIN_HITS_PCT
        );
        assert_eq!(
            unit_cost_policy(Some("hits:/tmp/h.tsv")),
            Ok(UnitCost::Hits("/tmp/h.tsv".into()))
        );
        for bad in ["", "BP", "hits", "hits:", "1", "bp "] {
            assert_eq!(
                unit_cost_policy(Some(bad)).unwrap_err(),
                format!("HSPZ_UNIT_COST must be unset, count, bp or hits:PATH, got {bad:?}"),
            );
        }
    }

    fn bins(bps: &[u64]) -> Vec<Bin> {
        bps.iter()
            .enumerate()
            .map(|(i, &bp)| Bin {
                id: i as u32,
                record_ids: vec![i as u32],
                total_bp: bp,
            })
            .collect()
    }

    fn cartesian(ref_bp: &[u64], qry_bp: &[u64]) -> Plan {
        let (reference_bins, query_bins) = (bins(ref_bp), bins(qry_bp));
        let mut units = Vec::new();
        for r in &reference_bins {
            for q in &query_bins {
                units.push(WorkUnit {
                    ordinal: units.len() as u32,
                    reference_bin: r.id,
                    query_bin: q.id,
                });
            }
        }
        Plan {
            reference_bins,
            query_bins,
            units,
        }
    }

    /// Count gives no costs, so the caller's v0.0.4 `unit_partition` call runs
    /// unchanged; bp and hits follow the slot lists (= query bins here).
    #[test]
    fn single_query_costs_follow_the_slot_lists() {
        let p = cartesian(&[100, 200], &[10, 20, 30]);
        let empty: Vec<(String, Vec<u8>)> = Vec::new();
        assert_eq!(
            single_query_slot_costs(&UnitCost::Count, None, &p, &empty),
            Ok(None)
        );
        assert_eq!(
            single_query_slot_costs(&UnitCost::Bp, None, &p, &empty),
            Ok(Some(vec![vec![1000, 2000, 3000], vec![2000, 4000, 6000]]))
        );
        let table =
            "0 0 100 10 5\n0 1 100 20 6\n0 2 100 30 7\n1 0 200 10 8\n1 1 200 20 9\n1 2 200 30 0\n";
        let k = plan::HITS_PER_QUERY_BP;
        assert_eq!(
            single_query_slot_costs(&UnitCost::Hits("t".into()), Some(table), &p, &empty),
            Ok(Some(vec![
                vec![5 + 10 * k, 6 + 20 * k, 7 + 30 * k],
                vec![8 + 10 * k, 9 + 20 * k, 30 * k],
            ]))
        );
        let stale = table.replace("1 2 200 30 0", "1 2 200 31 0");
        let err = single_query_slot_costs(&UnitCost::Hits("t".into()), Some(&stale), &p, &empty)
            .unwrap_err();
        assert!(
            err.starts_with("HSPZ_UNIT_COST=hits:t: unit hits line 6"),
            "{err}"
        );
    }

    /// Batch: slot s of bin r is the s-th (job, unit) entry of that bin, job-list
    /// order first, so the costs line up with `build_slot_lists`.
    #[test]
    fn batch_costs_are_job_major() {
        let p0 = cartesian(&[100, 200], &[7]);
        let p1 = cartesian(&[100, 200], &[3, 5]);
        let empty: Vec<(String, Vec<u8>)> = Vec::new();
        let jobs = [
            BatchJob {
                plan: &p0,
                qry_records: &empty,
            },
            BatchJob {
                plan: &p1,
                qry_records: &empty,
            },
        ];
        assert_eq!(
            slot_costs(&p0.reference_bins, &jobs, None),
            vec![vec![700, 300, 500], vec![1400, 600, 1000]]
        );
    }
}
