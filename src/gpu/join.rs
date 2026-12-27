// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! The join: seed hits found by listing both sequences' k-mers, and most
//! of them dropped on the way by bases stored beside the lists.
//!
//! It is exact: the proof of `gpu::proof` drops only what fails
//! the score gate.
//!
//! Without it every query position's seeds are looked up in the reference's
//! table, and every hit reads the reference at a place of its own. Here the query
//! strand gets a table too. All hits of one word of the reference are then one
//! list against a few others, and one read of a reference entry serves 32 query
//! entries whose bases wait in registers. What a hit costs is arithmetic.
//!
//! One strand at a time:
//!
//! 1. [`Engine::join_table`]: the strand's k-mers, counted, put into lists, and
//!    the context words of every entry, all on the device;
//! 2. [`Engine::join_plan`]: how much work every word is, so that a launch is a
//!    range of rounds and every warp of it gets as many as the next;
//! 3. launches of `proof_join_two` (or the matrix proof), each as long as its
//!    survivors fit the buffer.
//!    The score gate takes them as they come, and what passes it is gathered;
//! 4. [`Engine::join_extend`]: the gathered anchors are extended as a chunk's
//!    survivors are, a run on one diagonal once.
//!
//! A strand whose table would take more than half of the free device memory is
//! taken in parts, each some of its query chunks. No chunk is ever divided, so
//! the parts' HSPs are the strand's.
//!
//! Hits come in the order of their words, not of the query, so a segment
//! carries its seed's query position back to the host, which puts it into the
//! query chunk the seed belongs to. Duplicates are removed per chunk
//! (`hsp::dedup_and_order`), and that depends on the chunk's records only as a
//! set.
//!
//! Without the join a chunk also ends where its hits reach `--max-hits`, and an HSP
//! found on both sides of such an end is reported twice. The join keeps those ends:
//! it counts every chunk's hits ([`Engine::join_range_hits`]), and a chunk that has
//! enough of them to be ended is done without the join ([`Engine::without_join`]).

use super::context::{Words, digest_note};
use super::kernels::{BLOCK_SIZE, HSP_THREADS, NUM_WARPS, SCAN_BLOCK};
#[cfg(feature = "join-matrix")]
use super::matrix::Gains;
use super::proof::{Pair, Rule};
use super::{
    ALLOC_EPOCH, Engine, LOG4, copy_prefix, copy_range_into, device_memory, elementwise, reserve,
    tail_lean, uninitialized, upload,
};
use crate::hsp::SegmentPair;
use crate::seed::Shape;
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// Rounds one warp does in a launch.
const SLICE: u32 = 4096;
/// Rounds of one launch at most. A round is up to 32 hits, and a launch counts
/// its survivors in 32 bits.
const MAX_ROUNDS: u64 = (1 << 27) - 1;
/// Query positions whose k-mers are computed at a time.
const PIECE: u32 = 1 << 26;
/// Positions of one thread when the ranges' hits are counted.
const RANGE_ROWS: u32 = 64;
/// Anchors a launch may write, and anchors a strand gathers before they are
/// extended, where the device has the memory.
const MAX_ROOM: u64 = 1 << 27;
const MAX_GATHERED: u64 = 1 << 26;
/// Device bytes behind one place in each: an anchor, its flag and its place in
/// the list of the gate's survivors; and an anchor, its record before and after
/// compaction, up to eight places in the table of runs, and the arrays beside
/// them.
const ROOM_BYTES: u64 = 13;
const GATHERED_BYTES: u64 = 120;
/// HSPs for which a thread of its own is worth while when they are dealt.
const DEAL_MIN: usize = 1 << 14;

/// One strand's HSPs before duplicates are removed.
#[cfg_attr(test, derive(Clone))]
pub struct StrandHsps {
    /// What the device found, as it came; [`StrandHsps::deal`] deals it to the ranges.
    found: Vec<Found>,
    /// The ranges asked for.
    ranges: usize,
    /// Seeds looked up (the query positions times their words) and their hits.
    pub seeds: u64,
    pub hits: u64,
    /// Records that passed the threshold with their entropy.
    pub raw_hsps: u64,
    /// The ranges with so many hits that `--max-hits` ends a chunk inside them, if
    /// they were asked for, each with its reference block's number: 0, or the one that
    /// [`Engine::join_blocks`] gave it. Their records above lack what is found on both
    /// sides.
    pub ended: Vec<(usize, usize)>,
}

/// Records from the device, the query positions of their seeds, and the ranges that hold
/// these: a part of the strand's, the first of them `first` in the strand's list.
#[cfg_attr(test, derive(Clone))]
struct Found {
    records: Vec<SegmentPair>,
    seeds: Vec<u32>,
    order: Arc<Ranges>,
    first: usize,
}

impl StrandHsps {
    fn new(ranges: usize) -> Self {
        Self {
            found: Vec::new(),
            ranges,
            seeds: 0,
            hits: 0,
            raw_hsps: 0,
            ended: Vec::new(),
        }
    }

    /// Take in what the strand's ranges from `from` on came to, which the part counts from 0.
    fn add(&mut self, from: usize, part: StrandHsps) {
        self.seeds += part.seeds;
        self.hits += part.hits;
        self.raw_hsps += part.raw_hsps;
        self.ended
            .extend(part.ended.iter().map(|&(b, i)| (b, from + i)));
        self.found.extend(part.found.into_iter().map(|mut found| {
            found.first = from;
            found
        }));
    }

    /// The records of every range's seeds, in no particular order: a list for every range, and
    /// these for one block after the other. `offsets` is where the blocks begin in the
    /// reference, the first at 0; a record is all in one block, since a separator
    /// lies between two, and its start is then the one in its block. On up to `threads`
    /// threads. What the device found is given up on the way.
    pub fn deal(&mut self, offsets: &[u32], threads: usize) -> Vec<Vec<SegmentPair>> {
        let (all, ranges) = (std::mem::take(&mut self.found), self.ranges);
        let lists = offsets.len() * ranges;
        let deal = |out: &mut Vec<Vec<SegmentPair>>, found: &Found, these: Range<usize>| {
            for (record, &at) in found.records[these.clone()].iter().zip(&found.seeds[these]) {
                let mut record = *record;
                let block = offsets.partition_point(|&o| o <= record.ref_start) - 1;
                record.ref_start -= offsets[block];
                let first = block * ranges + found.first;
                let (range, other) = found.order.holding(at);
                out[first + range].push(record);
                if let Some(other) = other {
                    out[first + other].push(record);
                }
            }
        };
        let total: usize = all.iter().map(|f| f.records.len()).sum();
        let threads = threads.min(total / DEAL_MIN).max(1);
        if threads == 1 {
            let mut out = vec![Vec::new(); lists];
            for found in all {
                deal(&mut out, &found, 0..found.records.len());
            }
            return out;
        }
        let shares = shares(all.iter().map(|f| f.records.len()), threads);
        let dealt: Vec<Vec<Vec<SegmentPair>>> = std::thread::scope(|scope| {
            let (deal, all) = (&deal, &all);
            let work = |share: Vec<(usize, Range<usize>)>| {
                move || {
                    let mut out = vec![Vec::new(); lists];
                    for (i, these) in share {
                        deal(&mut out, &all[i], these);
                    }
                    out
                }
            };
            let dealing: Vec<_> = shares.into_iter().map(|s| scope.spawn(work(s))).collect();
            let join = |t: std::thread::ScopedJoinHandle<_>| t.join();
            let dealt = dealing.into_iter().map(join).collect::<Result<_, _>>();
            dealt.expect("a thread that deals the join's HSPs panicked")
        });
        drop(all);
        // Every list from the threads' parts of it.
        let mut out = vec![Vec::new(); lists];
        let part = lists.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (i, out) in out.chunks_mut(part).enumerate() {
                let dealt = &dealt;
                scope.spawn(move || {
                    for (list, k) in out.iter_mut().zip(i * part..) {
                        *list = dealt.iter().map(|d| &d[k][..]).collect::<Vec<_>>().concat();
                    }
                });
            }
        });
        out
    }
}

/// What became of a part of a strand.
enum Part {
    /// Its HSPs.
    Done(StrandHsps),
    /// Nothing: its table needs it cut into this many, two or more.
    Cut(u32),
}

/// Entries of `j.starts`: one count per seed word, and an entry past the
/// last that stays empty ([`Engine::join_table`]).
fn starts_len(words: usize) -> usize {
    words + 1
}

/// Entries of a word-indexed table of one reference block: `j.word_hits`
/// ([`Engine::join_word_hits`]) and `j.work` ([`Engine::join_plan`]).
fn word_tables_len(words: usize) -> usize {
    words
}

/// Scan blocks over `n` entries ([`Engine::join_table`], [`Engine::join_plan`]).
fn scan_blocks_len(n: usize) -> usize {
    n.div_ceil(SCAN_BLOCK as usize)
}

/// Entries of `j.count`: the one count a launch writes ([`Engine::join_launch`]).
const COUNT_LEN: usize = 1;

/// Entries `buf_seed_kmer` and `buf_hit_num` hold for a piece with this many
/// query positions: at most [`PIECE`], the piece length `join_table` cuts
/// with. `join_kmers` reserves both buffers through this length.
fn seed_piece_len(positions: u64) -> u64 {
    positions.min(u64::from(PIECE))
}

/// Device bytes of the buffers that [`Engine::join_cuts`] counts as still to
/// be allocated: one `word_hits` table of [`word_tables_len`] `u32` for each
/// of `missing_word_hit_tables` reference blocks with no table yet, `j.work`
/// at [`word_tables_len`] `u64`, and `j.block_work`, `j.block_hits` and
/// `j.work_offsets` at [`scan_blocks_len`] `u64` each. Each length is the
/// length its allocation site asks for ([`Engine::join_word_hits`],
/// [`Engine::join_plan`]) less the length already held, never below 0, times
/// its element size.
fn join_pending_buffers_bytes(
    words: usize,
    missing_word_hit_tables: usize,
    work_len: usize,
    block_work_len: usize,
    block_hits_len: usize,
    work_offsets_len: usize,
) -> u64 {
    let word_tables = word_tables_len(words) as u64;
    let blocks = scan_blocks_len(words) as u64;
    4 * missing_word_hit_tables as u64 * word_tables
        + 8 * word_tables.saturating_sub(work_len as u64)
        + 8 * blocks.saturating_sub(block_work_len as u64)
        + 8 * blocks.saturating_sub(block_hits_len as u64)
        + 8 * blocks.saturating_sub(work_offsets_len as u64)
}

/// Entries a new query position table may hold at most: `free` less the
/// `pending` bytes still to be allocated, saturating at 0, plus `held * entry`
/// for the table held already, halved, in entries of `entry` bytes. The other
/// half of the free memory is for what the launches find.
fn join_most_entries(held: u64, free: u64, entry: u64, pending: u64) -> u64 {
    (free.saturating_sub(pending) + held * entry) / 2 / entry
}

/// Device bytes of the join's own buffers beside the proof tables, for one
/// strand of one reference block: the word-indexed tables above (starts,
/// word hits, work and its block sums, the scan sums and their offsets, the
/// launch count), the two seed buffers of one piece (`buf_seed_kmer`,
/// `buf_hit_num`), each holding [`seed_piece_len`] entries, and both query
/// strands' packed planes for a query block of `query_bases` bases. A query
/// block's positions are a subset of its packed bases (the ranges hold at
/// most its bases less the seed size, plus one), so `query_bases` bounds the
/// piece length the seed buffers take. The allocation sites take their
/// lengths from [`starts_len`], [`word_tables_len`], [`scan_blocks_len`],
/// [`COUNT_LEN`] and [`seed_piece_len`], and the planes from
/// `gpu::context::plane_words` through `pack`, so this figure stays tied to
/// the allocations.
pub(crate) fn join_own_buffers_bytes(words: u64, query_bases: u64) -> u64 {
    let words = words as usize;
    let blocks = scan_blocks_len(words) as u64;
    let scan_blocks = scan_blocks_len(starts_len(words)) as u64;
    4 * starts_len(words) as u64
        + 4 * word_tables_len(words) as u64
        + 8 * word_tables_len(words) as u64
        + 8 * blocks
        + 8 * blocks
        + 8 * blocks
        + 4 * scan_blocks
        + 4 * scan_blocks
        + 4 * COUNT_LEN as u64
        + 4 * seed_piece_len(query_bases)
        + 4 * seed_piece_len(query_bases)
        + 2 * 8 * super::context::plane_words(query_bases as usize) as u64
}

/// What the join keeps on one engine between strands.
pub(in crate::gpu) struct Join {
    slice: u32,
    steps: Steps,
    /// `HSPZ_JOIN_ROOM`, `HSPZ_JOIN_GATHERED` and `HSPZ_JOIN_ENTRIES`: the two
    /// capacities and the longest table, for the tests of what happens past them.
    room: Option<u32>,
    gathered: Option<u32>,
    entries: Option<u32>,
    /// The query strand's table. `starts[k]..starts[k + 1]` are the entries of
    /// k-mer `k`.
    starts: DeviceBuffer<u32>,
    positions: DeviceBuffer<u32>,
    /// The stored bases of every entry, as the reference's (`gpu::context::Words`).
    inner: DeviceBuffer<Pair>,
    outer: DeviceBuffer<Pair>,
    /// Rounds up to the end of every word, and the blocks' sums behind them.
    work: DeviceBuffer<u64>,
    block_work: DeviceBuffer<u64>,
    block_hits: DeviceBuffer<u64>,
    work_offsets: DeviceBuffer<u64>,
    /// Survivors of one launch.
    count: DeviceBuffer<u32>,
    /// Anchors that passed the gate, and their places as a list: the gate's own
    /// list may still be in use when they are extended.
    anchors: DeviceBuffer<u64>,
    places: DeviceBuffer<u32>,
    /// The table in which the gathered anchors look for their neighbours; not
    /// used if it did not fit the device once, or with `HSPZ_JOIN_RUNS=0`.
    runs: DeviceBuffer<u64>,
    runs_epoch: u32,
    runs_off: bool,
    cuts: DeviceBuffer<u32>,
    seed_positions: DeviceBuffer<u32>,
    /// The hits of a query position with each k-mer, and the variants they count:
    /// an engine keeps its reference. Then the ranges and their hits.
    ///
    /// After [`Engine::join_blocks`] there is one list of these hits for every block of
    /// the reference, and `range_hits` is the ranges' hits in the first block, then those
    /// in the second, and so on.
    word_hits: Vec<DeviceBuffer<u32>>,
    word_hits_of: Option<u32>,
    range_starts: DeviceBuffer<u32>,
    range_ends: DeviceBuffer<u32>,
    range_hits: DeviceBuffer<u64>,
}

/// How the lossless join tests a hit, by `HSPZ_JOIN_PROOF`. Every way keeps all
/// hits that may pass the score gate, so none changes an output; they differ
/// in how many others they keep and at what price.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Steps {
    /// `two`, the default: `proof::undecided`, and what that leaves is tested
    /// again, finer.
    Two,
    /// `matrix`: as `two`, but the first test is another one, made of a card's
    /// matrix products (`gpu::matrix`).
    #[cfg(feature = "join-matrix-native")]
    Matrix,
    /// `matrix-soft`: the same without the card's instructions, slowly, for
    /// tests on a device that lacks them.
    #[cfg(feature = "join-matrix")]
    Soft,
}

impl Steps {
    fn chosen() -> Fallible<Self> {
        Self::from_value(std::env::var("HSPZ_JOIN_PROOF").ok().as_deref())
    }

    fn from_value(value: Option<&str>) -> Fallible<Self> {
        match value {
            None | Some("" | "two") => Ok(Self::Two),
            #[cfg(feature = "join-matrix-native")]
            Some("matrix") => Ok(Self::Matrix),
            #[cfg(feature = "join-matrix")]
            Some("matrix-soft") => Ok(Self::Soft),
            Some(other) => Err(format!(
                "HSPZ_JOIN_PROOF is `two` (or `matrix`, `matrix-soft` in a build with them), not `{other}`"
            )
            .into()),
        }
    }
}

static STRANDS: AtomicU64 = AtomicU64::new(0);
static PARTS: AtomicU64 = AtomicU64::new(0);
static LAUNCHES: AtomicU64 = AtomicU64::new(0);
static AGAIN: AtomicU64 = AtomicU64::new(0);
static ROUNDS: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);
static PASSED: AtomicU64 = AtomicU64::new(0);
static EXTENSIONS: AtomicU64 = AtomicU64::new(0);
static ENDED: AtomicU64 = AtomicU64::new(0);
static GROUPS: AtomicU64 = AtomicU64::new(0);
static GROUPED: AtomicU64 = AtomicU64::new(0);
static WINDOWS: AtomicU64 = AtomicU64::new(0);
static REFILLS: AtomicU64 = AtomicU64::new(0);

/// How many runs were not merged though merging was asked for, because an
/// extension could pass 2^31; the run says so once each.
pub static NOT_MERGED: AtomicU64 = AtomicU64::new(0);

/// Counts `blocks` reference blocks that are joined as one.
pub fn grouped(blocks: usize) {
    GROUPS.fetch_add(1, Relaxed);
    GROUPED.fetch_add(blocks as u64, Relaxed);
}

/// How many blocks were.
#[cfg(test)]
pub fn blocks_grouped() -> u64 {
    GROUPED.load(Relaxed)
}

/// How many strands were joined, for the tests.
#[cfg(test)]
pub fn strands_joined() -> u64 {
    STRANDS.load(Relaxed)
}

/// An engine's reference is in `count` windows; the report gives the most.
pub(in crate::gpu) fn windowed(count: usize) {
    WINDOWS.fetch_max(count as u64, Relaxed);
}

/// Counts a window's stored bases made again.
pub(in crate::gpu) fn refilled() {
    REFILLS.fetch_add(1, Relaxed);
}

/// The windows' counts so far, for the tests.
#[cfg(test)]
pub fn windows_used() -> (u64, u64) {
    (WINDOWS.load(Relaxed), REFILLS.load(Relaxed))
}

/// One line on standard error about what the run's joins did, if it had any.
/// The counters are the process's, so several joined runs in one process
/// read their sums.
pub fn report() {
    let strands = STRANDS.load(Relaxed);
    if strands == 0 {
        return;
    }
    let (hits, kept, rounds) = (HITS.load(Relaxed), KEPT.load(Relaxed), ROUNDS.load(Relaxed));
    eprintln!(
        "hspz lossless join: strands={strands} parts={} hits={hits} kept={kept} ({:.3}%) rounds={rounds} ({:.1}% of lanes) launches={} again={} passed={} extensions={} ended={}{}{}{}",
        PARTS.load(Relaxed),
        100.0 * kept as f64 / hits.max(1) as f64,
        100.0 * hits as f64 / (32 * rounds.max(1)) as f64,
        LAUNCHES.load(Relaxed),
        AGAIN.load(Relaxed),
        PASSED.load(Relaxed),
        EXTENSIONS.load(Relaxed),
        ENDED.load(Relaxed),
        match GROUPS.load(Relaxed) {
            0 => String::new(),
            n => format!(" blocks={} in {n}", GROUPED.load(Relaxed)),
        },
        match WINDOWS.load(Relaxed) {
            0 | 1 => String::new(),
            n => format!(" windows={n} refills={}", REFILLS.load(Relaxed)),
        },
        digest_note(),
    );
}

/// A test's number from the environment.
pub(in crate::gpu) fn knob(name: &str, least: u32) -> Fallible<Option<u32>> {
    match std::env::var(name) {
        Err(_) => Ok(None),
        Ok(v) => match v.parse::<u32>() {
            Ok(n) if n >= least => Ok(Some(n)),
            _ => Err(format!("{name}={v:?} is not a number of {least} or more").into()),
        },
    }
}

/// A test's byte count from the environment: `knob` for a `u64` value such
/// as `HSPZ_JOIN_TABLES_FREE`, a byte figure beside the device's free bytes.
pub(in crate::gpu) fn knob_u64(name: &str, least: u64) -> Fallible<Option<u64>> {
    match std::env::var(name) {
        Err(_) => Ok(None),
        Ok(v) => match v.parse::<u64>() {
            Ok(n) if n >= least => Ok(Some(n)),
            _ => Err(format!("{name}={v:?} is not a number of {least} or more").into()),
        },
    }
}

/// Lists of these lengths cut into `n` shares of the same size, the last may be smaller: the
/// pieces of each, as the list's number and the places in it.
fn shares(lens: impl Iterator<Item = usize> + Clone, n: usize) -> Vec<Vec<(usize, Range<usize>)>> {
    let size = lens.clone().sum::<usize>().div_ceil(n).max(1);
    let mut out = vec![Vec::new(); n];
    let mut before = 0;
    for (i, len) in lens.enumerate() {
        let mut at = 0;
        while at < len {
            let share = (before + at) / size;
            let end = len.min((share + 1) * size - before);
            out[share].push((i, at..end));
            at = end;
        }
        before += len;
    }
    out
}

/// The query ranges of one strand in ascending order.
///
/// An interval's end is inclusive in LASTZ's seeder, and so in
/// [`crate::seed::chunks`]: the last range of an interval holds the first
/// position of the next one too, and that position is seeded for both. The
/// join's table lists it once, and the HSPs of its seeds go to both ranges.
#[derive(Debug, PartialEq, Eq)]
struct Ranges {
    /// Where each begins and ends, and its place in the caller's list.
    starts: Vec<u32>,
    ends: Vec<u32>,
    places: Vec<usize>,
    /// All positions, each once: the ranges' union as disjoint runs.
    runs: Vec<(u32, u32)>,
    /// The positions that two ranges hold.
    twice: Vec<u32>,
}

impl Ranges {
    fn new(ranges: &[(u32, u32)]) -> Result<Self, String> {
        let mut places: Vec<usize> = (0..ranges.len())
            .filter(|&i| ranges[i].0 < ranges[i].1)
            .collect();
        places.sort_unstable_by_key(|&i| ranges[i]);
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let mut twice = Vec::new();
        for (k, &i) in places.iter().enumerate() {
            let (a, b) = ranges[i];
            if k > 0 {
                let (before, end) = ranges[places[k - 1]];
                if a == before || end > a + 1 {
                    return Err(format!(
                        "internal: the query ranges {before}-{end} and {a}-{b} share more than one's last position"
                    ));
                }
                if a < end {
                    twice.push(a);
                }
            }
            match runs.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => runs.push((a, b)),
            }
        }
        Ok(Self {
            starts: places.iter().map(|&i| ranges[i].0).collect(),
            ends: places.iter().map(|&i| ranges[i].1).collect(),
            places,
            runs,
            twice,
        })
    }

    /// The caller's ranges, one or two, that hold a seed at `at`, a position of
    /// one of them.
    fn holding(&self, at: u32) -> (usize, Option<usize>) {
        let i = self.starts.partition_point(|&s| s <= at) - 1;
        let before = (i > 0 && at < self.ends[i - 1]).then(|| self.places[i - 1]);
        (self.places[i], before)
    }

    /// The caller's ranges that have `most` hits or more: `gpu::chunk_limits` ends a
    /// chunk inside of them.
    fn reaching(&self, hits: &[u64], most: u32) -> Vec<usize> {
        let mut out: Vec<usize> = hits
            .iter()
            .zip(&self.places)
            .filter(|(h, _)| **h >= u64::from(most))
            .map(|(_, &i)| i)
            .collect();
        out.sort_unstable();
        out
    }

    /// The runs in pieces of at most `piece` positions, as start and length.
    fn pieces(&self, piece: u32) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        for &(a, b) in &self.runs {
            let mut at = a;
            while at < b {
                let n = (b - at).min(piece);
                out.push((at, n));
                at += n;
            }
        }
        out
    }
}

/// The places `from..to` in about `parts` runs of equal length, at least two.
fn cut(from: usize, to: usize, parts: u32) -> Vec<(usize, usize)> {
    let step = (to - from).div_ceil(parts.max(2) as usize);
    (from..to)
        .step_by(step)
        .map(|a| (a, (a + step).min(to)))
        .collect()
}

/// Rounds of the next launch: as many as should fill four fifths of `room` at
/// the last one's survivors per round, and at most four times as many as those.
fn next_rounds(room: u32, per_round: f64, last: u64) -> u64 {
    ((f64::from(room) * 0.8 / per_round.max(1e-9)) as u64)
        .min(last.saturating_mul(4))
        .clamp(1, MAX_ROUNDS)
}

/// Exclusive prefix sums in place; returns the total.
fn exclusive(sums: &mut [u64]) -> u64 {
    let mut total = 0u64;
    for s in sums {
        let n = *s;
        *s = total;
        total += n;
    }
    total
}

/// The same for sums whose total must stay below 2^32.
fn exclusive_u32(sums: &mut [u32]) -> Result<u32, String> {
    let mut total = 0u32;
    for s in sums {
        let n = *s;
        *s = total;
        total = total
            .checked_add(n)
            .ok_or("internal: a count of the join exceeds 32 bits")?;
    }
    Ok(total)
}

/// One thread per item in blocks of [`SCAN_BLOCK`].
fn by_block(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(SCAN_BLOCK), 1, 1),
        block_dim: (SCAN_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// `HSPZ_JOIN_GATHERED`'s bound: the value, or
/// the refusal naming it, as a pure function of the knob's value.
pub(crate) fn gathered_checked(v: Option<u32>) -> Result<Option<u32>, String> {
    match v {
        Some(n) if u64::from(n) > MAX_GATHERED => Err(format!(
            "HSPZ_JOIN_GATHERED={n} is above {MAX_GATHERED}, the most this build takes"
        )),
        gathered => Ok(gathered),
    }
}

/// The gathered and proof knobs as pure functions of their values: the
/// gathered bound of [`gathered_checked`] and the proof value of
/// [`Steps::from_value`]. `Ok(())` when both pass, the refusals naming them
/// otherwise, in that order.
fn check_join_env_values(proof: Option<&str>, gathered: Option<u32>) -> Fallible<()> {
    gathered_checked(gathered)?;
    Steps::from_value(proof)?;
    Ok(())
}

/// Reads and checks the join's environment knobs: `HSPZ_JOIN_GATHERED`,
/// `HSPZ_JOIN_PROOF`, `HSPZ_JOIN_SLICE`, `HSPZ_JOIN_ROOM`,
/// `HSPZ_JOIN_ENTRIES`, `HSPZ_JOIN_RUNS`, `HSPZ_JOIN_WINDOW_WORDS` and
/// `HSPZ_JOIN_TABLES_FREE` (a byte figure the proof-tables memory rule reads
/// in the context's build, beside the device's free bytes), with the same
/// checks and texts as their uses in [`Join::new`] and in the context's
/// window cuts (`knob` for the numbers, [`check_join_env_values`] for the
/// gathered bound and the proof value, which reads the proof knob's value
/// here as [`Steps::chosen`] does). `Ok(())` when every value passes.
pub(crate) fn check_join_env() -> Fallible<()> {
    let gathered = knob("HSPZ_JOIN_GATHERED", 1)?;
    check_join_env_values(std::env::var("HSPZ_JOIN_PROOF").ok().as_deref(), gathered)?;
    knob("HSPZ_JOIN_SLICE", 1)?;
    knob("HSPZ_JOIN_ROOM", 32)?;
    knob("HSPZ_JOIN_ENTRIES", 1)?;
    knob("HSPZ_JOIN_RUNS", 0)?;
    knob("HSPZ_JOIN_WINDOW_WORDS", 1)?;
    knob_u64("HSPZ_JOIN_TABLES_FREE", 0)?;
    Ok(())
}

impl Join {
    fn new(stream: &CudaStream) -> Fallible<Self> {
        let gathered = gathered_checked(knob("HSPZ_JOIN_GATHERED", 1)?)?;
        // SAFETY: empty, and grown before anything is read from them.
        unsafe {
            Ok(Self {
                slice: knob("HSPZ_JOIN_SLICE", 1)?.unwrap_or(SLICE),
                steps: Steps::chosen()?,
                // A round has up to 32 survivors.
                room: knob("HSPZ_JOIN_ROOM", 32)?,
                gathered,
                entries: knob("HSPZ_JOIN_ENTRIES", 1)?,
                starts: uninitialized(stream, 0)?,
                positions: uninitialized(stream, 0)?,
                inner: uninitialized(stream, 0)?,
                outer: uninitialized(stream, 0)?,
                work: uninitialized(stream, 0)?,
                block_work: uninitialized(stream, 0)?,
                block_hits: uninitialized(stream, 0)?,
                work_offsets: uninitialized(stream, 0)?,
                count: uninitialized(stream, 0)?,
                anchors: uninitialized(stream, 0)?,
                places: uninitialized(stream, 0)?,
                runs: uninitialized(stream, 0)?,
                runs_epoch: 0,
                runs_off: knob("HSPZ_JOIN_RUNS", 0)? == Some(0),
                cuts: uninitialized(stream, 0)?,
                seed_positions: uninitialized(stream, 0)?,
                word_hits: Vec::new(),
                word_hits_of: None,
                range_starts: uninitialized(stream, 0)?,
                range_ends: uninitialized(stream, 0)?,
                range_hits: uninitialized(stream, 0)?,
            })
        }
    }
}

/// The list grid is used up to this many hits. Above it the walk's u32
/// arithmetic has no margin (it is safe to `2^31 - 64`), so the fixed grid is used.
const JOIN_GATE_LIST_MAX: u32 = 1 << 30;

/// `join_gate` uses the `ceil(n / HSP_THREADS)` list grid (at least
/// one block) only when `list` is set and `n <= JOIN_GATE_LIST_MAX`, so each
/// block takes one run of neighbouring hits and ends, and otherwise uses the
/// fixed `hsp_blocks` grid whose blocks walk the whole list with a grid stride.
/// Which block handles a hit cannot change its keep bit, so this changes only
/// launch geometry, not the gate's result, whichever grid is chosen.
fn join_gate_blocks(hsp_blocks: u32, n: u32, list: bool) -> u32 {
    if list && n <= JOIN_GATE_LIST_MAX {
        n.div_ceil(HSP_THREADS).max(1)
    } else {
        hsp_blocks
    }
}

/// Whether the score gate kernel's walk cannot wrap for this grid and `n`.
/// The kernel adds its grid stride to `base` in `u32`, so this guards the
/// final `base + stride` against wrapping into already-handled chunks.
fn join_gate_walk_fits(blocks: u32, n: u32) -> bool {
    let Some(stride) = (NUM_WARPS as u32)
        .checked_mul(blocks)
        .and_then(|stride| stride.checked_mul(32))
    else {
        return false;
    };
    if n == 0 {
        return true;
    }
    let last = ((n - 1) / 32) * 32;
    last.checked_add(stride).is_some()
}

/// `HSPZ_JOIN_GATE_ORDER` decides `join_gate`'s grid order, read
/// once. Unset, empty or `grid`: false, the fixed grid. `list`: true, one run
/// of neighbouring hits per block (see [`join_gate_blocks`]). Any other value
/// warns once and uses `grid`.
fn join_gate_list() -> bool {
    static REQUEST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQUEST.get_or_init(|| match std::env::var("HSPZ_JOIN_GATE_ORDER").as_deref() {
        Err(_) | Ok("" | "grid") => false,
        Ok("list") => {
            eprintln!("hspz join gate: order=list");
            true
        }
        Ok(other) => {
            eprintln!("warning: HSPZ_JOIN_GATE_ORDER={other} is not grid or list; using grid");
            false
        }
    })
}

impl Engine {
    /// Seeds one strand of the resident query over `ranges` and returns the HSPs
    /// of each, as [`Engine::seed_and_filter`] would find them behind the same
    /// test, duplicates included. It also says which ranges that function would
    /// end at `--max-hits`; for [`Engine::without_join`].
    pub fn join_strand(
        &mut self,
        rev: bool,
        shape: &Shape,
        transitions: bool,
        ranges: &[(u32, u32)],
    ) -> Fallible<StrandHsps> {
        if cfg!(feature = "counters") {
            return Err("--join cannot run in a build with `counters`".into());
        }
        match &self.context {
            None => return Err("internal: the join needs the bases beside the seeds".into()),
            Some(x) if x.query_swap != self.query_swaps => {
                return Err("internal: the join has another query's bases".into());
            }
            Some(_) => {}
        }
        let mut j = match self.join.take() {
            Some(j) => j,
            None => Join::new(&self.stream)?,
        };
        STRANDS.fetch_add(1, Relaxed);
        let out = self.join_parts(&mut j, rev, shape, transitions, ranges);
        self.join = Some(j);
        out
    }

    /// The engine's reference is several blocks laid end to end, and these are
    /// where each one's own lists end. From here on [`Engine::join_strand`] counts every
    /// block's hits by themselves, so that a chunk ends where it does in that block alone.
    pub fn join_blocks(
        &mut self,
        index_tables: &[Vec<u32>],
        shape: &Shape,
        transitions: bool,
    ) -> Fallible<()> {
        let words = self.index_table.len();
        if index_tables.iter().any(|t| t.len() != words) {
            return Err("internal: the blocks' seed is not the engine's".into());
        }
        let variants = if transitions {
            shape.transition_mask()
        } else {
            0
        };
        let mut j = match self.join.take() {
            Some(j) => j,
            None => Join::new(&self.stream)?,
        };
        let mut word_hits = Vec::with_capacity(index_tables.len());
        for index_table in index_tables {
            let index_table = DeviceBuffer::from_host(&self.stream, index_table)?;
            let stage = self.stage();
            // SAFETY: the kernel writes every word's count.
            word_hits.push(unsafe {
                let mut hits = uninitialized(&self.stream, word_tables_len(words))?;
                self.module.join_word_hits(
                    &self.stream,
                    elementwise(),
                    &index_table,
                    variants,
                    words as u32,
                    &mut hits,
                )?;
                hits
            });
            self.end_stage(stage, "join range hits")?;
            // Until here the kernel reads the block's table.
            self.sync_pipeline()?;
        }
        (j.word_hits, j.word_hits_of) = (word_hits, Some(variants));
        self.join = Some(j);
        Ok(())
    }

    /// The HSPs of one range as they are without the join: from a chunk that ends
    /// wherever its hits reach `--max-hits`, and without duplicates only between
    /// those ends. Every hit goes to the score gate.
    pub fn without_join(
        &mut self,
        rev: bool,
        shape: &Shape,
        transitions: bool,
        range: (u32, u32),
    ) -> Fallible<Vec<SegmentPair>> {
        ENDED.fetch_add(1, Relaxed);
        if self.pos_table.is_empty() && self.join_reference() > 0 {
            return Err("internal: the seed lookup needs the whole position table, which the join's windows replaced".into());
        }
        // It may need the memory of the join's tables, which are made anew for the
        // next strand; no kernel may be left that reads them.
        if self.join.is_some() {
            self.stream.synchronize()?;
            self.pipeline_syncs += 1;
            self.join = None;
        }
        // The lossless test is the join's, and the sieve's hits are not all hits.
        let bases = self.context.take();
        self.async_seed_copy = false;
        let hsps = self
            .generate_seeds(0, rev, range, shape, transitions)
            .and_then(|_| self.seed_and_filter(0, rev));
        self.context = bases;
        Ok(hsps?.hsps)
    }

    /// [`Engine::join_strand`], in as many parts as the device's memory asks for.
    fn join_parts(
        &mut self,
        j: &mut Join,
        rev: bool,
        shape: &Shape,
        transitions: bool,
        ranges: &[(u32, u32)],
    ) -> Fallible<StrandHsps> {
        let mut out = StrandHsps::new(ranges.len());
        // What is left to do, the next part last.
        let mut left = vec![(0, ranges.len())];
        while let Some((from, to)) = left.pop() {
            match self.join_part(j, rev, shape, transitions, &ranges[from..to])? {
                Part::Done(part) => {
                    PARTS.fetch_add(1, Relaxed);
                    out.add(from, part);
                }
                Part::Cut(parts) => {
                    if to - from < 2 {
                        return Err(format!(
                            "the join's table of one query chunk ({} positions) does not fit the device ({:.1} GiB free)",
                            ranges[from].1 - ranges[from].0,
                            device_memory().0 as f64 / (1u64 << 30) as f64
                        )
                        .into());
                    }
                    left.extend(cut(from, to, parts).into_iter().rev());
                }
            }
        }
        Ok(out)
    }

    fn join_part(
        &mut self,
        j: &mut Join,
        rev: bool,
        shape: &Shape,
        transitions: bool,
        ranges: &[(u32, u32)],
    ) -> Fallible<Part> {
        let order = Arc::new(Ranges::new(ranges)?);
        let mut out = StrandHsps::new(ranges.len());
        let variants = if transitions {
            shape.transition_mask()
        } else {
            0
        };
        if variants.count_ones() > 31 {
            return Err("internal: the join has a warp's lanes for 32 word lists at most".into());
        }
        let n = match self.join_table(j, rev, shape, &order, Some(variants))? {
            Ok(n) => n,
            Err(parts) => return Ok(Part::Cut(parts)),
        };
        out.seeds = u64::from(n) * (1 + u64::from(variants.count_ones()));
        if n == 0 || self.join_reference() == 0 {
            return Ok(Part::Done(out));
        }
        let ranges = order.starts.len();
        let hits = copy_prefix(&j.range_hits, &self.stream, j.word_hits.len() * ranges)?;
        self.absorb_sync()?;
        for (block, hits) in hits.chunks(ranges).enumerate() {
            let reaching = order.reaching(hits, self.max_hits);
            out.ended.extend(reaching.into_iter().map(|i| (block, i)));
        }
        let (rounds, hits) = self.join_plan(j, variants)?;
        out.hits = hits;
        HITS.fetch_add(hits, Relaxed);
        ROUNDS.fetch_add(rounds, Relaxed);
        if rounds == 0 {
            return Ok(Part::Done(out));
        }

        let (room, gathered) = self.join_rooms(j);
        // SAFETY: the cuts are read by `join_extend`'s kernels alone, which are
        // queued after this copy; `order` outlives them.
        unsafe {
            reserve(
                &mut j.anchors,
                &self.stream,
                gathered as usize,
                &mut self.pipeline_syncs,
            )?;
            reserve(
                &mut self.buf_anchor,
                &self.stream,
                room as usize,
                &mut self.pipeline_syncs,
            )?;
            upload(
                &mut j.cuts,
                &self.stream,
                &order.starts,
                &mut self.pipeline_syncs,
            )?;
        }
        let mut waiting = 0u32;
        // A first guess: one hit in eight survives.
        let (mut per_round, mut last) = (4.0f64, MAX_ROUNDS);
        // The rounds of one window after the other, all gathered alike.
        let windowed = self.join_spans(j, rounds)?;
        let whole = windowed.is_none().then_some((None, 0, rounds));
        for (window, first, end) in windowed.into_iter().flatten().chain(whole) {
            if let Some(w) = window {
                self.context_window(w)?;
            }
            let mut at = first;
            while at < end {
                let ask = next_rounds(room, per_round, last).min(end - at);
                let n = self.join_launch(j, window, variants, at, at + ask, room)?;
                LAUNCHES.fetch_add(1, Relaxed);
                (per_round, last) = (f64::from(n) / ask as f64, ask);
                if n > room {
                    // Nothing is dropped: the same rounds again, as many as fit.
                    AGAIN.fetch_add(1, Relaxed);
                    continue;
                }
                at += ask;
                KEPT.fetch_add(u64::from(n), Relaxed);
                if n == 0 {
                    continue;
                }
                self.context_digest(rev, n, &order.twice)?;
                let passed = self.join_gate(rev, n)?;
                PASSED.fetch_add(u64::from(passed), Relaxed);
                let mut from = 0u32;
                while from < passed {
                    if waiting == gathered {
                        self.join_extend(j, rev, waiting, &order, &mut out)?;
                        waiting = 0;
                    }
                    let n = (passed - from).min(gathered - waiting);
                    let stage = self.stage();
                    // SAFETY: `from + n` ids were emitted, each a slot of the
                    // launch's anchors, and `waiting + n` places are reserved.
                    unsafe {
                        self.module.join_gather(
                            &self.stream,
                            elementwise(),
                            &self.buf_survivors,
                            &self.buf_anchor,
                            from,
                            n,
                            waiting,
                            &mut j.anchors,
                        )?;
                    }
                    self.end_stage(stage, "join gather")?;
                    from += n;
                    waiting += n;
                }
            }
        }
        if waiting > 0 {
            self.join_extend(j, rev, waiting, &order, &mut out)?;
        }
        // As `seed_and_filter`: no work is left behind on the stream.
        if !self.pending.is_empty() {
            self.sync_pipeline()?;
        }
        Ok(Part::Done(out))
    }

    /// The strand's k-mers at every position of `order`, listed with their
    /// context words. Returns how many positions have one, or, if so many are
    /// too many for one table, the number of parts to cut them into. With `count`,
    /// the word lists a position's seeds reach beside its own, `j.range_hits` then
    /// holds every range's hits.
    fn join_table(
        &mut self,
        j: &mut Join,
        rev: bool,
        shape: &Shape,
        order: &Ranges,
        count: Option<u32>,
    ) -> Fallible<Result<u32, u32>> {
        let words = self.index_table.len();
        if words != 1 << (2 * shape.kmer_size) || shape.size as u32 != self.seed_size {
            return Err("internal: the join's seed is not the engine's".into());
        }
        if order
            .runs
            .iter()
            .any(|r| r.1.saturating_add(self.seed_size - 1) > self.query_len)
        {
            return Err("internal: a query range of the join ends past the query".into());
        }
        if self.seed_shape.is_empty() {
            let pos: Vec<u32> = shape.pos.iter().map(|&p| p as u32).collect();
            self.seed_shape = DeviceBuffer::from_host(&self.stream, &pos)?;
        }
        // One count per word, and an entry past the last that stays empty.
        let len = starts_len(words);
        // SAFETY: cleared right below, over the whole length that is used.
        unsafe {
            reserve(&mut j.starts, &self.stream, len, &mut self.pipeline_syncs)?;
            cuda_core::memory::memset_d8_async(
                j.starts.cu_deviceptr(),
                0,
                len * size_of::<u32>(),
                self.stream.cu_stream(),
            )?;
        }
        let pieces = order.pieces(PIECE);
        for &(start, n) in &pieces {
            self.join_kmers(rev, start, n)?;
            let stage = self.stage();
            // SAFETY: `n` k-mers, each below `words` or the invalid one.
            unsafe {
                self.module.join_count(
                    &self.stream,
                    elementwise(),
                    &self.buf_seed_kmer,
                    n,
                    j.starts.cu_deviceptr() as *mut u32,
                )?;
            }
            self.end_stage(stage, "join count")?;
        }

        // Ends of the lists: the counts' running sums.
        let blocks = scan_blocks_len(len);
        let stage = self.stage();
        // SAFETY: one sum per launched block, over `len` counts.
        unsafe {
            reserve(
                &mut self.scr_hit_sums,
                &self.stream,
                blocks,
                &mut self.pipeline_syncs,
            )?;
            self.module.scan_blocks(
                &self.stream,
                by_block(len as u32),
                &mut j.starts,
                &mut self.scr_hit_sums,
                len as u32,
            )?;
        }
        self.end_stage(stage, "join scan")?;
        let mut sums = copy_prefix(&self.scr_hit_sums, &self.stream, blocks)?;
        self.absorb_sync()?;
        let total = exclusive_u32(&mut sums)?;
        if total == 0 {
            return Ok(Ok(0));
        }
        let parts = self.join_cuts(j, total)?;
        if parts > 1 {
            return Ok(Err(parts));
        }
        let stage = self.stage();
        // SAFETY: block `b` adds offset `b`; `sums` lives until the stream has
        // been waited for below.
        unsafe {
            upload(
                &mut self.buf_seed_offsets,
                &self.stream,
                &sums,
                &mut self.pipeline_syncs,
            )?;
            self.module.add_block_offsets(
                &self.stream,
                by_block(len as u32),
                &mut j.starts,
                &self.buf_seed_offsets,
                len as u32,
            )?;
        }
        self.end_stage(stage, "join scan")?;

        let t = Instant::now();
        let x = self.context.as_ref().expect("checked by the caller");
        let (len, syncs) = (total as usize, &mut self.pipeline_syncs);
        // SAFETY: the scatter writes every one of the `total` positions, and the
        // fill both words or pairs of each, before anything reads them.
        unsafe {
            reserve(&mut j.positions, &self.stream, len, syncs)?;
            match &x.words {
                Words::Proof { .. } => {
                    reserve(&mut j.inner, &self.stream, len, syncs)?;
                    reserve(&mut j.outer, &self.stream, len, syncs)?;
                }
            }
        }
        self.phases.add("alloc join tables", t.elapsed());
        if let Some(variants) = count {
            self.join_word_hits(j, variants, order)?;
        }
        for &(start, n) in &pieces {
            // The k-mers of a single piece are still there.
            if pieces.len() > 1 {
                self.join_kmers(rev, start, n)?;
            }
            let stage = self.stage();
            // SAFETY: the k-mers that were counted, so every list is filled from
            // its end down to its start.
            unsafe {
                self.module.join_scatter(
                    &self.stream,
                    elementwise(),
                    &self.buf_seed_kmer,
                    start,
                    n,
                    j.starts.cu_deviceptr() as *mut u32,
                    &mut j.positions,
                )?;
            }
            self.end_stage(stage, "join scatter")?;
            if count.is_some() {
                self.join_range_hits(j, start, n, order.starts.len() as u32)?;
            }
        }
        let x = self.context.as_ref().expect("checked by the caller");
        let stage = self.stage();
        // SAFETY: `total` positions, all bases of the strand these planes were
        // packed from.
        unsafe {
            match &x.words {
                Words::Proof { .. } => self.module.proof_fill(
                    &self.stream,
                    elementwise(),
                    &j.positions,
                    &x.query[rev as usize],
                    x.free,
                    self.seed_size,
                    total,
                    &mut j.inner,
                    &mut j.outer,
                )?,
            }
        }
        self.end_stage(stage, "join context")?;
        // `sums` is still being read until here.
        self.sync_pipeline()?;
        Ok(Ok(total))
    }

    /// Makes ready for [`Engine::join_range_hits`]: the hits of every k-mer's
    /// positions, the ranges of `order`, and a total of zero for each.
    fn join_word_hits(&mut self, j: &mut Join, variants: u32, order: &Ranges) -> Fallible<()> {
        let words = self.index_table.len();
        let stage = self.stage();
        // SAFETY: the kernel writes every word's count; `order` is the caller's and
        // outlives the copies, which the next wait of its strand ends.
        unsafe {
            let syncs = &mut self.pipeline_syncs;
            if j.word_hits_of != Some(variants) {
                if j.word_hits.len() > 1 {
                    return Err("internal: the blocks' hits are counted for another seed".into());
                }
                let mut hits = match j.word_hits.pop() {
                    Some(hits) => hits,
                    None => uninitialized(&self.stream, word_tables_len(words))?,
                };
                self.module.join_word_hits(
                    &self.stream,
                    elementwise(),
                    &self.index_table,
                    variants,
                    words as u32,
                    &mut hits,
                )?;
                j.word_hits.push(hits);
                j.word_hits_of = Some(variants);
            }
            upload(&mut j.range_starts, &self.stream, &order.starts, syncs)?;
            upload(&mut j.range_ends, &self.stream, &order.ends, syncs)?;
            let totals = j.word_hits.len() * order.starts.len();
            reserve(&mut j.range_hits, &self.stream, totals, syncs)?;
            cuda_core::memory::memset_d8_async(
                j.range_hits.cu_deviceptr(),
                0,
                totals * size_of::<u64>(),
                self.stream.cu_stream(),
            )?;
        }
        self.end_stage(stage, "join range hits")?;
        Ok(())
    }

    /// Adds the hits of the `n` positions from `start` on, whose k-mers are in
    /// `buf_seed_kmer`, to the totals of their ranges, block by block.
    fn join_range_hits(&mut self, j: &mut Join, start: u32, n: u32, ranges: u32) -> Fallible<()> {
        let stage = self.stage();
        let totals = j.range_hits.cu_deviceptr() as *mut u64;
        for (block, word_hits) in j.word_hits.iter().enumerate() {
            // SAFETY: the positions are the ranges' own, every k-mer is below the number
            // of words or the invalid one, and every block has a total for every range.
            unsafe {
                self.module.join_range_hits(
                    &self.stream,
                    by_block(n.div_ceil(RANGE_ROWS)),
                    &self.buf_seed_kmer,
                    start,
                    n,
                    RANGE_ROWS,
                    word_hits,
                    &j.range_starts,
                    &j.range_ends,
                    ranges,
                    totals.add(block * ranges as usize),
                )?;
            }
        }
        self.end_stage(stage, "join range hits")?;
        Ok(())
    }

    /// Into how many parts a table of `total` positions must be cut: one if the
    /// device holds a table as long already, or if a new one takes at most half
    /// of the memory there is. The other half is for what the launches find.
    fn join_cuts(&mut self, j: &mut Join, total: u32) -> Fallible<u32> {
        if let Some(most) = j.entries {
            return Ok(total.div_ceil(most));
        }
        let held = j.positions.len() as u64;
        if u64::from(total) <= held {
            return Ok(1);
        }
        // A position and its stored bases.
        let entry = 4 + self
            .context
            .as_ref()
            .expect("checked by the caller")
            .words
            .entry_bytes();
        // A grouped engine's `word_hits` tables are made by `join_blocks`
        // before a strand, so an empty vec is one block's missing table.
        let pending = join_pending_buffers_bytes(
            self.index_table.len(),
            usize::from(j.word_hits.is_empty()),
            j.work.len(),
            j.block_work.len(),
            j.block_hits.len(),
            j.work_offsets.len(),
        );
        let most = |free: u64| join_most_entries(held, free, entry, pending);
        if u64::from(total) > most(device_memory().0 as u64) {
            // What an earlier strand's anchors took is made anew when needed.
            self.stream.synchronize()?;
            self.pipeline_syncs += 1;
            // SAFETY: empty, and no kernel is left that reads the old ones.
            unsafe {
                self.buf_anchor = uninitialized(&self.stream, 0)?;
                j.anchors = uninitialized(&self.stream, 0)?;
                j.runs = uninitialized(&self.stream, 0)?;
            }
            j.runs_epoch = 0;
        }
        Ok(u64::from(total)
            .div_ceil(most(device_memory().0 as u64).max(1))
            .min(u64::from(total)) as u32)
    }

    /// The k-mers of `n` positions from `start` on, into `buf_seed_kmer`, by the
    /// device seeder's own kernels.
    fn join_kmers(&mut self, rev: bool, start: u32, n: u32) -> Fallible<()> {
        if n > PIECE {
            return Err(
                format!("internal: a piece of {n} query positions is longer than {PIECE}").into(),
            );
        }
        let query = if rev {
            &self.query_rc_seq
        } else {
            &self.query_seq
        };
        let stage = super::Stage::begin(&self.stream, self.timing);
        // SAFETY: both arrays are written over `n`; the windows end inside the
        // query (checked by the caller).
        unsafe {
            reserve(
                &mut self.buf_seed_kmer,
                &self.stream,
                seed_piece_len(u64::from(n)) as usize,
                &mut self.pipeline_syncs,
            )?;
            reserve(
                &mut self.buf_hit_num,
                &self.stream,
                seed_piece_len(u64::from(n)) as usize,
                &mut self.pipeline_syncs,
            )?;
            self.module.seed_kmers(
                &self.stream,
                elementwise(),
                query,
                &self.seed_shape,
                self.seed_size,
                start,
                n,
                1,
                &mut self.buf_seed_kmer,
                &mut self.buf_hit_num,
            )?;
        }
        self.end_stage(stage, "seed k-mers")?;
        Ok(())
    }

    /// Every word's work as a running sum in `j.work`. Returns the rounds and
    /// the hits of all.
    fn join_plan(&mut self, j: &mut Join, variants: u32) -> Fallible<(u64, u64)> {
        let words = self.index_table.len() as u32;
        let blocks = scan_blocks_len(words as usize);
        let stage = self.stage();
        // SAFETY: the kernel writes a sum for every word and two for every block.
        unsafe {
            for (buf, len) in [
                (&mut j.work, word_tables_len(words as usize)),
                (&mut j.block_work, blocks),
                (&mut j.block_hits, blocks),
            ] {
                reserve(buf, &self.stream, len, &mut self.pipeline_syncs)?;
            }
            self.module.join_work(
                &self.stream,
                by_block(words),
                &self.index_table,
                &j.starts,
                variants,
                words,
                &mut j.work,
                &mut j.block_work,
                &mut j.block_hits,
            )?;
        }
        self.end_stage(stage, "join work")?;
        let mut sums = copy_prefix(&j.block_work, &self.stream, blocks)?;
        let hits = copy_prefix(&j.block_hits, &self.stream, blocks)?
            .iter()
            .sum();
        self.absorb_sync()?;
        let rounds = exclusive(&mut sums);
        let stage = self.stage();
        // SAFETY: block `b` adds offset `b`, and `sums` outlives the wait.
        unsafe {
            upload(
                &mut j.work_offsets,
                &self.stream,
                &sums,
                &mut self.pipeline_syncs,
            )?;
            self.module.join_work_offsets(
                &self.stream,
                by_block(words),
                &mut j.work,
                &j.work_offsets,
                words,
            )?;
        }
        self.end_stage(stage, "join work")?;
        self.sync_pipeline()?;
        Ok((rounds, hits))
    }

    /// Positions of the reference the join has: the whole table's, or the windows',
    /// which may have replaced it.
    fn join_reference(&self) -> usize {
        match self.context.as_ref().and_then(|x| x.windows.as_ref()) {
            Some(windows) => windows.entries(),
            None => self.pos_table.len(),
        }
    }

    /// The rounds `0..rounds` of the plan by window, as the window and its first
    /// round and the end of its last, beginning with the window whose bases are on the device
    /// and leaving out those without any; `None` without windows. A window's
    /// lists are those of the whole table, so its rounds are the plan's of its words, and
    /// they begin where the running sum of the word before its first one ends.
    #[allow(clippy::type_complexity)]
    fn join_spans(
        &mut self,
        j: &Join,
        rounds: u64,
    ) -> Fallible<Option<Vec<(Option<usize>, u64, u64)>>> {
        let Some(windows) = self.context.as_ref().and_then(|x| x.windows.as_ref()) else {
            return Ok(None);
        };
        let (count, first) = (windows.count(), windows.first());
        // A window after the first begins at a word of its own: the first has an entry.
        let words = windows.words[1..count].to_vec();
        let mut ends = vec![0u64];
        let mut one = Vec::with_capacity(1);
        for word in words {
            copy_range_into(&j.work, &self.stream, word - 1, 1, &mut one)?;
            self.absorb_sync()?;
            ends.push(one[0]);
        }
        ends.push(rounds);
        let span = |w: usize| (Some(w), ends[w], ends[w + 1]);
        let order = (0..count).map(|k| (first + k) % count).map(span);
        Ok(Some(order.filter(|s| s.1 < s.2).collect()))
    }

    /// How many anchors a launch may write and how many are gathered before they
    /// are extended: three quarters of the free memory, shared by both, and what
    /// the buffers hold already.
    fn join_rooms(&self, j: &Join) -> (u32, u32) {
        let spare = device_memory().0 as u64 / 8 * 3;
        let room = (spare / ROOM_BYTES)
            .max(self.buf_anchor.len() as u64)
            .clamp(1 << 20, MAX_ROOM) as u32;
        let gathered = (spare / GATHERED_BYTES)
            .max(j.anchors.len() as u64)
            .clamp(1 << 16, MAX_GATHERED) as u32;
        (j.room.unwrap_or(room), j.gathered.unwrap_or(gathered))
    }

    /// Runs the rounds `begin..end` and leaves their survivors in `buf_anchor`.
    /// Returns how many there are, which may be more than `room`: then only the
    /// count is of use. The rounds are those of `window` if there are windows,
    /// and that window's bases are on the device.
    fn join_launch(
        &mut self,
        j: &mut Join,
        window: Option<usize>,
        variants: u32,
        begin: u64,
        end: u64,
        room: u32,
    ) -> Fallible<u32> {
        let x = self.context.as_ref().expect("checked by the caller");
        // A window's own list ends and positions, numbered as its stored bases are.
        let (ends, positions) = match (window, &x.windows) {
            (Some(w), Some(windows)) => (&windows.ends[w], &windows.positions[w]),
            _ => (&self.index_table, &self.pos_table),
        };
        let warps = (end - begin).div_ceil(u64::from(j.slice)) as u32;
        let grid = LaunchConfig {
            grid_dim: (warps.div_ceil(NUM_WARPS as u32), 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let stage = self.stage();
        // SAFETY: the tables are those of this reference and this strand, the
        // rounds are within the plan made from them, and the anchors have `room`
        // places. The zero is a constant, alive as long as the program.
        let name = unsafe {
            upload(
                &mut j.count,
                &self.stream,
                &[0u32; COUNT_LEN],
                &mut self.pipeline_syncs,
            )?;
            match &x.words {
                Words::Proof {
                    inner,
                    outer,
                    scores,
                    ..
                } => {
                    let s = scores.ok_or("internal: the join has no scores for its query")?;
                    let (open, keep) = s.limits(self.xdrop, self.gate_thresh).ok_or_else(|| {
                        format!(
                            "the join's test cannot hold --xdrop {} and --hspthresh {}: with its margin {} they leave 32 bits",
                            self.xdrop, self.gate_thresh, s.margin
                        )
                    })?;
                    macro_rules! launch {
                        ($grid:expr, $kernel:ident, $($rule:expr),+) => {{
                            self.module.$kernel(
                                &self.stream,
                                $grid,
                                ends,
                                positions,
                                inner,
                                outer,
                                &j.starts,
                                &j.positions,
                                &j.inner,
                                &j.outer,
                                &j.work,
                                variants,
                                self.seed_size,
                                x.free,
                                $($rule),+,
                                s.weak,
                                s.strong,
                                open,
                                keep,
                                begin,
                                end,
                                j.slice,
                                room,
                                &mut j.count,
                                &mut self.buf_anchor,
                            )?;
                            stringify!($kernel)
                        }};
                    }
                    let (mismatch, transversion) = (s.um - s.uti, s.uti - s.utv);
                    let rule = Rule::new(x.free, s.um, mismatch, transversion, s.weaker());
                    // The products' bound, if there is one for these scores, and
                    // one warp to a block.
                    #[cfg(feature = "join-matrix")]
                    let gains = Gains::new(x.free, &s, -open);
                    #[cfg(feature = "join-matrix")]
                    let warps = LaunchConfig {
                        grid_dim: (warps, 1, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    match j.steps {
                        #[cfg(feature = "join-matrix-native")]
                        Steps::Matrix if let Some(g) = gains => {
                            launch!(warps, proof_join_matrix, rule, g)
                        }
                        #[cfg(feature = "join-matrix")]
                        Steps::Soft if let Some(g) = gains => {
                            launch!(warps, proof_join_matrix_soft, rule, g)
                        }
                        _ => launch!(grid, proof_join_two, rule),
                    }
                }
            }
        };
        self.end_stage(stage, name)?;
        let n = copy_prefix(&j.count, &self.stream, 1)?[0];
        self.absorb_sync()?;
        Ok(n)
    }

    /// The score gate over the first `n` anchors of `buf_anchor`, as a chunk
    /// without the bucket pass takes it. Leaves the places of those that pass in
    /// `buf_survivors` and returns how many.
    fn join_gate(&mut self, rev: bool, n: u32) -> Fallible<u32> {
        let query = if rev {
            &self.query_rc_seq
        } else {
            &self.query_seq
        };
        let blocks = join_gate_blocks(self.hsp_blocks, n, join_gate_list());
        if !join_gate_walk_fits(blocks, n) {
            return Err(format!(
                "internal: the score gate cannot walk {n} hits on a grid of {blocks} blocks (32-bit positions): lower HSPZ_JOIN_ROOM"
            )
            .into());
        }
        let grid = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (HSP_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let strand = rev as usize;
        let bits = self.sieve.args.is_some();
        let items = if bits { n.div_ceil(32) } else { n };
        let stage = super::Stage::begin(&self.stream, self.timing);
        if let Some((um, ua, ub, ubias)) = self.sieve.args {
            let words = self.sieve.words.0 | self.sieve.words.1 << 8;
            // SAFETY: the gate writes every word of flags.
            unsafe {
                reserve(
                    &mut self.buf_flags_bits,
                    &self.stream,
                    items as usize,
                    &mut self.pipeline_syncs,
                )?;
            }
            macro_rules! launch {
                ($kernel:ident) => {
                    self.module.$kernel(
                        &self.stream,
                        grid,
                        &self.ref_seq,
                        query,
                        self.ref_len,
                        self.query_len,
                        &self.sub_mat,
                        self.xdrop,
                        self.gate_thresh,
                        n,
                        &self.buf_anchor,
                        &mut self.buf_flags_bits,
                        &self.sieve.ref_pk,
                        &self.sieve.qry_pk[strand],
                        &self.sieve.qry_bad[strand],
                        um,
                        ua,
                        ub,
                        ubias,
                        0,
                        words,
                        &mut self.sieve.cand_bits,
                    )?
                };
            }
            // SAFETY: as the same launches of `seed_and_filter`; the candidate
            // words are not touched without the count.
            unsafe {
                match (self.sieve.gather.unwrap_or(true), self.sieve.masked) {
                    (false, false) => launch!(mark_score_survivors_sieve_open),
                    (false, true) => launch!(mark_score_survivors_sieve),
                    (true, _) => launch!(mark_score_survivors_sieve_gather),
                }
            }
        } else {
            // SAFETY: one flag per anchor, all written.
            unsafe {
                reserve(
                    &mut self.buf_flags,
                    &self.stream,
                    items as usize,
                    &mut self.pipeline_syncs,
                )?;
                self.module.mark_score_survivors(
                    &self.stream,
                    grid,
                    &self.ref_seq,
                    query,
                    self.ref_len,
                    self.query_len,
                    &self.sub_mat,
                    self.xdrop,
                    self.gate_thresh,
                    n,
                    &self.buf_anchor,
                    &mut self.buf_flags,
                )?;
            }
        }
        self.end_stage(stage, "score_gate")?;

        let blocks = items.div_ceil(SCAN_BLOCK) as usize;
        let stage = self.stage();
        // SAFETY: one sum per launched block.
        unsafe {
            reserve(
                &mut self.scr_surv_sums,
                &self.stream,
                blocks,
                &mut self.pipeline_syncs,
            )?;
            if bits {
                self.module.count_bits(
                    &self.stream,
                    by_block(items),
                    &self.buf_flags_bits,
                    &mut self.scr_surv_sums,
                    items,
                )?;
            } else {
                self.module.count_survivors(
                    &self.stream,
                    by_block(items),
                    &self.buf_flags,
                    &mut self.scr_surv_sums,
                    items,
                )?;
            }
        }
        self.end_stage(stage, "count_survivors")?;
        let mut sums = copy_prefix(&self.scr_surv_sums, &self.stream, blocks)?;
        self.absorb_sync()?;
        let total = exclusive_u32(&mut sums)?;
        if total == 0 {
            return Ok(0);
        }
        let stage = self.stage();
        // SAFETY: the blocks' offsets share out the `total` places.
        unsafe {
            reserve(
                &mut self.buf_survivors,
                &self.stream,
                total as usize,
                &mut self.pipeline_syncs,
            )?;
            upload(
                &mut self.scr_surv_offsets,
                &self.stream,
                &sums,
                &mut self.pipeline_syncs,
            )?;
            if bits {
                self.module.emit_bits_plain(
                    &self.stream,
                    by_block(items),
                    &self.buf_flags_bits,
                    &self.scr_surv_offsets,
                    &mut self.buf_survivors,
                    items,
                )?;
            } else {
                self.module.emit_survivors(
                    &self.stream,
                    by_block(items),
                    &mut self.buf_flags,
                    &self.scr_surv_offsets,
                    &mut self.buf_survivors,
                    items,
                )?;
            }
        }
        self.end_stage(stage, "emit_survivors")?;
        // `sums` is read until the emission starts.
        self.sync_pipeline()?;
        Ok(total)
    }

    /// Extends the first `n` gathered anchors and adds the accepted records to
    /// the chunks of their seeds.
    fn join_extend(
        &mut self,
        j: &mut Join,
        rev: bool,
        n: u32,
        order: &Arc<Ranges>,
        out: &mut StrandHsps,
    ) -> Fallible<()> {
        EXTENSIONS.fetch_add(1, Relaxed);
        let len = n as usize;
        // SAFETY: every array below is written over its `n` places, or over the
        // places the one before it counted, before anything reads it.
        unsafe {
            let syncs = &mut self.pipeline_syncs;
            reserve(&mut j.places, &self.stream, len, syncs)?;
            reserve(&mut self.buf_repeat, &self.stream, len, syncs)?;
            reserve(&mut self.buf_hsp, &self.stream, len, syncs)?;
            reserve(&mut self.buf_done, &self.stream, len, syncs)?;
        }

        // Which anchors have their neighbour's HSP (`emit_bits_runs`). All of
        // them have passed the gate, so every flag is set.
        let slots = (4 * len).next_power_of_two().clamp(1 << 20, 1 << 28);
        if !j.runs_off && (j.runs.len() < slots || j.runs_epoch == u32::MAX) {
            self.stream.synchronize()?;
            self.pipeline_syncs += 1;
            // SAFETY: empty while the old table goes.
            j.runs = unsafe { uninitialized(&self.stream, 0)? };
            j.runs_epoch = 0;
            // As in `seed_and_filter`, the table is an economy: without it
            // every anchor is extended.
            match DeviceBuffer::zeroed(&self.stream, slots) {
                Ok(table) => j.runs = table,
                Err(e) => {
                    eprintln!(
                        "warning: no device memory for the join's table of diagonal runs ({} MiB): {e}; every anchor is extended",
                        (slots * size_of::<u64>()) >> 20
                    );
                    j.runs_off = true;
                }
            }
        }
        let query = if rev {
            &self.query_rc_seq
        } else {
            &self.query_seq
        };
        // Read by the device until the wait below.
        let (mut flags, offsets, all);
        let stage = super::Stage::begin(&self.stream, self.timing);
        if j.runs_off {
            all = (0..n).collect::<Vec<u32>>();
            // SAFETY: both arrays have `n` places, and `all` outlives the copy.
            unsafe {
                upload(&mut j.places, &self.stream, &all, &mut self.pipeline_syncs)?;
                cuda_core::memory::memset_d8_async(
                    self.buf_repeat.cu_deviceptr(),
                    0,
                    len,
                    self.stream.cu_stream(),
                )?;
            }
        } else {
            j.runs_epoch += 1;
            let mask = (j.runs.len() - 1) as u32;
            let words = n.div_ceil(32);
            flags = vec![u32::MAX; words as usize];
            if !n.is_multiple_of(32) {
                *flags.last_mut().expect("n > 0") = (1 << (n % 32)) - 1;
            }
            offsets = (0..words.div_ceil(SCAN_BLOCK))
                .map(|b| b * SCAN_BLOCK * 32)
                .collect::<Vec<u32>>();
            // SAFETY: `flags` and `offsets` live until the wait below. The
            // table has `mask + 1` entries, and an entry is believed only if it
            // names a set flag whose anchor is the one asked for.
            unsafe {
                let syncs = &mut self.pipeline_syncs;
                upload(&mut self.buf_flags_bits, &self.stream, &flags, syncs)?;
                upload(&mut self.scr_surv_offsets, &self.stream, &offsets, syncs)?;
                reserve(&mut self.scr_surv_sums, &self.stream, offsets.len(), syncs)?;
                self.module.count_bits_keyed(
                    &self.stream,
                    by_block(words),
                    &self.buf_flags_bits,
                    &mut self.scr_surv_sums,
                    words,
                    j.anchors.cu_deviceptr() as *const u64,
                    j.runs.cu_deviceptr() as *mut u64,
                    mask,
                    j.runs_epoch,
                )?;
                self.module.emit_bits_runs(
                    &self.stream,
                    by_block(words),
                    &self.buf_flags_bits,
                    &self.scr_surv_offsets,
                    &mut j.places,
                    words,
                    n,
                    j.anchors.cu_deviceptr() as *const u64,
                    j.runs.cu_deviceptr() as *const u64,
                    mask,
                    j.runs_epoch,
                    &self.ref_seq,
                    query,
                    &self.sub_mat,
                    self.buf_repeat.cu_deviceptr() as *mut u8,
                )?;
                self.module.join_cut_runs(
                    &self.stream,
                    elementwise(),
                    &j.anchors,
                    n,
                    self.seed_size,
                    &j.cuts,
                    order.starts.len() as u32,
                    &mut self.buf_repeat,
                )?;
            }
        }
        self.end_stage(stage, "join runs")?;

        let epoch = ALLOC_EPOCH.load(Relaxed);
        if epoch != self.mem_epoch_seen {
            self.mem_epoch_seen = epoch;
            let (free, total) = device_memory();
            self.peak_used = self.peak_used.max(total.saturating_sub(free));
        }

        let query = if rev {
            &self.query_rc_seq
        } else {
            &self.query_seq
        };
        let stage = super::Stage::begin(&self.stream, self.timing);
        // SAFETY: one warp per anchor; records, flags and marks have `n` places.
        unsafe {
            self.module.find_hsps(
                &self.stream,
                LaunchConfig {
                    grid_dim: (
                        if tail_lean() {
                            self.hsp_blocks.min(n.div_ceil(NUM_WARPS as u32))
                        } else {
                            self.hsp_blocks
                        },
                        1,
                        1,
                    ),
                    block_dim: (HSP_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                },
                &self.ref_seq,
                query,
                self.ref_len,
                self.query_len,
                &self.sub_mat,
                self.noentropy,
                self.xdrop,
                self.hspthresh,
                n,
                LOG4,
                j.anchors.cu_deviceptr() as *const u64,
                j.places.cu_deviceptr() as *const u32,
                self.buf_repeat.cu_deviceptr() as *const u8,
                1,
                &mut self.buf_hsp,
                &mut self.buf_done,
                &mut self.scr_stats,
            )?;
        }
        self.end_stage(stage, "find_hsps")?;

        // The accepted ones, close together: as `seed_and_filter`'s done scan.
        let blocks = n.div_ceil(SCAN_BLOCK) as usize;
        let stage = self.stage();
        // SAFETY: one sum per launched block.
        unsafe {
            reserve(
                &mut self.scr_done_sums,
                &self.stream,
                blocks,
                &mut self.pipeline_syncs,
            )?;
            self.module.scan_blocks(
                &self.stream,
                by_block(n),
                &mut self.buf_done,
                &mut self.scr_done_sums,
                n,
            )?;
        }
        self.end_stage(stage, "scan_blocks (done)")?;
        let mut sums = copy_prefix(&self.scr_done_sums, &self.stream, blocks)?;
        self.absorb_sync()?;
        let total = exclusive_u32(&mut sums)?;
        if total == 0 {
            return Ok(());
        }
        let stage = self.stage();
        // SAFETY: the scan counts the accepted records, and both compactions
        // write one place for each; `sums` outlives the copies below.
        unsafe {
            let syncs = &mut self.pipeline_syncs;
            reserve(&mut self.buf_reduced, &self.stream, total as usize, syncs)?;
            reserve(&mut j.seed_positions, &self.stream, total as usize, syncs)?;
            upload(&mut self.scr_done_offsets, &self.stream, &sums, syncs)?;
            self.module.add_block_offsets(
                &self.stream,
                by_block(n),
                &mut self.buf_done,
                &self.scr_done_offsets,
                n,
            )?;
            self.module.compress_output(
                &self.stream,
                elementwise(),
                &self.buf_done,
                &self.buf_hsp,
                &mut self.buf_reduced,
                n,
            )?;
            self.module.join_seed_positions(
                &self.stream,
                elementwise(),
                &self.buf_done,
                &j.anchors,
                n,
                self.seed_size,
                &mut j.seed_positions,
            )?;
        }
        self.end_stage(stage, "compress_output")?;
        let t = Instant::now();
        let records = copy_prefix(&self.buf_reduced, &self.stream, total as usize)?;
        let seeds = copy_prefix(&j.seed_positions, &self.stream, total as usize)?;
        self.absorb_sync()?;
        self.phases.add("D->H anchors", t.elapsed());
        out.raw_hsps += u64::from(total);
        out.found.push(Found {
            records,
            seeds,
            order: order.clone(),
            first: 0,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_strand_is_cut_into_parts_of_whole_chunks() {
        assert_eq!(cut(0, 2, 2), [(0, 1), (1, 2)]);
        assert_eq!(cut(3, 10, 3), [(3, 6), (6, 9), (9, 10)]);
        assert_eq!(cut(0, 5, 100), [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
        for (from, to) in [(0usize, 2usize), (5, 7), (7, 200), (0, 1)] {
            for parts in [0, 1, 2, 3, 7, 1000] {
                let c = cut(from, to, parts);
                assert_eq!((c[0].0, c[c.len() - 1].1), (from, to));
                assert!(c.windows(2).all(|w| w[0].1 == w[1].0));
                assert!(c.iter().all(|p| p.0 < p.1));
                // A part of two chunks or more always gets smaller.
                assert!(to - from < 2 || c.len() > 1, "{from} {to} {parts}");
            }
        }
    }

    #[test]
    fn unknown_proof_values_are_refused_by_name() {
        for value in [None, Some(""), Some("two")] {
            assert_eq!(Steps::from_value(value).unwrap(), Steps::Two, "{value:?}");
        }
        for other in ["one", "other"] {
            assert_eq!(
                Steps::from_value(Some(other)).unwrap_err().to_string(),
                format!(
                    "HSPZ_JOIN_PROOF is `two` (or `matrix`, `matrix-soft` in a build with them), not `{other}`"
                ),
                "{other}"
            );
        }
    }

    /// The beside-bytes figure is the allocation lengths of its sites times
    /// their element sizes, for the seed sizes a run admits.
    #[test]
    fn join_own_buffers_bytes_ties_to_the_allocation_lengths() {
        for k in [12usize, 13, 14] {
            let words = 1usize << (2 * k);
            for query_bases in [0u64, 800, 1_000_003, 100_000_000] {
                let want = 4 * starts_len(words) as u64
                    + 4 * word_tables_len(words) as u64
                    + 8 * word_tables_len(words) as u64
                    + 8 * scan_blocks_len(words) as u64
                    + 8 * scan_blocks_len(words) as u64
                    + 8 * scan_blocks_len(words) as u64
                    + 4 * scan_blocks_len(starts_len(words)) as u64
                    + 4 * scan_blocks_len(starts_len(words)) as u64
                    + 4 * COUNT_LEN as u64
                    + 4 * seed_piece_len(query_bases)
                    + 4 * seed_piece_len(query_bases)
                    + 16 * crate::gpu::context::plane_words(query_bases as usize) as u64;
                assert_eq!(
                    join_own_buffers_bytes(words as u64, query_bases),
                    want,
                    "k={k} Q={query_bases}"
                );
            }
        }
        // The 800-base query of the device fixtures, by hand for 12 and 14.
        assert_eq!(join_own_buffers_bytes(1 << 24, 800), 270_539_568);
        assert_eq!(join_own_buffers_bytes(1 << 28, 800), 4_328_528_688);
    }

    /// The seed buffers hold at most one piece: positions up to
    /// [`PIECE`] pass through, longer counts stop at the cap.
    #[test]
    fn seed_piece_len_caps_at_one_piece() {
        assert_eq!(seed_piece_len(800), 800);
        assert_eq!(seed_piece_len(67_108_864), 67_108_864);
        assert_eq!(seed_piece_len(67_108_865), 67_108_864);
        assert_eq!(seed_piece_len(100_000_000), 67_108_864);
    }

    /// The pending figure counts a missing `word_hits` table per block and,
    /// for each later buffer, the length still needed over the length held,
    /// times eight (`u64`): a buffer held at its full length contributes 0,
    /// a shorter one the difference, a longer one 0 again.
    #[test]
    fn join_pending_buffers_bytes_counts_only_what_is_still_missing() {
        let words = 4096usize;
        let tables = word_tables_len(words);
        let blocks = scan_blocks_len(words);
        assert_eq!(blocks, 16);
        let held =
            |missing| join_pending_buffers_bytes(words, missing, tables, blocks, blocks, blocks);
        assert_eq!(held(0), 0, "every buffer at its full length");
        assert_eq!(held(1), 4 * tables as u64, "one missing word_hits table");
        assert_eq!(held(2), 8 * tables as u64, "two missing word_hits tables");
        assert_eq!(
            join_pending_buffers_bytes(words, 1, 0, 0, 0, 0),
            4 * tables as u64 + 8 * tables as u64 + 8 * blocks as u64 * 3,
            "nothing held yet"
        );
        assert_eq!(
            join_pending_buffers_bytes(words, 0, tables / 2, blocks, blocks, blocks),
            8 * (tables / 2) as u64,
            "work held at half its length"
        );
        assert_eq!(
            join_pending_buffers_bytes(words, 0, tables, blocks - 1, blocks, blocks),
            8,
            "block_work one entry short"
        );
        assert_eq!(
            join_pending_buffers_bytes(words, 0, tables, blocks, 0, blocks),
            8 * blocks as u64,
            "block_hits missing"
        );
        assert_eq!(
            join_pending_buffers_bytes(words, 0, tables, blocks, blocks, 1),
            8 * (blocks - 1) as u64,
            "work_offsets one entry held"
        );
        assert_eq!(
            join_pending_buffers_bytes(
                words,
                0,
                tables + 100,
                blocks + 100,
                blocks + 100,
                blocks + 100
            ),
            0,
            "buffers held past their lengths"
        );
    }

    /// With nothing pending the figure is `(free + held * entry) / 2 / entry`;
    /// pending bytes lower it by `pending / 2 / entry` on figures that divide
    /// exactly, and pending bytes past the free memory leave only the held
    /// part, without wrapping.
    #[test]
    fn join_most_entries_subtracts_pending_bytes_before_halving() {
        for (held, free, entry) in [
            (0u64, 1_000_000u64, 36u64),
            (2_000_000, 3_000_000_000, 36),
            (123_456, 7_654_321, 28),
        ] {
            assert_eq!(
                join_most_entries(held, free, entry, 0),
                (free + held * entry) / 2 / entry,
                "held {held} free {free} entry {entry}"
            );
        }
        let (held, free, entry) = (2_000_000u64, 3_000_000_000u64, 36u64);
        let pending = 2 * entry * 100;
        assert_eq!(
            join_most_entries(held, free, entry, pending),
            join_most_entries(held, free, entry, 0) - 100,
            "pending {pending} lowers the figure by pending / 2 / entry"
        );
        assert_eq!(
            join_most_entries(0, 1_000, entry, 2_000),
            0,
            "pending past the free memory, nothing held"
        );
        assert_eq!(
            join_most_entries(101, 1_000, entry, 2_000),
            (101 * entry) / 2 / entry,
            "pending past the free memory keeps the held part only"
        );
    }

    /// A bad `HSPZ_JOIN_RUNS` value stops the environment check by name,
    /// with the same check and text as `Join::new`. The value is read from
    /// the process environment (once per process in other tests), so the
    /// check runs in a child of this test executable.
    #[test]
    fn check_join_env_refuses_a_bad_runs_value() {
        let marker = "HSPZ_TEST_JOIN_RUNS_CHILD";
        if std::env::var(marker).is_ok() {
            let err = check_join_env().unwrap_err().to_string();
            assert!(err.contains("HSPZ_JOIN_RUNS"), "{err}");
            return;
        }
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "gpu::join::tests::check_join_env_refuses_a_bad_runs_value",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(marker, "1")
            .env("HSPZ_JOIN_RUNS", "bogus")
            .env_remove("HSPZ_JOIN_GATHERED")
            .env_remove("HSPZ_JOIN_PROOF")
            .env_remove("HSPZ_JOIN_SLICE")
            .env_remove("HSPZ_JOIN_ROOM")
            .env_remove("HSPZ_JOIN_ENTRIES")
            .env_remove("HSPZ_JOIN_WINDOW_WORDS")
            .env_remove("HSPZ_JOIN_TABLES_FREE")
            .output()
            .expect("spawn the runs refusal child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("test result: ok. 1 passed; 0 failed"),
            "runs refusal child failed\nstdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// The environment check's pure part refuses an unknown proof value
    /// with the same text, and takes the values it passes.
    #[test]
    fn join_env_check_refuses_an_unknown_proof_value_by_name() {
        assert_eq!(
            check_join_env_values(Some("bogus"), None)
                .unwrap_err()
                .to_string(),
            "HSPZ_JOIN_PROOF is `two` (or `matrix`, `matrix-soft` in a build with them), not `bogus`"
        );
        assert!(check_join_env_values(None, None).is_ok());
        assert!(check_join_env_values(Some("two"), Some(1)).is_ok());
    }

    #[test]
    fn threads_deal_the_records_as_one_does() {
        // Two parts of a strand: ranges 0 to 2, where one position is in two, and 3 to 4.
        let parts = [
            (0, vec![(500, 900), (0, 301), (300, 500)], 900),
            (3, vec![(1_000, 1_400), (900, 1_000)], 1_400),
        ];
        let offsets = [0, 70, 200];
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = |below: u32| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u32 % below
        };
        for n in [0usize, 1, 1_000, 3 * DEAL_MIN, 100_000] {
            let mut strand = StrandHsps::new(5);
            let mut want = vec![Vec::new(); 3 * 5];
            for (first, ranges, end) in &parts {
                let mut part = StrandHsps::new(ranges.len());
                (part.seeds, part.hits, part.raw_hsps) = (1, 10, n as u64);
                part.ended = vec![(2, 1)];
                let from = ranges.iter().map(|r| r.0).min().unwrap();
                let seeds: Vec<u32> = (0..n).map(|_| from + random(end - from)).collect();
                let record = |i: usize, random: &mut dyn FnMut(u32) -> u32| SegmentPair {
                    ref_start: random(290),
                    query_start: i as u32,
                    len: 19,
                    score: 3_000,
                };
                let records: Vec<_> = (0..n).map(|i| record(i, &mut random)).collect();
                for (&at, &record) in seeds.iter().zip(&records) {
                    let block = match record.ref_start {
                        0..70 => 0,
                        70..200 => 1,
                        _ => 2,
                    };
                    let ref_start = record.ref_start - offsets[block];
                    for (i, range) in ranges.iter().enumerate() {
                        if (range.0..range.1).contains(&at) {
                            want[block * 5 + first + i].push(SegmentPair {
                                ref_start,
                                ..record
                            });
                        }
                    }
                }
                // In two lists, as if the device had been emptied twice.
                let order = Arc::new(Ranges::new(ranges).unwrap());
                let cut = n / 3;
                for these in [0..cut, cut..n] {
                    part.found.push(Found {
                        records: records[these.clone()].to_vec(),
                        seeds: seeds[these].to_vec(),
                        order: order.clone(),
                        first: 0,
                    });
                }
                strand.add(*first, part);
            }
            assert_eq!(
                (strand.seeds, strand.hits, strand.raw_hsps),
                (2, 20, 2 * n as u64)
            );
            assert_eq!(strand.ended, [(2, 1), (2, 4)]);
            assert_eq!(want.iter().all(Vec::is_empty), n == 0);
            let sorted = |mut lists: Vec<Vec<SegmentPair>>| {
                for l in &mut lists {
                    l.sort_by_key(|r| (r.query_start, r.ref_start));
                }
                lists
            };
            let want = sorted(want);
            for threads in [0, 1, 2, 3, 7, 64] {
                assert_eq!(
                    sorted(strand.clone().deal(&offsets, threads)),
                    want,
                    "{n} {threads}"
                );
            }
            // All in one block: nothing is moved.
            let whole = strand.clone().deal(&[0], 3);
            assert_eq!(whole.len(), 5);
            let records = whole.iter().map(Vec::len).sum::<usize>();
            assert_eq!(records, want.iter().map(Vec::len).sum::<usize>());
            let last = whole.iter().flatten().map(|r| r.ref_start).max();
            assert!(n < 1_000 || last == Some(289));
        }
    }

    #[test]
    fn shares_are_all_pieces_once() {
        for lens in [vec![], vec![0], vec![5], vec![3, 0, 9, 1], vec![100, 1, 1]] {
            for n in [1, 2, 3, 8] {
                let got = shares(lens.iter().copied(), n);
                assert_eq!(got.len(), n);
                let size = lens.iter().sum::<usize>().div_ceil(n);
                let held =
                    |s: &Vec<(usize, Range<usize>)>| s.iter().map(|p| p.1.len()).sum::<usize>();
                assert!(got.iter().all(|s| held(s) <= size));
                let places = |(i, r): (usize, Range<usize>)| r.map(move |k| (i, k));
                let got: Vec<_> = got.into_iter().flatten().flat_map(places).collect();
                let all = lens
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &n)| (0..n).map(move |k| (i, k)));
                assert_eq!(got, all.collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn ranges_find_the_chunk_of_a_seed() {
        // The minus strand's intervals come in descending order.
        let given = [
            (500, 700),
            (700, 750),
            (0, 200),
            (200, 400),
            (400, 500),
            (900, 900),
        ];
        let r = Ranges::new(&given).unwrap();
        assert_eq!(r.starts, [0, 200, 400, 500, 700]);
        assert_eq!(r.places, [2, 3, 4, 0, 1]);
        assert_eq!(r.runs, [(0, 750)]);
        assert!(r.twice.is_empty());
        for at in 0..750u32 {
            let (p, other) = r.holding(at);
            assert!(given[p].0 <= at && at < given[p].1, "{at} in {p}");
            assert_eq!(other, None);
        }
        assert_eq!(r.pieces(300), [(0, 300), (300, 300), (600, 150)]);
        assert_eq!(r.pieces(750), [(0, 750)]);
        assert_eq!(r.pieces(u32::MAX), [(0, 750)]);

        let gap = Ranges::new(&[(10, 20), (30, 40)]).unwrap();
        assert_eq!(gap.runs, [(10, 20), (30, 40)]);
        assert_eq!(gap.pieces(8), [(10, 8), (18, 2), (30, 8), (38, 2)]);
        assert!(Ranges::new(&[(10, 20), (18, 40)]).is_err());
        assert!(Ranges::new(&[(10, 20), (10, 20)]).is_err());
        let none = Ranges::new(&[]).unwrap();
        assert!(none.runs.is_empty() && none.pieces(5).is_empty());
    }

    /// Every position goes to the ranges the batch loop seeds it in, for the
    /// intervals and chunks a query block is really cut into.
    #[test]
    fn positions_at_the_end_of_an_interval_belong_to_two_ranges() {
        for (len, interval, chunk) in [
            (1000usize, 300u32, 100u32),
            (1000, 300, 70),
            (981, 1, 1),
            (300, 7, 1000),
            (119, 100, 33),
            (20, 100, 33),
        ] {
            let intervals = crate::sequence::intervals(len, 19, interval);
            let end = (len - 19) as u32;
            for rev in [false, true] {
                let ranges: Vec<(u32, u32)> = intervals
                    .iter()
                    .flat_map(|&(a, b)| {
                        let (a, b) = if rev { (end - b, end - a) } else { (a, b) };
                        crate::seed::chunks(a, b, chunk)
                    })
                    .collect();
                let r = Ranges::new(&ranges).unwrap();
                let mut twice = Vec::new();
                for at in 0..=end {
                    let mut want: Vec<usize> = (0..ranges.len())
                        .filter(|&i| ranges[i].0 <= at && at < ranges[i].1)
                        .collect();
                    let listed = r.runs.iter().filter(|x| x.0 <= at && at < x.1).count();
                    assert_eq!(listed, usize::from(!want.is_empty()));
                    match want.len() {
                        // The strand's last position, behind a last chunk that
                        // the interval's length is a multiple of.
                        0 => {
                            assert_eq!(at, end);
                            continue;
                        }
                        2 => twice.push(at),
                        n => assert_eq!(n, 1),
                    }
                    let (one, other) = r.holding(at);
                    let mut got: Vec<usize> = other.into_iter().chain([one]).collect();
                    want.sort_unstable();
                    got.sort_unstable();
                    assert_eq!(got, want, "{at} of {len} {interval} {chunk} {rev}");
                }
                assert_eq!(r.twice, twice);
            }
        }
    }

    #[test]
    fn a_launch_that_overflows_is_followed_by_a_smaller_one() {
        // Whatever the first guess, the rounds shrink until their survivors fit.
        for density in [0.0, 0.01, 1.0, 7.5, 32.0] {
            for room in [32u32, 1000, 1 << 20, 1 << 27] {
                let (mut per_round, mut last) = (4.0, MAX_ROUNDS);
                let mut tries = 0;
                loop {
                    let ask = next_rounds(room, per_round, last);
                    assert!((1..=MAX_ROUNDS).contains(&ask));
                    let n = (density * ask as f64) as u64;
                    if n <= u64::from(room) {
                        break;
                    }
                    assert!(next_rounds(room, n as f64 / ask as f64, ask) < ask);
                    (per_round, last) = (n as f64 / ask as f64, ask);
                    tries += 1;
                    assert!(tries < 8, "density {density}, room {room}");
                }
            }
        }
        // A launch without survivors does not make the next one unbounded.
        assert_eq!(next_rounds(1 << 20, 0.0, 1000), 4000);
        assert_eq!(next_rounds(1 << 27, 0.0, MAX_ROUNDS), MAX_ROUNDS);
    }

    #[test]
    fn sums_are_exclusive_and_checked() {
        let mut s = [3u64, 0, 4, 1];
        assert_eq!(exclusive(&mut s), 8);
        assert_eq!(s, [0, 3, 3, 7]);
        let mut s = [3u32, 0, 4, 1];
        assert_eq!(exclusive_u32(&mut s), Ok(8));
        assert_eq!(s, [0, 3, 3, 7]);
        assert!(exclusive_u32(&mut [u32::MAX, 1]).is_err());
    }

    #[test]
    fn join_gate_blocks_grid_is_unchanged() {
        for n in [0, 1, 128, 129, 300_000_000] {
            assert_eq!(join_gate_blocks(16384, n, false), 16384, "n={n}");
        }
    }

    #[test]
    fn join_gate_blocks_list_grid_sizes() {
        for (n, want) in [
            (0u32, 1u32),
            (1, 1),
            (127, 1),
            (128, 1),
            (129, 2),
            (256, 2),
            (257, 3),
            (1 << 30, (1 << 30) / 128),
            ((1 << 30) + 1, 16_384),
            ((1 << 31) + 128, 16_384),
            (u32::MAX, 16_384),
        ] {
            assert_eq!(join_gate_blocks(16384, n, true), want, "n={n}");
        }
    }

    #[test]
    fn join_gate_blocks_list_grid_covers_each_hit_once_in_one_step() {
        // The kernel's non-`reordered` mapping (kernels.rs): warp `w` of block
        // `b` starts at `(b * NUM_WARPS + w) * 32` and strides by
        // `NUM_WARPS * grid * 32`, each step covering 32 hits.
        fn check(n: u32, g: u32, one_step_per_warp: bool) {
            let mut covered = vec![0u32; n as usize];
            let stride = (NUM_WARPS as u32)
                .checked_mul(g)
                .and_then(|stride| stride.checked_mul(32))
                .expect("join gate model: kernel stride would overflow in u32 arithmetic");
            for b in 0..g {
                for w in 0..NUM_WARPS as u32 {
                    let warp = b
                        .checked_mul(NUM_WARPS as u32)
                        .and_then(|warp| warp.checked_add(w))
                        .expect("join gate model: warp index would overflow in u32 arithmetic");
                    let mut base = warp
                        .checked_mul(32)
                        .expect("join gate model: chunk start would overflow in u32 arithmetic");
                    let mut steps = 0u32;
                    while base < n {
                        steps += 1;
                        let end = base
                            .checked_add(32)
                            .expect("join gate model: chunk end would overflow in u32 arithmetic")
                            .min(n);
                        for hit in base..end {
                            covered[hit as usize] += 1;
                        }
                        base = base
                            .checked_add(stride)
                            .expect("join gate model: kernel walk would wrap in u32 arithmetic");
                    }
                    if one_step_per_warp {
                        assert!(steps <= 1, "n={n} g={g} b={b} w={w} steps={steps}");
                    }
                }
            }
            assert!(
                covered.iter().all(|&c| c == 1),
                "n={n} g={g}: every hit must be covered exactly once"
            );
        }
        for n in [1u32, 31, 32, 33, 127, 128, 129, 1000, 4096, 100_003] {
            let g = join_gate_blocks(16384, n, true);
            check(n, g, true);
        }
        // The fixed grid covers the same list exactly once too.
        check(100_003, 16384, false);
    }

    #[test]
    fn join_gate_blocks_fixed_grid_second_step_covers_each_hit_once() {
        let n = 2_097_153u32;
        let g = 16_384u32;
        let mut covered = vec![0u8; n as usize];
        let stride = (NUM_WARPS as u32)
            .checked_mul(g)
            .and_then(|stride| stride.checked_mul(32))
            .expect("join gate model: kernel stride would overflow in u32 arithmetic");
        let mut warp_made_two_steps = false;
        for b in 0..g {
            for w in 0..NUM_WARPS as u32 {
                let warp = b
                    .checked_mul(NUM_WARPS as u32)
                    .and_then(|warp| warp.checked_add(w))
                    .expect("join gate model: warp index would overflow in u32 arithmetic");
                let mut base = warp
                    .checked_mul(32)
                    .expect("join gate model: chunk start would overflow in u32 arithmetic");
                let mut steps = 0u32;
                while base < n {
                    steps += 1;
                    let end = base
                        .checked_add(32)
                        .expect("join gate model: chunk end would overflow in u32 arithmetic")
                        .min(n);
                    for hit in base..end {
                        covered[hit as usize] += 1;
                    }
                    base = base
                        .checked_add(stride)
                        .expect("join gate model: kernel walk would wrap in u32 arithmetic");
                }
                if steps >= 2 {
                    warp_made_two_steps = true;
                }
            }
        }
        assert!(
            covered.iter().all(|&c| c == 1),
            "n={n} g={g}: every hit must be covered exactly once"
        );
        assert!(
            warp_made_two_steps,
            "n={n} g={g}: at least one warp must make two steps"
        );
    }

    #[test]
    fn join_gate_walk_fits_cases() {
        for blocks in [0u32, 1, 16_384, 1 << 24] {
            assert!(join_gate_walk_fits(blocks, 0), "blocks={blocks} n=0");
        }
        assert!(join_gate_walk_fits(16_384, 1));
        assert!(join_gate_walk_fits(16_384, 1 << 27));
        assert!(join_gate_walk_fits(16_384, u32::MAX - (1 << 21)));
        assert!(join_gate_walk_fits(
            join_gate_blocks(16_384, 1 << 27, true),
            1 << 27
        ));
        assert!(join_gate_walk_fits(
            join_gate_blocks(16_384, 1 << 30, true),
            1 << 30
        ));
        assert!(!join_gate_walk_fits(16_384, u32::MAX - 32));
        assert!(!join_gate_walk_fits(16_384, u32::MAX));
        assert!(!join_gate_walk_fits(16_777_217, (1 << 31) + 128));
        assert!(!join_gate_walk_fits(1 << 25, u32::MAX - 31));
    }

    #[test]
    fn join_gate_walk_fits_for_gate_grids() {
        for n in [1u32, 127, 128, 129, 100_003, 1 << 27, 1 << 30] {
            assert!(
                join_gate_walk_fits(join_gate_blocks(16_384, n, true), n),
                "list grid n={n}"
            );
            assert!(
                join_gate_walk_fits(join_gate_blocks(16_384, n, false), n),
                "fixed grid n={n}"
            );
        }
    }
}
