// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! The HSP record and the ordering / dedup rules that decide the final output.
//!
//! Port of the `segmentPair` struct plus the `hspComp` / `hspEqual` /
//! `hspCompLastz` functors in `seed_filter.cu`, and of the `.segments` writer in
//! `segment_printer.cpp`.

use crate::sequence::{Chr, chr_at};
use std::cmp::Ordering;

/// `parameters.h: segmentPair`. 16 bytes, POD, laid out for the GPU as-is.
///
/// `ref_start` / `query_start` are block-relative offsets of the first base of
/// the segment; `len` is the extent, so the segment covers `start ..= start+len`
/// inclusive once printed.
/// `align(16)` is a codegen lever, not a layout change: same 16 bytes, same
/// field offsets, and device buffers are 256-byte aligned so element `i` sits on
/// a 16-byte boundary either way. Declaring it lets LLVM emit one
/// `st.global.v4.b32` instead of four `st.global.b32` — in `find_hits`' per-hit
/// write and, worth more, in `find_hsps`' HSP store.
///
/// Measured on an NVIDIA L4: `find_hsps` -4.25% (A) / -2.49% (B), whole run
/// -3.3% / -3.2% drift-corrected, non-overlapping in 4/4 paired rounds and
/// winning in both run orders. Under ZLUDA the same change was flat, so this is
/// free there and a real win on native NVIDIA (round 13).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, cuda_core::DeviceCopy)]
pub struct SegmentPair {
    pub ref_start: u32,
    pub query_start: u32,
    pub len: u32,
    pub score: i32,
}

const _: () = assert!(size_of::<SegmentPair>() == 16);
const _: () = assert!(align_of::<SegmentPair>() == 16);

impl SegmentPair {
    /// The anti-diagonal the segment lies on. KegAlign computes this with
    /// wrapping `uint32_t` arithmetic and compares it unsigned, so segments
    /// whose query start exceeds their reference start land at the top of the
    /// order rather than the bottom.
    #[inline]
    pub fn diagonal(&self) -> u32 {
        self.ref_start.wrapping_sub(self.query_start)
    }

    #[inline]
    fn ref_end(&self) -> u32 {
        self.ref_start.wrapping_add(self.len)
    }
}

/// `hspComp`: diagonal, then reference start, then length ascending, then score
/// descending. Used to bring duplicates and contained segments next to each
/// other before dedup.
pub fn by_diagonal(x: &SegmentPair, y: &SegmentPair) -> Ordering {
    x.diagonal()
        .cmp(&y.diagonal())
        .then(x.ref_start.cmp(&y.ref_start))
        .then(x.len.cmp(&y.len))
        .then(y.score.cmp(&x.score))
}

/// `hspCompLastz`: the order LASTZ expects in a `.segments` file.
pub fn by_lastz(x: &SegmentPair, y: &SegmentPair) -> Ordering {
    x.query_start
        .cmp(&y.query_start)
        .then(x.ref_start.cmp(&y.ref_start))
        .then(x.len.cmp(&y.len))
        .then(y.score.cmp(&x.score))
}

/// `hspEqual`: same diagonal and one segment contains the other. Note this is
/// *not* transitive — two disjoint segments can both sit inside a third — which
/// is why dedup has to compare against the previous input element rather than
/// the last kept one.
pub fn contained(x: &SegmentPair, y: &SegmentPair) -> bool {
    x.diagonal() == y.diagonal()
        && ((x.ref_start >= y.ref_start && x.ref_end() <= y.ref_end())
            || (y.ref_start >= x.ref_start && y.ref_end() <= x.ref_end()))
}

/// The `stable_sort -> unique_copy -> stable_sort` tail of `SeedAndFilter`.
///
/// `thrust::unique_copy` keeps the first element of every run of adjacent
/// equivalent elements, deciding with `pred(input[i-1], input[i])` — against the
/// previous *input* element, not the previously kept one.
pub fn dedup_and_order(hsps: &mut Vec<SegmentPair>, mut groups: Option<&mut Groups>) {
    hsps.sort_by(by_diagonal);
    let mut kept: Vec<SegmentPair> = Vec::with_capacity(hsps.len());
    for (i, h) in hsps.iter().enumerate() {
        if i == 0 || !contained(&hsps[i - 1], h) {
            kept.push(*h);
            if let Some(g) = groups.as_deref_mut() {
                g.sizes.push(1);
            }
        } else if let Some(g) = groups.as_deref_mut() {
            // Removed: attributed to the run head that survives it. The
            // production predicate decides this, not a geometric look-alike.
            *g.sizes
                .last_mut()
                .expect("a survivor precedes every removal") += 1;
            let prev = &hsps[i - 1];
            if prev.ref_start == h.ref_start
                && prev.query_start == h.query_start
                && prev.len == h.len
            {
                g.duplicate += 1;
            } else {
                g.contained += 1;
            }
            // `contained()` requires equal diagonals, so every removal is by
            // construction same-diagonal; counted to make that explicit.
            debug_assert_eq!(prev.diagonal(), h.diagonal());
            g.same_diagonal += 1;
        }
    }
    kept.sort_by(by_lastz);
    *hsps = kept;
}
/// Round 128: chunks of at least this many HSPs go through
/// [`dedup_and_order_with`] on more than one thread. Below it one thread is as
/// fast as the threads cost to start.
pub const PAR_MIN: usize = 1 << 18;

/// Round 128: what the settle thread did over a run, for the `--time` report:
/// the chunks it settled and how many of them were large enough for
/// [`dedup_and_order_with`] to use more than one thread.
pub mod settle_totals {
    use std::sync::atomic::AtomicU64;
    pub static CHUNKS: AtomicU64 = AtomicU64::new(0);
    pub static THREADED: AtomicU64 = AtomicU64::new(0);
}

/// Round 128: [`dedup_and_order`] on up to `threads` threads, for a chunk of
/// [`PAR_MIN`] HSPs or more. The same vector comes out.
///
/// Both orders are total up to identical records: two HSPs that tie in
/// [`by_diagonal`] have the same diagonal, reference start, length and score,
/// hence the same query start, and two that tie in [`by_lastz`] have the same
/// four fields. So any sort gives the sequence the stable one gives, and
/// whether an HSP is kept is a question about it and the input element before
/// it, which every position can answer on its own.
pub fn dedup_and_order_with(hsps: &mut Vec<SegmentPair>, threads: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    settle_totals::CHUNKS.fetch_add(1, Relaxed);
    if threads >= 2 && hsps.len() >= PAR_MIN {
        settle_totals::THREADED.fetch_add(1, Relaxed);
    }
    dedup_par(hsps, threads, PAR_MIN)
}

/// [`dedup_and_order_with`] for many chunks at once, each on its own.
/// Small chunks share the threads between them; one of [`PAR_MIN`] HSPs or more
/// gets them all, after the others.
#[cfg(any(
    test,
    all(
        feature = "find-hits-groups",
        feature = "ref-loc-buckets",
        feature = "gate-sieve"
    )
))]
pub fn dedup_and_order_all(
    mut chunks: Vec<Vec<SegmentPair>>,
    threads: usize,
) -> Vec<Vec<SegmentPair>> {
    let (large, small): (Vec<_>, Vec<_>) = chunks.iter_mut().partition(|c| c.len() >= PAR_MIN);
    let next = std::sync::Mutex::new(small.into_iter());
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    // The lock is held for the step alone.
                    let chunk = next.lock().expect("a settling thread panicked").next();
                    match chunk {
                        Some(chunk) => dedup_and_order_with(chunk, 1),
                        None => return,
                    }
                }
            });
        }
    });
    for chunk in large {
        dedup_and_order_with(chunk, threads);
    }
    chunks
}

fn dedup_par(hsps: &mut Vec<SegmentPair>, threads: usize, min: usize) {
    if threads < 2 || hsps.len() < min.max(2) {
        return dedup_and_order(hsps, None);
    }
    par_sort(hsps, by_diagonal, threads);
    let mut kept = par_unique(hsps, threads);
    if kept.len() < min.max(2) {
        kept.sort_by(by_lastz);
    } else {
        par_sort(&mut kept, by_lastz, threads);
    }
    *hsps = kept;
}

/// Sorts `v` by `cmp` on `threads` threads: every thread sorts a slice, a
/// sample of the sorted slices gives `threads - 1` splitters, and bucket `j`
/// (what lies between splitters `j - 1` and `j` in every slice) is merged on
/// its own thread into its place in the output.
fn par_sort(
    v: &mut Vec<SegmentPair>,
    cmp: fn(&SegmentPair, &SegmentPair) -> Ordering,
    threads: usize,
) {
    let n = v.len();
    // No slice so short that its thread costs more than its sort.
    let threads = threads.min(n >> 14).max(1);
    if threads < 2 {
        return v.sort_unstable_by(cmp);
    }
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for slice in v.chunks_mut(per) {
            scope.spawn(move || slice.sort_unstable_by(cmp));
        }
    });

    let mut sample: Vec<SegmentPair> = Vec::with_capacity(threads * 65);
    for slice in v.chunks(per) {
        sample.extend(slice.iter().step_by((slice.len() / 64).max(1)));
    }
    sample.sort_unstable_by(cmp);
    let splitters: Vec<SegmentPair> = (1..threads)
        .map(|j| sample[j * sample.len() / threads])
        .collect();
    // Where each splitter falls in each sorted slice: an HSP equal to a
    // splitter goes to the bucket above it, in every slice.
    let cuts: Vec<Vec<usize>> = v
        .chunks(per)
        .map(|slice| {
            let mut at = Vec::with_capacity(threads + 1);
            at.push(0);
            for sp in &splitters {
                at.push(slice.partition_point(|x| cmp(x, sp) == Ordering::Less));
            }
            at.push(slice.len());
            at
        })
        .collect();
    let sizes: Vec<usize> = (0..threads)
        .map(|j| cuts.iter().map(|at| at[j + 1] - at[j]).sum())
        .collect();

    let mut out = vec![SegmentPair::default(); n];
    std::thread::scope(|scope| {
        let src: &[SegmentPair] = v;
        let cuts = &cuts;
        let mut rest: &mut [SegmentPair] = &mut out;
        for (j, &size) in sizes.iter().enumerate() {
            let (mine, tail) = rest.split_at_mut(size);
            rest = tail;
            scope.spawn(move || {
                let mut at = 0usize;
                for (slice, cut) in src.chunks(per).zip(cuts) {
                    let part = &slice[cut[j]..cut[j + 1]];
                    mine[at..at + part.len()].copy_from_slice(part);
                    at += part.len();
                }
                // Runs that each ascend: the stable sort merges them.
                mine.sort_by(cmp);
            });
        }
    });
    *v = out;
}

/// The dedup pass of [`dedup_and_order`] over a vector in [`by_diagonal`]
/// order: an HSP is kept unless the input element before it contains it or is
/// contained in it.
fn par_unique(v: &[SegmentPair], threads: usize) -> Vec<SegmentPair> {
    let n = v.len();
    let per = n.div_ceil(threads.max(1)).max(1);
    let parts: Vec<Vec<SegmentPair>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n)
            .step_by(per)
            .map(|lo| {
                scope.spawn(move || {
                    let hi = (lo + per).min(n);
                    let mut kept = Vec::new();
                    for i in lo..hi {
                        if i == 0 || !contained(&v[i - 1], &v[i]) {
                            kept.push(v[i]);
                        }
                    }
                    kept
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a dedup thread panicked"))
            .collect()
    });
    let mut kept = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for part in &parts {
        kept.extend_from_slice(part);
    }
    kept
}

/// Raw-HSP provenance through the production dedup.
#[derive(Debug, Default, Clone)]
pub struct Groups {
    /// Raw HSPs collapsing into each surviving HSP, one entry per survivor.
    pub sizes: Vec<u32>,
    pub duplicate: u64,
    pub contained: u64,
    pub same_diagonal: u64,
}

impl Groups {
    /// Renders the raw-HSP provenance table for the `counters` feature.
    #[cfg(feature = "counters")]
    pub fn report(&mut self) -> String {
        let raw: u64 = self.sizes.iter().map(|&s| s as u64).sum();
        let finals = self.sizes.len().max(1) as u64;
        let q = |v: &mut Vec<u32>, p: f64| -> u32 {
            if v.is_empty() {
                return 0;
            }
            let k = (((v.len() - 1) as f64) * p) as usize;
            *v.select_nth_unstable(k).1
        };
        let removed = self.duplicate + self.contained;
        format!(
            "  raw HSPs {raw}  final HSPs {finals}\n  raw per final: mean {:.3} median {} p95 {} \
             p99 {} max {}\n  removed {removed} ({:.2}% of raw): duplicate {} ({:.2}%), contained \
             {} ({:.2}%)\n  removals on the same diagonal as their survivor: {} ({:.2}%)\n",
            raw as f64 / finals as f64,
            q(&mut self.sizes, 0.5),
            q(&mut self.sizes, 0.95),
            q(&mut self.sizes, 0.99),
            self.sizes.iter().copied().max().unwrap_or(0),
            removed as f64 / raw.max(1) as f64 * 100.0,
            self.duplicate,
            self.duplicate as f64 / raw.max(1) as f64 * 100.0,
            self.contained,
            self.contained as f64 / raw.max(1) as f64 * 100.0,
            self.same_diagonal,
            self.same_diagonal as f64 / removed.max(1) as f64 * 100.0,
        )
    }
}

/// One printed `.segments` record, still numeric.
///
/// This is the unit `-D` partitions (partition structs, never text).
/// Coordinates are exactly what gets printed — 1-based, chromosome-relative,
/// inclusive at both ends — because the oracle's partitioner reads them off the
/// printed file and its diagonal keys are defined on those values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Record {
    pub r_chr: u32,
    pub q_chr: u32,
    pub r_start: usize,
    pub r_end: usize,
    pub q_start: usize,
    pub q_end: usize,
    pub score: i32,
}

impl Record {
    /// The oracle's midpoints: `half_dist = (seq1_end - seq1_start) / 2` is
    /// computed once from the *reference* span and added to both starts. That is
    /// not a typo in the script — an HSP has the same length on both sequences,
    /// so the two spans agree and the shared `half_dist` is exact.
    fn mids(&self) -> (i64, i64) {
        let half = ((self.r_end - self.r_start) / 2) as i64;
        (self.r_start as i64 + half, self.q_start as i64 + half)
    }

    /// Diagonal sort key. Plus strand sorts by the *sum*, minus by the
    /// *difference* — verified against `diagonal_partition.py`, whose own
    /// comments have the two branches labelled the wrong way round.
    pub fn diagonal_key(&self, strand: char) -> (i64, i64) {
        let (r_mid, q_mid) = self.mids();
        if strand == '-' {
            (q_mid - r_mid, r_mid)
        } else {
            (q_mid + r_mid, r_mid)
        }
    }
}

/// The records [`render_segments`] would print, in printed order.
pub fn records(hsps: &[SegmentPair], r_chrs: &[Chr], q_chrs: &[Chr], strand: char) -> Vec<Record> {
    let ordered: Box<dyn Iterator<Item = &SegmentPair>> = if strand == '-' {
        Box::new(hsps.iter().rev())
    } else {
        Box::new(hsps.iter())
    };
    ordered.map(|e| record(e, r_chrs, q_chrs)).collect()
}

/// Maps one block-relative HSP through the same chromosome tables used by the
/// production writer. Diagnostics call this instead of duplicating coordinate
/// arithmetic that output hashes cannot validate.
pub fn record(e: &SegmentPair, r_chrs: &[Chr], q_chrs: &[Chr]) -> Record {
    let ri = chr_at(r_chrs, e.ref_start as usize);
    let qi = chr_at(q_chrs, e.query_start as usize);
    Record {
        r_chr: ri as u32,
        q_chr: qi as u32,
        r_start: e.ref_start as usize + 1 - r_chrs[ri].start,
        r_end: e.ref_start as usize + e.len as usize + 1 - r_chrs[ri].start,
        q_start: e.query_start as usize + 1 - q_chrs[qi].start,
        q_end: e.query_start as usize + e.len as usize + 1 - q_chrs[qi].start,
        score: e.score,
    }
}

/// Renders records back to `.segments` text.
pub fn render_records(recs: &[Record], r_chrs: &[Chr], q_chrs: &[Chr], strand: char) -> String {
    let mut out = String::with_capacity(recs.len() * 64);
    for r in recs {
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            r_chrs[r.r_chr as usize].name,
            r.r_start,
            r.r_end,
            q_chrs[r.q_chr as usize].name,
            r.q_start,
            r.q_end,
            strand,
            r.score,
        ));
    }
    out
}

/// The exact text [`write_segments`] would write. Split out so a benchmark can
/// hash the output without touching the filesystem.
///
/// # Example
/// (The item is private to the crate, so this is not run as a doctest.)
/// ```ignore
/// let empty = render_segments(&[], &[], &[], '+');
/// assert_eq!(empty, "");
/// ```
pub fn render_segments(
    hsps: &[SegmentPair],
    r_chrs: &[Chr],
    q_chrs: &[Chr],
    strand: char,
) -> String {
    let ordered: Box<dyn Iterator<Item = &SegmentPair>> = if strand == '-' {
        Box::new(hsps.iter().rev())
    } else {
        Box::new(hsps.iter())
    };

    let mut out = String::with_capacity(hsps.len() * 64);
    for e in ordered {
        let r = &r_chrs[chr_at(r_chrs, e.ref_start as usize)];
        let q = &q_chrs[chr_at(q_chrs, e.query_start as usize)];
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            r.name,
            e.ref_start as usize + 1 - r.start,
            e.ref_start as usize + e.len as usize + 1 - r.start,
            q.name,
            e.query_start as usize + 1 - q.start,
            e.query_start as usize + e.len as usize + 1 - q.start,
            strand,
            e.score,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reproducible mix of what a chunk holds: runs of identical HSPs (one
    /// alignment found from many seeds), HSPs contained in others on the same
    /// diagonal, overlaps that are not containment, and unrelated ones; query
    /// starts above the reference start too, where the diagonal wraps.
    fn mixed_chunk(n: usize, seed: u64) -> Vec<SegmentPair> {
        let mut x = seed | 1;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let r = next();
            let base = SegmentPair {
                ref_start: (r % 50_000) as u32,
                query_start: ((r >> 20) % 50_000) as u32,
                len: 20 + ((r >> 40) % 400) as u32,
                score: 3000 + ((r >> 50) % 9000) as i32,
            };
            match r >> 61 {
                0..=2 => {
                    for _ in 0..1 + (next() % 40) {
                        v.push(base);
                    }
                }
                3 | 4 => {
                    v.push(base);
                    let inset = (next() % 10) as u32;
                    v.push(SegmentPair {
                        ref_start: base.ref_start + inset,
                        query_start: base.query_start + inset,
                        len: base.len.saturating_sub(2 * inset).max(1),
                        score: base.score - 50,
                    });
                }
                5 => {
                    v.push(base);
                    v.push(SegmentPair {
                        ref_start: base.ref_start + 10,
                        query_start: base.query_start + 10,
                        len: base.len + 5,
                        score: base.score + 7,
                    });
                }
                _ => v.push(base),
            }
        }
        v.truncate(n);
        v
    }

    /// Round 128: the threaded dedup returns the vector of the serial one, for
    /// every thread count, below and above its threshold, and for chunks that
    /// are all one HSP or all distinct.
    #[test]
    fn threaded_dedup_is_the_serial_dedup() {
        for (n, seed) in [
            (0usize, 1u64),
            (1, 2),
            (2, 3),
            (17, 4),
            (40_000, 5),
            (200_003, 6),
        ] {
            let chunk = mixed_chunk(n, seed);
            let mut want = chunk.clone();
            dedup_and_order(&mut want, None);
            for threads in [1usize, 2, 3, 7, 24] {
                for min in [0usize, 1 << 10, 1 << 30] {
                    let mut got = chunk.clone();
                    dedup_par(&mut got, threads, min);
                    assert_eq!(got, want, "n {n} threads {threads} min {min}");
                }
            }
        }
        let one = vec![
            SegmentPair {
                ref_start: 9,
                query_start: 4,
                len: 30,
                score: 4000
            };
            100_000
        ];
        let mut want = one.clone();
        dedup_and_order(&mut want, None);
        let mut got = one;
        dedup_par(&mut got, 8, 0);
        assert_eq!(got, want);
        assert_eq!(got.len(), 1);
        let distinct: Vec<SegmentPair> = (0..100_000u32)
            .map(|i| SegmentPair {
                ref_start: i.wrapping_mul(2_654_435_761) % 1_000_003,
                query_start: i,
                len: 25,
                score: 3000,
            })
            .collect();
        let mut want = distinct.clone();
        dedup_and_order(&mut want, None);
        let mut got = distinct;
        dedup_par(&mut got, 8, 0);
        assert_eq!(got, want);
    }

    #[test]
    fn many_chunks_at_once_are_each_on_their_own() {
        // Empty ones, small ones and two that go through the threaded sort.
        let sizes = [0, 1, 5000, 0, PAR_MIN + 77, 12, 300, PAR_MIN, 9000];
        let chunks: Vec<Vec<SegmentPair>> = sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| mixed_chunk(n, i as u64 * 7 + 3))
            .collect();
        let want: Vec<Vec<SegmentPair>> = chunks
            .iter()
            .map(|c| {
                let mut c = c.clone();
                dedup_and_order(&mut c, None);
                c
            })
            .collect();
        for threads in [1, 3, 16] {
            assert_eq!(dedup_and_order_all(chunks.clone(), threads), want);
        }
        assert!(dedup_and_order_all(Vec::new(), 4).is_empty());
    }

    /// Round 128: `par_sort` gives the sorted vector in both orders, with
    /// fewer elements than threads would like and with every element equal to
    /// a splitter.
    #[test]
    fn par_sort_sorts() {
        for n in [0usize, 5, 16_383, 16_384, 70_000, 300_000] {
            for cmp in [
                by_diagonal as fn(&SegmentPair, &SegmentPair) -> Ordering,
                by_lastz,
            ] {
                let v = mixed_chunk(n, 11 + n as u64);
                let mut want = v.clone();
                want.sort_by(cmp);
                for threads in [1usize, 2, 5, 24] {
                    let mut got = v.clone();
                    par_sort(&mut got, cmp, threads);
                    assert_eq!(got, want, "n {n} threads {threads}");
                }
            }
        }
    }

    fn sp(r: u32, q: u32, len: u32, score: i32) -> SegmentPair {
        SegmentPair {
            ref_start: r,
            query_start: q,
            len,
            score,
        }
    }

    #[test]
    fn diagonal_wraps_like_uint32() {
        assert_eq!(sp(10, 4, 0, 0).diagonal(), 6);
        assert_eq!(sp(4, 10, 0, 0).diagonal(), u32::MAX - 5);
        assert!(by_diagonal(&sp(10, 4, 0, 0), &sp(4, 10, 0, 0)) == Ordering::Less);
    }

    #[test]
    fn sort_key_is_diag_start_len_then_score_descending() {
        let mut v = vec![
            sp(5, 0, 3, 100),
            sp(5, 0, 3, 900),
            sp(5, 0, 1, 10),
            sp(4, 0, 9, 1),
        ];
        v.sort_by(by_diagonal);
        assert_eq!(
            v,
            vec![
                sp(4, 0, 9, 1),
                sp(5, 0, 1, 10),
                sp(5, 0, 3, 900),
                sp(5, 0, 3, 100)
            ]
        );
    }

    #[test]
    fn dedup_drops_contained_segments_on_the_same_diagonal() {
        // Same diagonal: [0,10) swallows [0,5) and [6,8); a different diagonal
        // is never merged even when the intervals nest.
        let mut v = vec![
            sp(0, 0, 10, 50),
            sp(0, 0, 5, 40),
            sp(6, 6, 2, 30),
            sp(0, 1, 4, 20),
        ];
        dedup_and_order(&mut v, None);
        assert_eq!(v.len(), 2, "one survivor per diagonal, got {v:?}");
        assert!(v.contains(&sp(0, 1, 4, 20)));
        assert!(
            v.contains(&sp(0, 0, 5, 40)),
            "shortest sorts first and is the one kept"
        );
    }

    #[test]
    fn dedup_compares_against_previous_input_not_last_kept() {
        // a=[0,5) b=[0,10) c=[6,8), all on diagonal 0. Comparing against the
        // previous input drops c (contained in b); comparing against the last
        // kept element (a) would have retained it.
        let mut v = vec![sp(0, 0, 5, 10), sp(0, 0, 10, 20), sp(6, 6, 2, 30)];
        dedup_and_order(&mut v, None);
        assert_eq!(v, vec![sp(0, 0, 5, 10)]);
    }

    #[test]
    fn lastz_order_is_query_major() {
        let mut v = vec![sp(9, 5, 1, 1), sp(1, 2, 1, 1), sp(0, 5, 1, 1)];
        v.sort_by(by_lastz);
        assert_eq!(v, vec![sp(1, 2, 1, 1), sp(0, 5, 1, 1), sp(9, 5, 1, 1)]);
    }
}
