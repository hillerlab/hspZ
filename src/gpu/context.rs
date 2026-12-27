// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! Reference bases stored beside every seed position, for the lossless join
//! (`gpu::join`): only hits proven to fail the score gate are dropped, by the
//! test of `gpu::proof`.
//!
//! The position table lists where each k-mer occurs in the reference. Beside
//! every entry this keeps 64 bases around it in two words:
//!
//! * `near`, 32 bases: the seed's free positions and the bases next to the seed,
//!   as many on the left as on the right (one more on the right if odd);
//! * `far`, 32 bases: the next 16 on either side.
//!
//! Those two words are the inner proof entry (`proof_fill`); the outer entry
//! beside them is added by `gpu::proof`. Without these tables the score gate
//! fetches reference bases from a random place for every hit.
//!
//! A word holds two bit planes of 32 bases: the codes' high bits in its low half
//! and their low bits in its high half, with `A C G T` as `0 1 2 3`. Two codes
//! a transition apart differ in the high bit alone; a transversion always
//! changes the low bit.
//!
//! The bases are the sequence's own also where it is soft-masked: homologous
//! sequence beside a masked stretch is evidence too. The device alphabet has
//! lost those bases, so the planes here are packed from the raw sequence.

/// Bases of the far word on each side.
pub(super) const FAR: u32 = 16;
/// 32-base groups of padding in front of and behind the raw planes. A window
/// starts at most `2 * FAR` bases before its position and spans at most four
/// groups.
pub(super) const PAD: u32 = 4;
/// Words of the packed planes of `bases` bases: one per 32 bases, one more,
/// and the padding at both ends ([`host::pack`]).
pub(super) fn plane_words(bases: usize) -> usize {
    bases / 32 + 1 + 2 * PAD as usize
}

/// 2-bit codes of everything that is not a base. The two differ by a
/// transversion, so two unknown stretches laid over each other do not match.
const REF_FILL: u8 = 1;
const QRY_FILL: u8 = 2;

/// The low word of `hi:lo >> s`, for `s` in `0..32`.
#[inline(always)]
pub(super) fn funnel(lo: u32, hi: u32, s: u32) -> u32 {
    (((lo as u64) | ((hi as u64) << 32)) >> s) as u32
}

/// The 32 bits from bit `k` on of the 96-bit window `c:w`, for `k` in `1..=63`.
/// The last one [`plane`] asks for starts at `FAR + 32` and the number of care
/// positions, of which a seed has at most 15 (`Shape::parse`).
#[inline(always)]
fn bits_at(w: u64, c: u32, k: u32) -> u32 {
    ((w >> k) | ((c as u64) << (64 - k))) as u32
}

/// How many bases of the near word lie left and right of the seed.
#[inline(always)]
pub(super) fn sides(free: u32) -> (u32, u32) {
    let beside = 32 - free.count_ones();
    (beside / 2, beside - beside / 2)
}

/// One bit plane of both words, from the four groups that hold the window and
/// the window's offset `o` in the first of them.
#[inline(always)]
fn plane(g: [u32; 4], o: u32, free: u32, size: u32) -> (u32, u32) {
    let (left, right) = sides(free);
    let w = (funnel(g[0], g[1], o) as u64) | ((funnel(g[1], g[2], o) as u64) << 32);
    let c = funnel(g[2], g[3], o);
    let seed = bits_at(w, c, FAR + left);
    let after = FAR + left + size;
    let mut near = bits_at(w, c, FAR) & ((1 << left) - 1);
    near |= (bits_at(w, c, after) & ((1 << right) - 1)) << left;
    let (mut m, mut k) = (free, left + right);
    while m != 0 {
        near |= ((seed >> m.trailing_zeros()) & 1) << k;
        m &= m - 1;
        k += 1;
    }
    let far = (w as u32 & 0xFFFF) | (bits_at(w, c, after + right) << 16);
    (near, far)
}

/// The near and the far word of the seed window that starts at base `pos`.
/// `free` has bit `p` set for every free position `p` of the `size` bases of
/// the seed.
///
/// # Safety
/// `planes` must be what [`pack`] returns for a sequence that holds `pos`.
#[inline(always)]
pub unsafe fn words(planes: *const u64, pos: u32, free: u32, size: u32) -> (u64, u64) {
    let start = pos + 32 * PAD - FAR - sides(free).0;
    let g = (start >> 5) as usize;
    let o = start & 31;
    // SAFETY: `g >= 2`, and `g + 3` is below the packed groups (see `PAD`).
    let (a, b, c, d) = unsafe {
        (
            *planes.add(g),
            *planes.add(g + 1),
            *planes.add(g + 2),
            *planes.add(g + 3),
        )
    };
    let hi = plane([a as u32, b as u32, c as u32, d as u32], o, free, size);
    let lo = plane(
        [
            (a >> 32) as u32,
            (b >> 32) as u32,
            (c >> 32) as u32,
            (d >> 32) as u32,
        ],
        o,
        free,
        size,
    );
    (
        (hi.0 as u64) | ((lo.0 as u64) << 32),
        (hi.1 as u64) | ((lo.1 as u64) << 32),
    )
}

#[cfg(test)]
pub(in crate::gpu) use host::pack;
pub use host::{Config, ProofTablesRefusal, Test};
#[cfg(test)]
pub(crate) use host::{TablesCase, tables_fit};
pub(in crate::gpu) use host::{Words, digest_note};

mod host {
    #[cfg(test)]
    use super::{FAR, sides};
    use super::{PAD, QRY_FILL, REF_FILL};
    use crate::gpu::proof::{self, Pair};
    use crate::gpu::{Engine, copy_prefix, device_memory, elementwise, uninitialized};
    use cuda_core::DeviceBuffer;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

    /// Which hits the stored bases drop.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Test {
        /// Those proven to fail the score gate (`gpu::proof`). Exact; for the
        /// join alone (`gpu::join`).
        Proof,
    }

    /// What a run asks of an engine for the stored bases.
    #[derive(Clone, Copy)]
    pub struct Config<'a> {
        pub test: Test,
        /// Bit `p` set for every free position `p` of the seed.
        pub free: u32,
        /// The reference block as it was read, soft-masking included.
        pub raw: &'a [u8],
        /// Device bytes the plan counts for a hit (`plan::device_bytes_per_hit`).
        pub bytes_per_hit: u64,
        /// Whether `--max-hits` hits must still fit beside the tables. The join alone
        /// does without that room; the seed lookup, also for a chunk that the join leaves
        /// to it, does not.
        pub hits: bool,
        pub threads: usize,
        /// The lossless test alone: the stored bases of one of this many windows of
        /// seed words at a time ([`Windows`]). 0 or 1: of all positions at once.
        pub windows: u32,
        /// Whether this run asked for merged blocks and runs with unmerged
        /// blocks instead, so its windows are off: the proof-tables refusal
        /// advises `--join-windows` only when this is false.
        pub blocks_not_merged: bool,
        /// The join was chosen by the program for this run: with at most one
        /// window asked for, window counts of 1, 2, 4, 8 and 16 are tried in
        /// order and the first that fits the memory rule is taken.
        pub auto: bool,
        /// The largest query block, in bases, that this engine serves. With
        /// `auto`, the memory rule counts the join's own buffers for that
        /// block beside the tables (both query strands' planes included).
        pub query_bases: u64,
    }

    /// The free positions of a seed pattern.
    pub fn free_positions(size: usize, care: &[usize]) -> Result<u32, String> {
        if size > 32 || care.len() > 15 {
            return Err(format!(
                "the lossless join takes seeds of up to 32 bases and 15 care positions (this one has {size} and {})",
                care.len()
            ));
        }
        let all = if size == 32 {
            u32::MAX
        } else {
            (1 << size) - 1
        };
        Ok(care.iter().fold(all, |m, &p| m & !(1 << p)))
    }

    fn code(c: u8, fill: u8) -> u8 {
        match c {
            b'A' | b'a' => 0,
            b'C' | b'c' => 1,
            b'G' | b'g' => 2,
            b'T' | b't' => 3,
            _ => fill,
        }
    }

    /// Two bit planes of `seq`, one word per 32 bases, with padding of `fill`.
    pub fn pack(seq: &[u8], fill: u8, threads: usize) -> Vec<u64> {
        let blank = u64::from(u32::MAX) * (u64::from(fill >> 1) | u64::from(fill & 1) << 32);
        let mut out = vec![blank; super::plane_words(seq.len())];
        let mut table = [0u64; 256];
        for (c, t) in table.iter_mut().enumerate() {
            let k = u64::from(code(c as u8, fill));
            *t = k >> 1 | (k & 1) << 32;
        }
        let inner = &mut out[PAD as usize..PAD as usize + seq.len().div_ceil(32)];
        let part = inner.len().div_ceil(threads.max(1)).max(1);
        std::thread::scope(|s| {
            for (o, q) in inner.chunks_mut(part).zip(seq.chunks(part * 32)) {
                let table = &table;
                s.spawn(move || {
                    for (w, bases) in o.iter_mut().zip(q.chunks(32)) {
                        let used = if bases.len() == 32 {
                            0
                        } else {
                            blank & (u64::from(u32::MAX << bases.len()) * 0x1_0000_0001)
                        };
                        *w = bases
                            .iter()
                            .enumerate()
                            .fold(used, |w, (b, &c)| w | table[usize::from(c)] << b);
                    }
                });
            }
        });
        out
    }

    /// The bases beside every entry of the reference's position table, and what
    /// the test needs with them.
    pub(in crate::gpu) enum Words {
        Proof {
            inner: DeviceBuffer<Pair>,
            outer: DeviceBuffer<Pair>,
            /// How many symbols other than `ACGTN` the reference holds where a
            /// hit is tested, at most.
            other: u32,
            /// The bound's scores for the resident query.
            scores: Option<proof::Scores>,
        },
    }

    impl Test {
        /// Device bytes of the bases stored beside one position.
        fn entry_bytes(&self) -> u64 {
            match self {
                Self::Proof => 32,
            }
        }
    }

    impl Words {
        /// As [`Test::entry_bytes`].
        pub(in crate::gpu) fn entry_bytes(&self) -> u64 {
            match self {
                Self::Proof { .. } => Test::Proof.entry_bytes(),
            }
        }
    }

    /// The stored bases on one engine (one reference block).
    pub(in crate::gpu) struct Context {
        pub(in crate::gpu) words: Words,
        pub(in crate::gpu) free: u32,
        threads: usize,
        /// Planes of both query strands, and the swap they belong to.
        pub(in crate::gpu) query: [DeviceBuffer<u64>; 2],
        pub(in crate::gpu) query_swap: u32,
        /// The reference's windows, if there are several.
        pub(in crate::gpu) windows: Option<Windows>,
    }

    /// The reference's lists cut by seed word into windows, each a whole small
    /// reference for the join's kernels: its own list ends, empty outside its words, and its
    /// own positions, numbered from 0 and as global as the whole table's. The stored bases
    /// (`Words::Proof`) are those of one window, made again from the reference's planes, which
    /// stay, when another one is joined. A list is never divided, so its rounds are the same.
    pub(in crate::gpu) struct Windows {
        /// Where every window begins, by word, and where the last one ends.
        pub(in crate::gpu) words: Vec<usize>,
        /// The same by entry of the whole table.
        entries: Vec<u32>,
        pub(in crate::gpu) ends: Vec<DeviceBuffer<u32>>,
        pub(in crate::gpu) positions: Vec<DeviceBuffer<u32>>,
        planes: DeviceBuffer<u64>,
        /// The window whose bases the tables hold.
        resident: Option<usize>,
    }

    impl Windows {
        pub(in crate::gpu) fn count(&self) -> usize {
            self.positions.len()
        }

        /// The positions of all windows.
        pub(in crate::gpu) fn entries(&self) -> usize {
            self.entries[self.entries.len() - 1] as usize
        }

        /// The window a strand is joined with first: the one whose bases are there.
        pub(in crate::gpu) fn first(&self) -> usize {
            self.resident.unwrap_or(0)
        }
    }

    /// Where the windows of a table whose lists end at `ends` begin, by word, and
    /// where the last one ends (`ends.len()`). `windows` windows, or one for every list with
    /// entries if there are fewer, no list divided and each with entries, all within the longest
    /// list of each other: their sizes lie in `lo..=lo + longest` for the largest `lo` that the
    /// path of fewest entries still fits. Such cuts exist: list ends are at most `longest`
    /// apart, so `k` windows of `lo..=lo + longest` entries reach every list end from the
    /// earliest one to the latest one; the latest for `lo` is never before the earliest for
    /// `lo + 1`, so for that largest `lo` the end of the table is reached. So none is further
    /// than the longest list from `n / windows` either. With `tiny`
    /// (`HSPZ_JOIN_WINDOW_WORDS`, a test knob), a window of at most that many words with
    /// entries is cut out behind every cut.
    pub(in crate::gpu) fn window_cuts(ends: &[u32], windows: u32, tiny: Option<u32>) -> Vec<usize> {
        let words = ends.len();
        let before = |k: usize| if k == 0 { 0 } else { u64::from(ends[k - 1]) };
        let n = before(words);
        let lens = (0..words).map(|k| before(k + 1) - before(k));
        let filled = lens.clone().filter(|&len| len > 0).count() as u64;
        let longest = lens.max().unwrap_or(0);
        if n == 0 {
            return vec![0, words];
        }
        let w = u64::from(windows.max(1)).min(filled);
        // A cut goes where a list ends: the first such end at or after `x` (past `n` if there
        // is none), and the last at or before `y`.
        let first = |x: u64| match x {
            0 => 0,
            _ => ends
                .get(ends.partition_point(|&e| u64::from(e) < x))
                .map_or(n + 1, |&e| u64::from(e)),
        };
        let last = |y: u64| {
            if y >= n {
                return n;
            }
            match ends.partition_point(|&e| u64::from(e) <= y) {
                0 => 0,
                i => u64::from(ends[i - 1]),
            }
        };
        // Where `w` windows of at least `lo` entries end at the earliest. `lo = 1` fits, since
        // there are at least `w` lists with entries, and `lo` cannot be more than `n / w`.
        let fewest = |lo: u64| (0..w).fold(0, |at, _| if at > n { at } else { first(at + lo) });
        let (mut lo, mut most) = (1, n / w);
        while lo < most {
            let mid = (lo + most).div_ceil(2);
            if fewest(mid) <= n {
                lo = mid;
            } else {
                most = mid - 1;
            }
        }
        // Windows of `lo..=lo + longest` entries reach every end between these two after
        // `k` windows, and `n` after `w`.
        let (mut early, mut late) = (vec![0u64], vec![0u64]);
        for k in 0..w as usize {
            early.push(first(early[k] + lo));
            late.push(last(n.min(late[k] + lo + longest)));
        }
        // Back from `n`: every cut the last end the next one is reached from.
        let mut ends_at = vec![n];
        for k in (1..w as usize).rev() {
            let next = ends_at[ends_at.len() - 1];
            let at = last(late[k].min(next.saturating_sub(lo)));
            debug_assert!(early[k] <= at && next - at <= lo + longest);
            ends_at.push(at);
        }
        let mut cuts = Vec::new();
        for &e in ends_at[1..].iter().rev() {
            // The first word that ends there: empty lists go to the next window.
            let at = ends.partition_point(|&x| u64::from(x) < e) + 1;
            cuts.push(at);
            if let Some(most) = tiny {
                let (mut k, mut seen) = (at, 0);
                while k < words && seen < most {
                    seen += u32::from(before(k + 1) > before(k));
                    k += 1;
                }
                cuts.push(k);
            }
        }
        cuts.sort_unstable();
        let mut out = vec![0];
        for k in cuts {
            if before(out[out.len() - 1]) < before(k) && before(k) < n {
                out.push(k);
            }
        }
        out.push(words);
        out
    }

    /// The list ends of the window of words `from..to` of a table whose lists end
    /// at `ends`: its own lists, numbered from 0, and every other one empty.
    pub(in crate::gpu) fn window_ends(ends: &[u32], from: usize, to: usize) -> Vec<u32> {
        let before = |k: usize| if k == 0 { 0 } else { ends[k - 1] };
        let (first, last) = (before(from), before(to));
        let local = |(k, &e): (usize, &u32)| match k {
            k if k < from => 0,
            k if k < to => e - first,
            _ => last - first,
        };
        ends.iter().enumerate().map(local).collect()
    }

    static DIGEST: AtomicU64 = AtomicU64::new(0);

    /// `HSPZ_CONTEXT_DIGEST=1`: one number for all surviving anchors of a run,
    /// whatever their order and their chunks, to hold two ways of finding them
    /// against each other (`gpu::join`). It copies every anchor to the host.
    fn digest_asked() -> bool {
        static REQUEST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *REQUEST.get_or_init(|| std::env::var("HSPZ_CONTEXT_DIGEST").as_deref() == Ok("1"))
    }

    /// The figures of one window count of the proof tables: seed positions,
    /// plane words, bytes beside one position, the largest window's
    /// positions (`None` for the whole table), the window count, the list
    /// ends, the hit capacity the tables start from, bytes per hit,
    /// `--max-hits`, free device bytes and whether hits are held beside the
    /// tables.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct TablesCase {
        pub(crate) positions: u64,
        pub(crate) plane_words: u64,
        pub(crate) entry_bytes: u64,
        pub(crate) largest_window: Option<u64>,
        pub(crate) windows: u64,
        pub(crate) list_ends: u64,
        pub(crate) hit_capacity: u64,
        pub(crate) bytes_per_hit: u64,
        pub(crate) max_hits: u64,
        pub(crate) free: u64,
        pub(crate) hits_held: bool,
        /// Bytes of the join's own buffers beside the tables, counted in
        /// both conditions of the rule and in the hits left. Zero when the
        /// join is an explicit request.
        pub(crate) beside_bytes: u64,
    }

    /// A window count whose tables fit: their bytes, the beside bytes, and
    /// the hits left beside them.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct TablesFit {
        pub(crate) bytes: u64,
        pub(crate) beside_bytes: u64,
        pub(crate) left: u64,
    }

    /// The figures of a window count whose tables do not fit.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct TablesRefusalFigures {
        bytes: u64,
        beside_bytes: u64,
        left: u64,
        max_hits: u64,
        free: u64,
    }

    /// The memory rule for one window count: its bytes, the hits left beside
    /// them, or the refusal's figures. A count is refused when hits are held
    /// beside the tables and fewer than `--max-hits` hits are left, or when
    /// free bytes are below the tables' bytes plus the beside bytes plus
    /// 1 GiB. The hits left are computed from tables and beside bytes
    /// together.
    pub(crate) fn tables_fit(case: &TablesCase) -> Result<TablesFit, TablesRefusalFigures> {
        let bytes = match case.largest_window {
            None => case.entry_bytes * case.positions + 3 * 8 * case.plane_words,
            Some(largest) => {
                let held = case.entry_bytes * largest
                    + 3 * 8 * case.plane_words
                    + case.windows * 4 * case.list_ends
                    + if case.hits_held {
                        4 * case.positions
                    } else {
                        0
                    };
                held.max(4 * case.positions)
            }
        };
        let need = bytes.saturating_add(case.beside_bytes);
        let left = case
            .hit_capacity
            .saturating_sub(need.div_ceil(case.bytes_per_hit.max(1)));
        if (case.hits_held && left < case.max_hits) || case.free < need.saturating_add(1 << 30) {
            return Err(TablesRefusalFigures {
                bytes,
                beside_bytes: case.beside_bytes,
                left,
                max_hits: case.max_hits,
                free: case.free,
            });
        }
        Ok(TablesFit {
            bytes,
            beside_bytes: case.beside_bytes,
            left,
        })
    }

    /// The first case a generator yields that fits, with its place among the
    /// yielded cases; the generator is called only until that case, so a
    /// caller computes each case only when the ones before it were refused.
    /// When none fits, the refusal figures of the yielded case with the
    /// smallest need (tables plus beside bytes), with its place.
    fn first_tables_fit(
        mut next: impl FnMut() -> Option<TablesCase>,
    ) -> Result<(usize, TablesFit), (usize, TablesRefusalFigures)> {
        let mut refusal: Option<(usize, TablesRefusalFigures)> = None;
        let mut at = 0usize;
        while let Some(case) = next() {
            match tables_fit(&case) {
                Ok(fit) => return Ok((at, fit)),
                Err(figures) => {
                    let need = figures.bytes.saturating_add(figures.beside_bytes);
                    let smaller = match &refusal {
                        None => true,
                        Some((_, best)) => need < best.bytes.saturating_add(best.beside_bytes),
                    };
                    if smaller {
                        refusal = Some((at, figures));
                    }
                }
            }
            at += 1;
        }
        Err(refusal.unwrap_or((
            0,
            TablesRefusalFigures {
                bytes: 0,
                beside_bytes: 0,
                left: 0,
                max_hits: 0,
                free: 0,
            },
        )))
    }

    /// The proof-tables memory refusal as a typed error: its `Display` is
    /// the refusal's text, and a caller recognises it by this type.
    #[derive(Debug)]
    pub struct ProofTablesRefusal {
        text: String,
    }

    impl std::fmt::Display for ProofTablesRefusal {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.text)
        }
    }

    impl std::error::Error for ProofTablesRefusal {}

    /// The figures of a proof-tables refusal: the tables' bytes, the
    /// reference block, its seed positions, room left for hits against
    /// `--max-hits`, and device memory free.
    struct ProofTablesFigures {
        bytes: u64,
        beside_bytes: u64,
        ref_len: u32,
        n: usize,
        held_in: String,
        left: u64,
        max_hits: u32,
        free: u64,
    }

    /// The whole refusal for proof tables that do not fit, as a pure
    /// function of the figures at hand and `not_merged`. With the blocks
    /// of this run not merged the join's windows are off, so the refusal
    /// does not advise `--join-windows`; it names the line that says the
    /// blocks are not merged and the settings to try instead. With the
    /// blocks merged it advises more windows or a smaller `--join-merge`,
    /// the option that sets a merged group's size.
    fn join_proof_tables_refusal(figures: &ProofTablesFigures, not_merged: bool) -> String {
        let advice = if not_merged {
            "the blocks of this run are not merged (see the line `hspz lossless join: blocks not merged` above), so the join's windows are off; settings to try: leave out --join-merge (the join's windows then stay on), a smaller reference block (--seq-block-size), or a run without --join (the same output, slower)"
        } else {
            "use more windows of the reference (--join-windows), or a smaller \
             --join-merge"
        };
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let ProofTablesFigures {
            bytes,
            beside_bytes,
            ref_len,
            n,
            held_in,
            left,
            max_hits,
            free,
        } = figures;
        let beside = if *beside_bytes == 0 {
            String::new()
        } else {
            format!(
                ", beside {:.1} GiB of the join's own buffers",
                gib(*beside_bytes)
            )
        };
        format!(
            "the join's proof tables take {:.1} GiB for a reference block of {} bases with {n} seed \
             positions{held_in}{beside}. That leaves room for {left} hits where --max-hits is {} ({:.1} GiB are free on \
             the device); {advice}",
            gib(*bytes),
            ref_len,
            max_hits,
            gib(*free)
        )
    }

    /// The digest for a report line, or nothing.
    pub(in crate::gpu) fn digest_note() -> String {
        if digest_asked() {
            format!(" digest={:016x}", DIGEST.load(Relaxed))
        } else {
            String::new()
        }
    }

    impl Engine {
        /// Fills the context tables of the resident position table.
        pub fn context_build(&mut self, cfg: Config<'_>) -> Fallible<()> {
            if self.dump_raw
                || self.census.is_some()
                || self.collect_hit_stats
                || self.paired.is_some()
                || self.folded()
            {
                return Err("the lossless join cannot run with raw dumps, hit statistics, the survivor census, --paired or the transition fold".into());
            }
            if cfg.raw.len() != self.ref_len as usize {
                return Err(format!(
                    "the lossless join needs the reference block's own bases ({} given for a block of {})",
                    cfg.raw.len(),
                    self.ref_len
                )
                .into());
            }
            let n = self.pos_table.len();
            let host = pack(cfg.raw, REF_FILL, cfg.threads);
            // The plan gave all of the budget to hits. The two tables, the
            // reference's planes while they are read and both strands' planes of
            // a query as long as the reference are paid for with capacity, as the
            // folded tables are. `--max-hits` hits must still fit, since a chunk
            // may keep all of its hits. With windows the rule also counts the
            // planes, which stay, every window's list ends, and the whole
            // position table if the seed lookup may still need it
            // (`Engine::without_join`), beside the windows' copies. A
            // program-chosen join also counts its own buffers beside the
            // tables (`beside_bytes` below).
            let free_real = device_memory().0 as u64;
            let free_limit = crate::gpu::join::knob_u64("HSPZ_JOIN_TABLES_FREE", 0)?;
            let free = match free_limit {
                Some(limit) => free_real.min(limit),
                None => free_real,
            };
            let hit_capacity = match free_limit {
                Some(limit) => u64::from(self.hit_capacity).min(limit / cfg.bytes_per_hit.max(1)),
                None => u64::from(self.hit_capacity),
            };
            let requested: Vec<u32> = if cfg.auto && cfg.windows <= 1 {
                vec![1, 2, 4, 8, 16]
            } else {
                vec![cfg.windows]
            };
            let beside_bytes = if cfg.auto {
                crate::gpu::join::join_own_buffers_bytes(
                    self.index_table.len() as u64,
                    cfg.query_bases,
                )
            } else {
                0
            };
            // Cases are made one at a time, each only when the count before
            // it was refused: the one-window case needs no read-back of the
            // list ends, and the ends are read once, for the first count
            // past one window that is tried.
            let (positions, plane_words, entry_bytes, max_hits) = (
                n as u64,
                host.len() as u64,
                cfg.test.entry_bytes(),
                u64::from(self.max_hits),
            );
            let (bytes_per_hit, hits_held) = (cfg.bytes_per_hit, cfg.hits);
            let mut ends: Option<Vec<u32>> = None;
            let mut tiny: Option<Option<u32>> = None;
            let mut words_by_case: Vec<Option<Vec<usize>>> = Vec::new();
            let mut lazy_error: Option<Box<dyn std::error::Error>> = None;
            let mut next_at = 0usize;
            let (index_table, stream) = (&self.index_table, &self.stream);
            let tried = first_tables_fit(|| {
                let asked = *requested.get(next_at)?;
                next_at += 1;
                let (largest_window, windows) = if asked > 1 {
                    if ends.is_none() {
                        match index_table.to_host_vec(stream) {
                            Ok(read) => ends = Some(read),
                            Err(e) => {
                                lazy_error = Some(e.into());
                                return None;
                            }
                        }
                        match crate::gpu::join::knob("HSPZ_JOIN_WINDOW_WORDS", 1) {
                            Ok(v) => tiny = Some(v),
                            Err(e) => {
                                lazy_error = Some(e);
                                return None;
                            }
                        }
                    }
                    let ends_ref = ends.as_deref().expect("list ends read for several windows");
                    let words = window_cuts(ends_ref, asked, tiny.expect("window knob read"));
                    let before = |k: usize| {
                        if k == 0 {
                            0
                        } else {
                            u64::from(ends_ref[k - 1])
                        }
                    };
                    let largest = words
                        .windows(2)
                        .map(|w| before(w[1]) - before(w[0]))
                        .max()
                        .unwrap_or(0);
                    let count = words.len() as u64 - 1;
                    words_by_case.push(Some(words));
                    (Some(largest), count)
                } else {
                    words_by_case.push(None);
                    (None, 1)
                };
                Some(TablesCase {
                    positions,
                    plane_words,
                    entry_bytes,
                    largest_window,
                    windows,
                    list_ends: ends.as_ref().map_or(0, |e| e.len() as u64),
                    hit_capacity,
                    bytes_per_hit,
                    max_hits,
                    free,
                    hits_held,
                    beside_bytes,
                })
            });
            if let Some(e) = lazy_error {
                return Err(e);
            }
            let (chosen, fit) = match tried {
                Ok(pair) => pair,
                Err((at, figures)) => {
                    let held_in = match words_by_case.get(at) {
                        Some(Some(words)) => format!(" in {} windows", words.len() - 1),
                        _ => String::new(),
                    };
                    let figures = ProofTablesFigures {
                        bytes: figures.bytes,
                        beside_bytes: figures.beside_bytes,
                        ref_len: self.ref_len,
                        n,
                        held_in,
                        left: figures.left,
                        max_hits: self.max_hits,
                        free,
                    };
                    return Err(Box::new(ProofTablesRefusal {
                        text: join_proof_tables_refusal(&figures, cfg.blocks_not_merged),
                    }));
                }
            };
            let left = fit.left;
            if cfg.hits {
                self.hit_capacity = left as u32;
            }
            let cut = ends.and_then(|ends| {
                std::mem::take(&mut words_by_case[chosen]).map(|words| (ends, words))
            });
            // The whole table is given up here if the seed lookup will not need it.
            let windows = match &cut {
                None => None,
                Some((ends, words)) => Some(self.window_tables(ends, words, cfg.hits)?),
            };
            let planes = DeviceBuffer::from_host(&self.stream, &host)?;
            // SAFETY: with no windows, `proof_fill` writes all `n` entries of
            // both tables from this reference's planes and position table
            // before anything reads them; with windows, `proof_fill` fills
            // the first entries for a window's positions in
            // `Engine::context_window` before that window is joined.
            let words = unsafe {
                // With windows: as long as the largest one, and filled when a
                // window is joined (`Engine::context_window`).
                let len = windows.as_ref().map_or(n, |w| w.2);
                let mut inner = uninitialized::<Pair>(&self.stream, len)?;
                let mut outer = uninitialized::<Pair>(&self.stream, len)?;
                if windows.is_none() {
                    self.module.proof_fill(
                        &self.stream,
                        elementwise(),
                        &self.pos_table,
                        &planes,
                        cfg.free,
                        self.seed_size,
                        n as u32,
                        &mut inner,
                        &mut outer,
                    )?;
                }
                Words::Proof {
                    inner,
                    outer,
                    other: proof::other_symbols(
                        cfg.raw,
                        proof::span(cfg.free, self.seed_size),
                        cfg.threads,
                    ),
                    scores: None,
                }
            };
            self.stream.synchronize()?;
            self.context = Some(Context {
                words,
                free: cfg.free,
                threads: cfg.threads,
                // SAFETY: empty.
                query: unsafe {
                    [
                        uninitialized(&self.stream, 0)?,
                        uninitialized(&self.stream, 0)?,
                    ]
                },
                query_swap: 0,
                windows: match (cut, windows) {
                    (Some((_, words)), Some((entries, ends, largest, positions))) => {
                        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
                        let bases = cfg.test.entry_bytes();
                        eprintln!(
                            "hspz join windows: {} windows of {n} seed positions, the largest {largest}: stored bases \
                             {:.1} MiB on the device instead of {:.1} MiB, whole position table {}, {:.1} MiB free",
                            positions.len(),
                            mib(bases * largest as u64),
                            mib(bases * n as u64),
                            if self.pos_table.is_empty() {
                                "given up"
                            } else {
                                "kept"
                            },
                            mib(device_memory().0 as u64),
                        );
                        crate::gpu::join::windowed(positions.len());
                        Some(Windows {
                            words,
                            entries,
                            ends,
                            positions,
                            planes,
                            resident: None,
                        })
                    }
                    _ => None,
                },
            });
            Ok(())
        }

        /// Every window's positions, copied on the device from the whole table, and
        /// its list ends ([`window_ends`]); then the whole table goes unless `whole` keeps it.
        /// Returns where the windows begin by entry, their ends, the largest one's entries and
        /// their positions.
        #[allow(clippy::type_complexity)]
        fn window_tables(
            &mut self,
            ends: &[u32],
            words: &[usize],
            whole: bool,
        ) -> Fallible<(
            Vec<u32>,
            Vec<DeviceBuffer<u32>>,
            usize,
            Vec<DeviceBuffer<u32>>,
        )> {
            let entries: Vec<u32> = words
                .iter()
                .map(|&k| if k == 0 { 0 } else { ends[k - 1] })
                .collect();
            let mut positions = Vec::with_capacity(words.len() - 1);
            for e in entries.windows(2) {
                let len = (e[1] - e[0]) as usize;
                // SAFETY: the copy below writes all `len` positions.
                let window = unsafe { uninitialized::<u32>(&self.stream, len)? };
                if len > 0 {
                    // SAFETY: `e[0]..e[1]` are entries of the whole table, and the window has
                    // `len` places; the two do not overlap.
                    unsafe {
                        cuda_core::memory::memcpy_dtod_async(
                            window.cu_deviceptr(),
                            self.pos_table.cu_deviceptr() + 4 * u64::from(e[0]),
                            4 * len,
                            self.stream.cu_stream(),
                        )?;
                    }
                }
                positions.push(window);
            }
            // The copies are done before the whole table may go.
            self.stream.synchronize()?;
            if !whole {
                // SAFETY: empty, and no kernel is left that reads the old one.
                self.pos_table = unsafe { uninitialized(&self.stream, 0)? };
            }
            let local =
                |w: &[usize]| DeviceBuffer::from_host(&self.stream, &window_ends(ends, w[0], w[1]));
            let lists = words.windows(2).map(local).collect::<Result<Vec<_>, _>>()?;
            let largest = positions.iter().map(DeviceBuffer::len).max().unwrap_or(0);
            Ok((entries, lists, largest, positions))
        }

        /// Puts the stored bases of window `w` into the tables if they hold another
        /// window's, from its positions and the reference's planes.
        pub(in crate::gpu) fn context_window(&mut self, w: usize) -> Fallible<()> {
            let x = self.context.as_ref().expect("checked by the join");
            if x.windows.as_ref().and_then(|win| win.resident) == Some(w) {
                return Ok(());
            }
            let stage = self.stage();
            let x = self.context.as_mut().expect("checked by the join");
            let (Some(win), Words::Proof { inner, outer, .. }) = (x.windows.as_mut(), &mut x.words)
            else {
                return Err("internal: the join's windows are for the lossless test alone".into());
            };
            let n = win.positions[w].len() as u32;
            // SAFETY: the kernel writes the first `n` entries of both tables, which are as long
            // as the largest window, from the window's positions in the planes of this
            // reference; the stream runs it after every launch that read them before.
            unsafe {
                self.module.proof_fill(
                    &self.stream,
                    elementwise(),
                    &win.positions[w],
                    &win.planes,
                    x.free,
                    self.seed_size,
                    n,
                    inner,
                    outer,
                )?;
            }
            win.resident = Some(w);
            crate::gpu::join::refilled();
            self.end_stage(stage, "join window")?;
            Ok(())
        }

        /// Packs both strands of the query that [`Engine::swap_query`] has just
        /// made resident, from their raw bases. It does nothing when the
        /// engine holds no context.
        pub fn context_query(&mut self, fwd: &[u8], rc: &[u8]) -> Fallible<()> {
            let Some(x) = self.context.as_mut() else {
                return Ok(());
            };
            if fwd.len() != self.query_len as usize {
                return Err(format!(
                    "the lossless join got {} raw query bases for a block of {}",
                    fwd.len(),
                    self.query_len
                )
                .into());
            }
            let Words::Proof { other, scores, .. } = &mut x.words;
            // A raw byte can change class under the complement (a `U`
            // becomes `A`), so the other strand need not have such
            // symbols where this one does. `here` counts the forward
            // query bytes, and that bounds the other strand's count too:
            // no byte of another class has a complement of this class
            // (`sequence::tests::no_byte_gains_class_x_under_the_complement`).
            let span = proof::span(x.free, self.seed_size);
            let here = proof::other_symbols(fwd, span, x.threads);
            // The bare refusal: `run` adds the setting to try after this
            // text. The threshold checked is the converted one the
            // engine compares with, as the early call in `run` checks.
            proof::in_range_thresholds(
                &self.sieve.sub_mat,
                *other > 0,
                here > 0,
                self.xdrop,
                self.gate_thresh,
                self.hspthresh,
            )?;
            *scores = Some(proof::classes(&self.sieve.sub_mat, *other, here)?);
            for (strand, seq) in [fwd, rc].into_iter().enumerate() {
                let host = pack(seq, QRY_FILL, x.threads);
                x.query[strand] = DeviceBuffer::from_host(&self.stream, &host)?;
            }
            x.query_swap = self.query_swaps;
            Ok(())
        }

        /// Adds the first `n` anchors of `buf_anchor` to the run's digest, if
        /// one was asked for, and those whose seed is at one of the positions of
        /// `twice` (ascending) a second time: seeds that two chunks hold.
        pub(in crate::gpu) fn context_digest(
            &mut self,
            rev: bool,
            n: u32,
            twice: &[u32],
        ) -> Fallible<()> {
            if !digest_asked() || n == 0 {
                return Ok(());
            }
            let anchors = copy_prefix(&self.buf_anchor, &self.stream, n as usize)?;
            self.pipeline_syncs += 1;
            // Two strands or two query blocks may share an anchor.
            let salt = u64::from(self.query_swaps << 1 | rev as u32) << 1 | 1;
            let sum = anchors.iter().fold(0u64, |sum, &a| {
                // The finalizer of SplitMix64.
                let mut x = a.wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                x ^= x >> 31;
                let seed = (a >> 32) as u32 - self.seed_size;
                if twice.binary_search(&seed).is_ok() {
                    x = x.wrapping_mul(2);
                }
                sum.wrapping_add(x)
            });
            DIGEST.fetch_add(sum, Relaxed);
            Ok(())
        }
    }

    /// The base at `p`, or the fill outside the sequence.
    #[cfg(test)]
    fn base(seq: &[u8], p: i64, fill: u8) -> u8 {
        usize::try_from(p)
            .ok()
            .and_then(|p| seq.get(p))
            .map_or(fill, |&c| code(c, fill))
    }

    /// Offsets from the seed's start of the bases of both words, in bit order.
    #[cfg(test)]
    fn offsets(free: u32, size: u32) -> ([i64; 32], [i64; 32]) {
        let (left, right) = sides(free);
        let (l, r, z) = (i64::from(left), i64::from(right), i64::from(size));
        let near: Vec<i64> = (-l..0)
            .chain(z..z + r)
            .chain((0..32).filter(|p| free >> p & 1 != 0).map(i64::from))
            .collect();
        let f = i64::from(FAR);
        let far: Vec<i64> = (-l - f..-l).chain(z + r..z + r + f).collect();
        (near.try_into().expect("32"), far.try_into().expect("32"))
    }

    /// A word, one base at a time.
    #[cfg(test)]
    fn word(seq: &[u8], pos: u32, off: &[i64; 32], fill: u8) -> u64 {
        off.iter().enumerate().fold(0, |w, (b, o)| {
            let k = u64::from(base(seq, i64::from(pos) + o, fill));
            w | (k >> 1 | (k & 1) << 32) << b
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn sequence(n: usize, mut x: u64) -> Vec<u8> {
            (0..n)
                .map(|_| {
                    x = x
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    b"ACGTacgtNnRX&ACGTACGTACGTACGTACG"[(x >> 33) as usize % 32]
                })
                .collect()
        }

        /// Every position of sequences of many lengths, for seeds with no free
        /// position and for the widest one the seed code takes.
        #[test]
        fn words_hold_the_bases_around_the_seed() {
            // Unknown against unknown is a transversion, never a match: the two fills differ in the low bit.
            assert_eq!((code(b'N', REF_FILL) ^ code(b'N', QRY_FILL)) & 1, 1);
            let spaced: Vec<usize> = [0, 1, 2, 4, 7, 8, 11, 13, 15, 16, 17, 18].to_vec();
            let wide: Vec<usize> = [0, 3, 9, 14, 20, 26, 31].to_vec();
            for (size, care) in [(12, (0..12).collect::<Vec<_>>()), (19, spaced), (32, wide)] {
                let free = free_positions(size, &care).unwrap();
                assert_eq!(free.count_ones() as usize, size - care.len());
                let (on, of) = offsets(free, size as u32);
                for (n, fill) in [
                    (size, 1u8),
                    (31, 2),
                    (32, 1),
                    (33, 2),
                    (64, 1),
                    (1000, 2),
                    (4099, 1),
                ] {
                    let seq = sequence(n.max(size), n as u64 + 7);
                    for threads in [1, 3] {
                        let planes = pack(&seq, fill, threads);
                        assert_eq!(planes.len(), seq.len() / 32 + 9);
                        for p in 0..seq.len() as u32 {
                            // SAFETY: packed above, and `p` is a base of it.
                            let got = unsafe {
                                super::super::words(planes.as_ptr(), p, free, size as u32)
                            };
                            assert_eq!(
                                got,
                                (word(&seq, p, &on, fill), word(&seq, p, &of, fill)),
                                "base {p} of {n}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn seeds_wider_than_a_word_are_refused() {
            assert!(free_positions(33, &[0, 32]).is_err());
            assert!(free_positions(19, &(0..16).collect::<Vec<_>>()).is_err());
            assert_eq!(free_positions(4, &[0, 1, 2, 3]), Ok(0));
        }

        /// List ends of tables with empty lists, long ones and none at all.
        fn tables() -> Vec<Vec<u32>> {
            let ends = |lens: &[u32]| -> Vec<u32> {
                lens.iter()
                    .scan(0, |end, &n| {
                        *end += n;
                        Some(*end)
                    })
                    .collect()
            };
            let mut x = 0x2545_F491_4F6C_DD1Du64;
            let mut random = |below: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % below) as u32
            };
            let mut out = vec![
                ends(&[4, 4, 4, 4]),
                ends(&[0, 3, 0, 2, 5, 0, 1]),
                ends(&[0; 9]),
                ends(&[7]),
                ends(&[0]),
                ends(&[0, 0, 0, 12]),
                ends(&[12, 0, 0, 0]),
                ends(&[1, 1, 900, 1, 1, 1, 0, 2]),
            ];
            // Many lists, a third of them empty, and one far longer than the rest.
            let mut lens: Vec<u32> = (0..5_000).map(|_| random(20).saturating_sub(6)).collect();
            lens[3_210] = 4_000;
            out.push(ends(&lens));
            // As many lists with entries as there are windows, and fewer.
            out.push(ends(&[0, 0, 5, 0, 0, 0, 9, 0, 0, 1, 0]));
            out
        }

        /// The proof-tables refusal, whole, in both forms: with the blocks
        /// merged it advises `--join-windows` or a smaller `--join-merge`;
        /// with them not merged it names the not-merged line and does not
        /// advise `--join-windows`.
        #[test]
        fn join_proof_tables_refusal_in_both_forms() {
            let figures = |held_in: &str| ProofTablesFigures {
                bytes: 1 << 30,
                beside_bytes: 0,
                ref_len: 100,
                n: 10,
                held_in: held_in.to_string(),
                left: 5,
                max_hits: 100,
                free: 1 << 30,
            };
            assert_eq!(
                join_proof_tables_refusal(&figures(""), false),
                "the join's proof tables take 1.0 GiB for a reference block of 100 bases with 10 seed \
                 positions. That leaves room for 5 hits where --max-hits is 100 (1.0 GiB are free on \
                 the device); use more windows of the reference (--join-windows), or a smaller \
                 --join-merge"
            );
            let unmerged = join_proof_tables_refusal(&figures(" in 2 windows"), true);
            assert_eq!(
                unmerged,
                "the join's proof tables take 1.0 GiB for a reference block of 100 bases with 10 seed \
                 positions in 2 windows. That leaves room for 5 hits where --max-hits is 100 (1.0 GiB are free on \
                 the device); the blocks of this run are not merged (see the line `hspz lossless join: blocks not merged` above), so the join's windows are off; settings to try: leave out --join-merge (the join's windows then stay on), a smaller reference block (--seq-block-size), or a run without --join (the same output, slower)"
            );
            assert!(
                !unmerged.contains("--join-windows"),
                "the unmerged form advises no windows: {unmerged}"
            );
            // With beside bytes, the clause follows the windows part; the
            // tables' GiB figure stays the tables' own.
            let mut beside = figures(" in 16 windows");
            beside.beside_bytes = 1 << 29;
            assert_eq!(
                join_proof_tables_refusal(&beside, false),
                "the join's proof tables take 1.0 GiB for a reference block of 100 bases with 10 seed \
                 positions in 16 windows, beside 0.5 GiB of the join's own buffers. That leaves room for 5 hits where --max-hits is 100 (1.0 GiB are free on \
                 the device); use more windows of the reference (--join-windows), or a smaller \
                 --join-merge"
            );
        }

        /// The memory rule as a table: bytes and hits left per window count,
        /// the first count that fits, and each boundary of the rule.
        #[test]
        fn join_tables_first_fit_boundaries_and_refusals() {
            let gib = 1u64 << 30;
            let case =
                |largest: Option<u64>, windows: u64, hit_capacity: u64, free: u64| TablesCase {
                    positions: 1000,
                    plane_words: 10,
                    entry_bytes: 32,
                    largest_window: largest,
                    windows,
                    list_ends: 10,
                    hit_capacity,
                    bytes_per_hit: 10,
                    max_hits: 100,
                    free,
                    hits_held: true,
                    beside_bytes: 0,
                };
            // Bytes: whole 32*1000 + 24*10 = 32240; a windowed count is
            // 32*largest + 24*10 + 4*10*windows + 4*1000.
            let counts = [
                (None, 1, 32240),
                (Some(400), 2, 17120),
                (Some(200), 4, 10800),
                (Some(100), 8, 7760),
                (Some(50), 16, 6480),
            ];
            let at = |free: u64, hit_capacity: u64| -> Vec<TablesCase> {
                counts
                    .iter()
                    .map(|&(largest, windows, _)| case(largest, windows, hit_capacity, free))
                    .collect()
            };
            let first = |cases: &[TablesCase]| {
                let mut it = cases.iter().copied();
                first_tables_fit(move || it.next())
            };
            // Fits with one window, and that count is the choice.
            let all = at(1 << 40, 100_000);
            assert_eq!(
                tables_fit(&all[0]).unwrap(),
                TablesFit {
                    bytes: 32240,
                    beside_bytes: 0,
                    left: 100_000 - 3224,
                }
            );
            assert_eq!(first(&all).unwrap().0, 0);
            // One window refused, two taken: free bytes exactly the two-window
            // bytes plus 1 GiB fit, one byte fewer does not.
            let two = at(17120 + gib, 100_000);
            assert!(tables_fit(&two[0]).is_err());
            assert_eq!(tables_fit(&two[1]).unwrap().bytes, 17120);
            assert_eq!(first(&two).unwrap().0, 1);
            assert!(tables_fit(&case(None, 1, 100_000, 32240 + gib - 1)).is_err());
            assert!(tables_fit(&case(None, 1, 100_000, 32240 + gib)).is_ok());
            // Only sixteen fits, at its exact free-bytes boundary.
            let sixteen = at(6480 + gib, 100_000);
            for refused in &sixteen[..4] {
                assert!(tables_fit(refused).is_err());
            }
            assert_eq!(first(&sixteen).unwrap().0, 4);
            // No count fits: the refusal figures are those of the count with
            // the smallest need, here also the last count's.
            let none = at(6479 + gib, 100_000);
            assert_eq!(
                first(&none).unwrap_err(),
                (
                    4,
                    TablesRefusalFigures {
                        bytes: 6480,
                        beside_bytes: 0,
                        left: 100_000 - 648,
                        max_hits: 100,
                        free: 6479 + gib,
                    }
                )
            );
            // A larger-need count after the smallest does not take its place.
            let mut rising = none.clone();
            rising.push(case(None, 1, 100_000, 6479 + gib));
            assert_eq!(first(&rising).unwrap_err().0, 4);
            // Hits left exactly at `--max-hits` fit; one fewer does not.
            assert_eq!(
                tables_fit(&case(None, 1, 3324, 1 << 40)).unwrap(),
                TablesFit {
                    bytes: 32240,
                    beside_bytes: 0,
                    left: 100,
                }
            );
            assert_eq!(
                tables_fit(&case(None, 1, 3323, 1 << 40)).unwrap_err(),
                TablesRefusalFigures {
                    bytes: 32240,
                    beside_bytes: 0,
                    left: 99,
                    max_hits: 100,
                    free: 1 << 40,
                }
            );
            // Without hits held beside the tables, the hits-left boundary
            // does not refuse.
            let mut no_hits = case(None, 1, 0, 1 << 40);
            no_hits.hits_held = false;
            assert!(tables_fit(&no_hits).is_ok());
            // With beside bytes F, the free boundary is tables + F + 1 GiB
            // and the hits left are computed from tables + F.
            let mut with_beside = case(None, 1, 100_000, 32240 + 1000 + gib);
            with_beside.beside_bytes = 1000;
            assert_eq!(
                tables_fit(&with_beside).unwrap(),
                TablesFit {
                    bytes: 32240,
                    beside_bytes: 1000,
                    left: 100_000 - 3324,
                }
            );
            let mut short = with_beside;
            short.free -= 1;
            assert!(tables_fit(&short).is_err());
            let mut hits_edge = case(None, 1, 3424, 1 << 40);
            hits_edge.beside_bytes = 1000;
            assert_eq!(tables_fit(&hits_edge).unwrap().left, 100);
            hits_edge.hit_capacity -= 1;
            assert_eq!(
                tables_fit(&hits_edge).unwrap_err(),
                TablesRefusalFigures {
                    bytes: 32240,
                    beside_bytes: 1000,
                    left: 99,
                    max_hits: 100,
                    free: 1 << 40,
                }
            );
        }

        /// The generator is called only until the first fitting case: once
        /// when it fits, three times when only the third case fits.
        #[test]
        fn first_tables_fit_stops_evaluating_at_the_first_fit() {
            use std::cell::Cell;
            let case = |free: u64| TablesCase {
                positions: 1000,
                plane_words: 10,
                entry_bytes: 32,
                largest_window: None,
                windows: 1,
                list_ends: 10,
                hit_capacity: 100_000,
                bytes_per_hit: 10,
                max_hits: 100,
                free,
                hits_held: true,
                beside_bytes: 0,
            };
            let counted = |cases: Vec<TablesCase>| {
                let calls = Cell::new(0usize);
                let mut it = cases.into_iter();
                let result = first_tables_fit(|| {
                    calls.set(calls.get() + 1);
                    it.next()
                });
                (calls.get(), result)
            };
            let (calls, result) = counted(vec![case(1 << 40), case(0), case(0)]);
            assert_eq!(calls, 1);
            assert_eq!(result.unwrap().0, 0);
            let (calls, result) = counted(vec![case(0), case(0), case(1 << 40)]);
            assert_eq!(calls, 3);
            assert_eq!(result.unwrap().0, 2);
        }

        #[test]
        fn windows_cut_whole_lists_of_about_equal_entries() {
            // By hand: four lists of four in three windows, and a window of one list cut out
            // behind the one cut of two windows.
            assert_eq!(window_cuts(&[4, 8, 12, 16], 3, None), [0, 2, 3, 4]);
            // Lists of 2, 3, 3, 2 give windows of 5, 3, 2 entries, and lists of
            // 4, 4, 4, 4, 1, 4, 4, 4, 1 give windows of 12, 9, 9 entries.
            assert_eq!(window_cuts(&[2, 5, 8, 10], 3, None), [0, 2, 3, 4]);
            assert_eq!(
                window_cuts(&[4, 8, 12, 16, 17, 21, 25, 29, 30], 3, None),
                [0, 3, 6, 9]
            );
            let ends = [0, 3, 3, 5, 10, 10, 11];
            assert_eq!(window_cuts(&ends, 2, None), [0, 4, 7]);
            assert_eq!(window_cuts(&ends, 2, Some(1)), [0, 4, 5, 7]);
            assert_eq!(window_cuts(&ends, 2, Some(2)), [0, 4, 7]);
            for ends in tables() {
                let words = ends.len();
                let before = |k: usize| if k == 0 { 0 } else { u64::from(ends[k - 1]) };
                let n = before(words);
                let longest = (0..words).map(|k| before(k + 1) - before(k)).max().unwrap();
                let with_entries = (0..words).filter(|&k| before(k + 1) > before(k)).count();
                for windows in [1u32, 2, 3, 4, 7, 64, 1000] {
                    for tiny in [None, Some(1), Some(3)] {
                        let cuts = window_cuts(&ends, windows, tiny);
                        let at = format!("{ends:?} in {windows} windows, {tiny:?}");
                        // Every word is in exactly one window: they follow each other from
                        // the first word to the last, none of them empty of words.
                        assert_eq!((cuts[0], cuts[cuts.len() - 1]), (0, words), "{at}");
                        assert!(cuts.windows(2).all(|c| c[0] < c[1]), "{at}");
                        let sizes: Vec<u64> = cuts
                            .windows(2)
                            .map(|c| before(c[1]) - before(c[0]))
                            .collect();
                        assert_eq!(sizes.iter().sum::<u64>(), n, "{at}");
                        if n == 0 {
                            assert_eq!(cuts, [0, words], "{at}");
                            continue;
                        }
                        // Each has entries, so there are never more than lists with entries.
                        assert!(sizes.iter().all(|&s| s > 0), "{at}");
                        assert!(sizes.len() <= with_entries, "{at}");
                        let most = if tiny.is_some() {
                            2 * windows - 1
                        } else {
                            windows
                        };
                        assert!(sizes.len() <= most as usize, "{at}");
                        if tiny.is_none() {
                            assert_balanced(&ends, windows, &sizes, &at);
                            // No window is further from an equal share than the longest
                            // list.
                            let w = u64::from(windows);
                            for &s in &sizes {
                                assert!((w * s).abs_diff(n) <= w * longest, "{at}: {sizes:?}");
                            }
                        }
                    }
                }
                // One window is the whole table.
                assert_eq!(window_cuts(&ends, 1, None), [0, words]);
                assert_eq!(window_cuts(&ends, 0, None), [0, words]);
            }
        }

        /// As many windows as asked for, or as lists with entries if fewer, and no
        /// two further apart than the longest list.
        fn assert_balanced(ends: &[u32], windows: u32, sizes: &[u64], at: &str) {
            let before = |k: usize| if k == 0 { 0 } else { u64::from(ends[k - 1]) };
            let lens = (0..ends.len()).map(|k| before(k + 1) - before(k));
            let with_entries = lens.clone().filter(|&len| len > 0).count();
            let longest = lens.max().unwrap_or(0);
            assert_eq!(
                sizes.len(),
                with_entries.min(windows.max(1) as usize),
                "{at}"
            );
            let (small, large) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
            assert!(large - small <= longest, "{at}: {sizes:?}");
        }

        #[test]
        fn windows_are_within_the_longest_list_of_each_other() {
            let ends = |lens: &[u32]| -> Vec<u32> {
                lens.iter()
                    .scan(0, |end, &n| {
                        *end += n;
                        Some(*end)
                    })
                    .collect()
            };
            let check = |lens: &[u32], windows: u32| {
                let ends = ends(lens);
                let cuts = window_cuts(&ends, windows, None);
                let before = |k: usize| if k == 0 { 0 } else { u64::from(ends[k - 1]) };
                let at = format!("{lens:?} in {windows} windows");
                assert_eq!((cuts[0], cuts[cuts.len() - 1]), (0, lens.len()), "{at}");
                assert!(cuts.windows(2).all(|c| c[0] < c[1]), "{at}");
                let sizes: Vec<u64> = cuts
                    .windows(2)
                    .map(|c| before(c[1]) - before(c[0]))
                    .collect();
                if before(lens.len()) > 0 {
                    assert!(sizes.iter().all(|&s| s > 0), "{at}");
                    assert_balanced(&ends, windows, &sizes, &at);
                }
            };
            // Every table of up to six lists of 0 to 3 entries, for one to five windows.
            for len in 1..=6u32 {
                for code in 0..4u32.pow(len) {
                    let lens: Vec<u32> = (0..len).map(|i| code / 4u32.pow(i) % 4).collect();
                    for windows in 1..=5 {
                        check(&lens, windows);
                    }
                }
            }
            // Random tables with empty lists and a few long ones.
            let mut x = 0x9E37_79B9_7F4A_7C15u64;
            let mut random = |below: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % below) as u32
            };
            for _ in 0..300 {
                let len = 1 + random(400) as usize;
                let long = [1, 3, 50, 1_000][random(4) as usize];
                let lens: Vec<u32> = (0..len)
                    .map(|_| match random(4) {
                        0 | 1 => 0,
                        2 => 1 + random(4),
                        _ => 1 + random(long),
                    })
                    .collect();
                for windows in [2, 3, 4, 7, 16, 64] {
                    check(&lens, windows);
                }
            }
        }

        #[test]
        #[allow(clippy::needless_range_loop)]
        fn a_window_holds_its_own_lists_and_no_other() {
            for ends in tables() {
                let words = ends.len();
                let len = |e: &[u32], k: usize| e[k] - if k == 0 { 0 } else { e[k - 1] };
                for (windows, tiny) in [(2, None), (3, None), (5, Some(2)), (64, Some(1))] {
                    let cuts = window_cuts(&ends, windows, tiny);
                    let mut holders = vec![0u32; words];
                    for c in cuts.windows(2) {
                        let (from, to) = (c[0], c[1]);
                        let local = window_ends(&ends, from, to);
                        let at = format!("{ends:?}, words {from}..{to}");
                        assert_eq!(local.len(), words, "{at}");
                        // Right at both edges: nothing before the first word, the window's
                        // entries from its last word on.
                        let first = if from == 0 { 0 } else { ends[from - 1] };
                        if from > 0 {
                            assert_eq!(local[from - 1], 0, "{at}");
                        }
                        assert_eq!(local[from], len(&ends, from), "{at}");
                        assert_eq!(local[to - 1], ends[to - 1] - first, "{at}");
                        assert!(local[to - 1..].iter().all(|&e| e == local[to - 1]), "{at}");
                        for k in 0..words {
                            let want = if (from..to).contains(&k) {
                                len(&ends, k)
                            } else {
                                0
                            };
                            assert_eq!(len(&local, k), want, "{at}, word {k}");
                            holders[k] += u32::from(len(&local, k) > 0);
                        }
                    }
                    // Every list with entries is in one window.
                    for k in 0..words {
                        assert_eq!(holders[k], u32::from(len(&ends, k) > 0), "{ends:?}, {k}");
                    }
                }
                // A window of all words is the whole table.
                assert_eq!(window_ends(&ends, 0, words), ends);
            }
        }
    }
}

pub(in crate::gpu) use host::Context;
pub use host::free_positions;
