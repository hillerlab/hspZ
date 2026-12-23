// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! The lossless join's test: a proof, from bases stored beside both
//! seed positions, that a seed hit cannot pass the score gate.
//!
//! EXACT: a hit is dropped only if its exact score is below the threshold, so
//! the output stays what it is, and a run that ends its chunks where a run
//! without the join ends them may use it. What the test cannot decide goes
//! to the score gate.
//!
//! # What is stored
//!
//! 128 bases per entry in four words, each two bit planes of 32 bases as
//! described in `gpu::context`: the near and the far word of that module, and
//! the 32 bases next to them on either side. With the seed's care bases, which
//! the k-mer gives, a hit's 16 + 32 + `left` bases on the left and 16 + 32 +
//! `right` on the right are known (60 and 61 for the default seed).
//!
//! # The bound
//!
//! It is the gate's own (`gpu::sieve`) over coarser blocks. Every pair of bases
//! gets a class score no smaller than its own: match `um`, transition `uti` or
//! transversion `utv`. For a side cut into blocks, with `F_j` the class scores'
//! sum up to the end of block `j` and `m_j` the bases that differ in it,
//!
//! * no prefix that ends inside block `j` scores more than `F_{j-1}` plus `um`
//!   for every base of the block that does not differ: the matches first;
//! * the exact walk starts with the maximum 0, so it has ended by the end of the
//!   last block if `-F_last > xdrop`.
//!
//! A hit is dropped if both sides have ended and the two sides' best prefixes
//! together stay below the threshold. Blocks of one popcount per plane make
//! this 14 population counts per hit.
//!
//! The left side begins with the seed. Its care bases are the k-mer's, all
//! matches or all but one, which is then a transition: their exact score is
//! known for a whole list of hits at once ([`care_score`]). That the walk has
//! ended is asked from the seed's outer end on: the exact sum there is at most
//! the running maximum.
//!
//! The planes hold a sequence's own bases where it is soft-masked, and a fill
//! outside `ACGT`. [`classes`] takes the scores of all such pairs into every
//! class maximum, so they are bounded like the rest; that the exact walk ends
//! at them only makes the bound looser. Where a hit can hold but a few symbols
//! other than `N`, which score more than a transversion, the limits make up for
//! them instead ([`Scores::limits`]).
//!
//! # A second step
//!
//! What the first step leaves is asked once more, from the same bases
//! ([`still_undecided`]), before its place in both sequences is written out and
//! read again at random. The classes are finer, as a match of A or T gains less
//! than others and a transversion between A and T or C and G costs more: a third
//! count has both, which no base can be at once, and they count alike
//! (`Rule::weaker`). So are the blocks; and the walk may end at any
//! block's end: with `T` the sums of the class scores, the exact walk has ended
//! by the end of block `j` if for a block end `i` before it `T_i - T_j > xdrop`,
//! since no pair's class score is below its own and the exact sum therefore
//! falls at least as far. What lies behind the end cannot be a best prefix.

use super::context::{FAR, PAD, funnel, sides};

/// 16 bytes of an entry's context: two words of 32 bases. Aligned so that a
/// lane loads them in one piece.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, cuda_core::DeviceCopy)]
pub struct Pair {
    pub a: u64,
    pub b: u64,
}

const _: () = assert!(size_of::<Pair>() == 16 && align_of::<Pair>() == 16);

impl Pair {
    #[inline(always)]
    pub fn xor(self, o: Self) -> Self {
        Self {
            a: self.a ^ o.a,
            b: self.b ^ o.b,
        }
    }
}

/// The 32 bases from base `start` of the planes on, padding included.
///
/// # Safety
/// The groups of `start` and `start + 31` must be inside `planes`.
#[inline(always)]
unsafe fn window(planes: *const u64, start: u32) -> u64 {
    let g = (start >> 5) as usize;
    let o = start & 31;
    // SAFETY: the caller's contract; the second group is the next one, and the
    // planes are padded behind the last base that is asked for.
    let (a, b) = unsafe { (*planes.add(g), *planes.add(g + 1)) };
    let hi = funnel(a as u32, b as u32, o);
    let lo = funnel((a >> 32) as u32, (b >> 32) as u32, o);
    (hi as u64) | ((lo as u64) << 32)
}

/// The 32 bases on the left of the far word and the 32 on its right, for the
/// seed window that starts at base `pos`.
///
/// # Safety
/// As [`super::context::words`].
#[inline(always)]
pub unsafe fn outer(planes: *const u64, pos: u32, free: u32, size: u32) -> Pair {
    let (left, right) = sides(free);
    let at = pos + 32 * PAD;
    // SAFETY: the windows start at most 64 bases before `pos` and end at most
    // 96 behind it, inside the padding of `4 * 32` bases on either side.
    unsafe {
        Pair {
            a: window(planes, at - left - FAR - 32),
            b: window(planes, at + size + right + FAR),
        }
    }
}

/// What the test needs beside the two entries, the same for all hits of a run.
/// The kernel of two steps takes it by value.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    /// Score of a match, what a mismatch costs against it, and what a
    /// transversion costs on top: `um`, `um - uti` and `uti - utv`.
    pub um: i32,
    pub mismatch: i32,
    pub transversion: i32,
    /// What a match of A or T, and a transversion between bases whose codes
    /// differ in both bits, score less than the others at least
    /// ([`still_undecided`]).
    pub weaker: i32,
    /// Bits of the near word left of the seed and right of it; the others are
    /// the seed's free bases.
    pub left: u32,
    pub right: u32,
    /// The score of either of them if all its bases match.
    pub left_all: i32,
    pub right_all: i32,
    /// The same without the [`SECOND`] bases farthest from the seed; 0 where
    /// there are no others.
    pub left_first: i32,
    pub right_first: i32,
}

impl Rule {
    /// For [`undecided`] alone, which counts the near word's fields itself.
    #[inline(always)]
    pub fn counting(free: u32, um: i32, mismatch: i32, transversion: i32) -> Self {
        let (left, right) = sides(free);
        Self {
            um,
            mismatch,
            transversion,
            weaker: 0,
            left: (1 << left) - 1,
            right: ((1 << right) - 1) << left,
            left_all: 0,
            right_all: 0,
            left_first: 0,
            right_first: 0,
        }
    }

    pub fn new(free: u32, um: i32, mismatch: i32, transversion: i32, weaker: i32) -> Self {
        let (left, right) = sides(free);
        let first = |n: u32| n.saturating_sub(SECOND) as i32;
        Self {
            weaker,
            left_all: left as i32 * um,
            right_all: right as i32 * um,
            left_first: first(left) * um,
            right_first: first(right) * um,
            ..Self::counting(free, um, mismatch, transversion)
        }
    }
}

/// What the test knows of a hit before it sees the stored bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Upper bound of the best prefix within the seed if every free base
    /// matches, and of the seed's whole score then.
    pub seed_best: i32,
    pub seed_sum: i32,
    /// `-xdrop`: a side whose sum has not fallen below it may go on.
    pub open: i32,
    /// The gate's threshold.
    pub keep: i32,
}

/// The bases of a word that differ (from the XOR of both sides' words), and
/// those that do by a transversion.
#[inline(always)]
fn differ(x: u64) -> (u32, u32) {
    let lo = (x >> 32) as u32;
    (x as u32 | lo, lo)
}

#[inline(always)]
fn max(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

/// Whether a hit may pass the score gate: `inner` and `outer` are the XOR of the
/// two entries' words. `false` is a proof that it does not. With `KNOWN` the
/// near word's fields are not counted again: the rule has what they score.
#[inline(always)]
pub fn undecided<const KNOWN: bool>(inner: Pair, outer: Pair, r: &Rule, l: &Limits) -> bool {
    let (near_m, near_t) = differ(inner.a);
    let (far_m, far_t) = differ(inner.b);
    let (left_m, left_t) = differ(outer.a);
    let (right_m, right_t) = differ(outer.b);
    let count = |w: u32| w.count_ones() as i32;
    let sum = |n: i32, m: i32, t: i32| n * r.um - m * r.mismatch - t * r.transversion;
    let best = |n: i32, m: i32| (n - m) * r.um;
    // What the field's best prefix and its sum are at most.
    let near = |field: u32, all: i32| {
        let counts = || (count(near_m & field), count(near_t & field));
        if KNOWN {
            let (m, t) = counts();
            let cost = m * r.mismatch + t * r.transversion;
            (all - m * r.um, all - cost)
        } else {
            let n = count(field);
            let (m, t) = counts();
            (best(n, m), sum(n, m, t))
        }
    };

    let (mut right_best, mut f) = near(r.right, r.right_all);
    let (m, t) = (count(far_m >> 16), count(far_t >> 16));
    right_best = max(right_best, f + best(16, m));
    f += sum(16, m, t);
    let (m, t) = (count(right_m), count(right_t));
    right_best = max(right_best, f + best(32, m));
    f += sum(32, m, t);
    let right_open = f >= l.open;

    let (mut left_best, mut f) = near(r.left, r.left_all);
    let (m, t) = (count(far_m & 0xFFFF), count(far_t & 0xFFFF));
    left_best = max(left_best, f + best(16, m));
    f += sum(16, m, t);
    let (m, t) = (count(left_m), count(left_t));
    left_best = max(left_best, f + best(32, m));
    f += sum(32, m, t);
    let left_open = f >= l.open;

    let free = !(r.left | r.right);
    let (m, t) = (count(near_m & free), count(near_t & free));
    let left_best = max(
        l.seed_best + best(0, m),
        l.seed_sum + sum(0, m, t) + left_best,
    );
    right_open | left_open | (right_best + left_best >= l.keep)
}

/// The classes of a word's bases: those that differ, those that do by a
/// transversion, and those that score less than their class's others: the
/// matches of A or T, and the pairs of A and T or C and G.
#[derive(Clone, Copy)]
struct Classes(u32, u32, u32);

impl Classes {
    /// From the XOR of both sides' words and the word of one of them.
    #[inline(always)]
    fn of(x: u64, own: u64) -> Self {
        let (m, t) = differ(x);
        // A and T have two equal bits. They, and C and G, differ in both.
        let strong = own as u32 ^ (own >> 32) as u32;
        Self(m, t, !(m | strong) | (x as u32 & t))
    }

    #[inline(always)]
    fn only(&self, of: u32) -> Self {
        Self(self.0 & of, self.1 & of, self.2 & of)
    }

    #[inline(always)]
    fn high(&self) -> Self {
        Self(self.0 >> 16, self.1 >> 16, self.2 >> 16)
    }

    #[inline(always)]
    fn counts(&self) -> (i32, i32, i32) {
        let count = |w: u32| w.count_ones() as i32;
        (count(self.0), count(self.1), count(self.2))
    }
}

/// One side's walk over the class scores, as far as [`still_undecided`] has
/// followed it: the sum, its maximum over the blocks' ends so far, the bound of
/// the best prefix, and whether the exact walk may go on.
struct Walk {
    f: i32,
    top: i32,
    best: i32,
    open: bool,
}

impl Walk {
    const START: Self = Self {
        f: 0,
        top: 0,
        best: 0,
        open: true,
    };

    /// Goes over one block, whose bases score `all` if each is a match of C or
    /// G. How many of the third class are matches is not known: the best prefix
    /// takes every match for one of C or G.
    #[inline(always)]
    fn block(&mut self, all: i32, c: Classes, r: &Rule, l: &Limits) {
        let (m, t, w) = c.counts();
        let inside = self.f + all - m * r.um;
        if self.open & (inside > self.best) {
            self.best = inside;
        }
        self.f = inside - m * (r.mismatch - r.um) - t * r.transversion - w * r.weaker;
        self.open &= self.f - self.top >= l.open;
        self.top = max(self.top, self.f);
    }
}

/// Bases of the near word's fields, those farthest from the seed, that make a
/// block of their own in [`still_undecided`].
const SECOND: u32 = 8;

/// Whether a hit that the first step could not decide may pass the score gate:
/// `inner` and `outer` are the XOR of the two entries' words, `own_inner` and
/// `own_outer` those of one of them. `false` is a proof that it does not. Five
/// blocks a side: the near word's field makes two.
#[inline(always)]
pub fn still_undecided(
    inner: Pair,
    outer: Pair,
    own_inner: Pair,
    own_outer: Pair,
    r: &Rule,
    l: &Limits,
) -> bool {
    let near = Classes::of(inner.a, own_inner.a);
    let far = Classes::of(inner.b, own_inner.b);
    let half = 16 * r.um;

    // From the seed outwards: the low bits of the right side come first, the
    // high bits of the left side.
    let mut right = Walk::START;
    let first = r.right & (r.right >> SECOND);
    right.block(r.right_first, near.only(first), r, l);
    right.block(
        r.right_all - r.right_first,
        near.only(r.right & !first),
        r,
        l,
    );
    right.block(half, far.high(), r, l);
    let word = Classes::of(outer.b, own_outer.b);
    right.block(half, word.only(0xFFFF), r, l);
    right.block(half, word.high(), r, l);

    let mut left = Walk::START;
    let first = r.left & (r.left << SECOND);
    left.block(r.left_first, near.only(first), r, l);
    left.block(r.left_all - r.left_first, near.only(r.left & !first), r, l);
    left.block(half, far.only(0xFFFF), r, l);
    let word = Classes::of(outer.a, own_outer.a);
    left.block(half, word.high(), r, l);
    left.block(half, word.only(0xFFFF), r, l);

    // The seed's free bases; its care bases are in the limits.
    let (m, t, w) = near.only(!(r.left | r.right)).counts();
    let left_best = max(
        l.seed_best - m * r.um,
        l.seed_sum - m * r.mismatch - t * r.transversion - w * r.weaker + left.best,
    );
    right.open | left.open | (right.best + left_best >= l.keep)
}

/// The score of a hit's care bases without the one that is a transition, if any:
/// `word` is the k-mer, `flip` what its seed has changed in it (0, or the high
/// bit of one digit), `size` its length. `weak` and `strong` are the scores of
/// an A or T, and of a C or G, against itself.
#[inline(always)]
pub fn care_score(word: u32, flip: u32, size: u32, weak: i32, strong: i32) -> i32 {
    // A digit's bits differ for C (01) and G (10) alone.
    let low = 0x5555_5555u32 >> (32 - 2 * size);
    let one = flip >> 1;
    let s = ((word ^ (word >> 1)) & low & !one).count_ones() as i32;
    let n = size as i32 - (one != 0) as i32;
    strong * s + weak * (n - s)
}

#[cfg(all(test, feature = "join-matrix"))]
pub(in crate::gpu) use host::tests::{Hit, property};
pub use host::{
    STRETCH_PIECE, Scores, classes, ends_by_byte, ends_walk, in_range_thresholds,
    longest_stretch_of, merge_cannot_wrap, other_symbols, query_ends_by_byte, span,
};

mod host {
    use super::super::context::{FAR, sides};
    use crate::sequence::{A_NT, C_NT, E_NT, G_NT, NUC, T_NT, X_NT, complement_byte, encode};
    use std::collections::VecDeque;

    /// Scores of the bound for a scoring matrix and the symbols that occur.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Scores {
        /// Upper bounds of a match, a transition and a transversion.
        pub um: i32,
        pub uti: i32,
        pub utv: i32,
        /// Upper bound of a match that the planes show as A or T.
        pub um_at: i32,
        /// Upper bound of a transversion that they show as one between A and T or
        /// C and G.
        pub utv_both: i32,
        /// An A or T, and a C or G, against itself: the k-mers hold no other
        /// symbol.
        pub weak: i32,
        pub strong: i32,
        /// What a hit's symbols other than `ACGT` and `N` score on top of their
        /// classes, all together, if the maxima are without them.
        pub margin: i32,
    }

    /// The largest margin that is taken rather than such symbols' scores in the
    /// maxima, where every transversion would gain by them.
    const MOST_MARGIN: i64 = 400;

    impl Scores {
        /// `Rule::weaker`: one weight for either of the two, so the smaller one.
        pub fn weaker(&self) -> i32 {
            (self.um - self.um_at).min(self.utv - self.utv_both)
        }

        /// `Limits::open` and `Limits::keep` for the gate's X-drop and threshold.
        ///
        /// No sum of a hit's class scores, over any of its bases, is more than
        /// the margin below the exact one. So a side has ended if it has fallen
        /// that much more, and a hit stays below the threshold if its bound is
        /// that much lower.
        pub fn limits(&self, xdrop: i32, keep: i32) -> Option<(i32, i32)> {
            Some((
                xdrop.checked_add(self.margin)?.checked_neg()?,
                keep.checked_sub(self.margin)?,
            ))
        }
    }

    /// The bases of either sequence that the tests of a hit look at, in a row.
    pub fn span(free: u32, size: u32) -> usize {
        let (left, right) = sides(free);
        (left + size + right + 2 * (FAR + 32)) as usize
    }

    /// How many symbols other than `ACGT`, soft-masked or not, `N` and the
    /// separator there are in any `span` bases in a row at most.
    pub fn other_symbols(seq: &[u8], span: usize, threads: usize) -> u32 {
        let all: Vec<u8> = (0..=255).collect();
        let table: Vec<bool> = encode(&all).iter().map(|&c| c == X_NT).collect();
        let part = seq.len().div_ceil(threads.max(1)).max(1);
        // A part and the bases before it that share a span with its first one.
        let most = |from: usize| {
            let seq = &seq[from.saturating_sub(span - 1)..(from + part).min(seq.len())];
            let (mut near, mut most) = (VecDeque::new(), 0);
            for (at, _) in seq
                .iter()
                .enumerate()
                .filter(|&(_, &c)| table[usize::from(c)])
            {
                while near.front().is_some_and(|&first| at - first >= span) {
                    near.pop_front();
                }
                near.push_back(at);
                most = most.max(near.len());
            }
            most as u32
        };
        if part >= seq.len() {
            return most(0);
        }
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..seq.len())
                .step_by(part)
                .map(|from| {
                    let most = &most;
                    s.spawn(move || most(from))
                })
                .collect();
            let each = parts.into_iter().map(|p| p.join().expect("a scan"));
            each.max().unwrap_or(0)
        })
    }

    /// The bound's scores, or why there are none, if a hit's [`span`] holds at
    /// most `ref_x` and `qry_x` symbols other than `ACGT` and `N`
    /// ([`other_symbols`]).
    ///
    /// The planes show such a symbol as a base, so a pair with one gets the score
    /// of any class. It scores -100, and a transversion less. If there can be but
    /// a few, the maxima leave them out, and the limits have a margin: for each
    /// of them what it scores more than the lowest class.
    pub fn classes(sub_mat: &[i32], ref_x: u32, qry_x: u32) -> Result<Scores, String> {
        let score = |r: u8, q: u8| sub_mat[usize::from(r) * NUC + usize::from(q)];
        let best = (A_NT..=E_NT)
            .flat_map(|c| {
                let there = c != X_NT;
                [
                    (ref_x > 0 && (there || qry_x > 0)).then(|| score(X_NT, c)),
                    (qry_x > 0 && (there || ref_x > 0)).then(|| score(c, X_NT)),
                ]
            })
            .flatten()
            .max();
        if let (Some(best @ ..=0), Ok(s)) = (best, maxima(sub_mat, false, false)) {
            let lowest = (s.um - s.weaker()).min(s.uti).min(s.utv - s.weaker());
            let each = (i64::from(best) - i64::from(lowest)).max(0);
            let margin = each * (i64::from(ref_x) + i64::from(qry_x));
            if margin <= MOST_MARGIN {
                let margin = margin as i32;
                return Ok(Scores { margin, ..s });
            }
        }
        maxima(sub_mat, ref_x > 0, qry_x > 0)
    }

    /// The bound's scores without a margin.
    ///
    /// The planes hold a soft-masked base as itself and any other symbol as a
    /// fill, so a pair with a symbol outside `ACGT` may fall into any class:
    /// its score goes into all three maxima.
    ///
    /// No match may score less than nothing: `Limits::seed_best` takes all care
    /// bases at once for every prefix of the seed, and a shorter one would then
    /// score more.
    fn maxima(sub_mat: &[i32], ref_has_x: bool, qry_has_x: bool) -> Result<Scores, String> {
        let score = |r: u8, q: u8| sub_mat[usize::from(r) * NUC + usize::from(q)];
        let (mut um, mut uti, mut utv) = (i32::MIN, i32::MIN, i32::MIN);
        let (mut um_at, mut utv_both) = (i32::MIN, i32::MIN);
        for r in A_NT..=E_NT {
            for q in A_NT..=E_NT {
                if (r == X_NT && !ref_has_x) || (q == X_NT && !qry_has_x) {
                    continue;
                }
                let s = score(r, q);
                let inside = r <= T_NT && q <= T_NT;
                if !inside || r == q {
                    um = um.max(s);
                }
                if !inside || (r == q && (r == A_NT || r == T_NT)) {
                    um_at = um_at.max(s);
                }
                if !inside || r ^ q == 2 {
                    uti = uti.max(s);
                }
                if !inside || (r ^ q) & 1 != 0 {
                    utv = utv.max(s);
                }
                if !inside || r ^ q == 3 {
                    utv_both = utv_both.max(s);
                }
            }
        }
        let (weak, strong) = (
            score(A_NT, A_NT).max(score(T_NT, T_NT)),
            score(C_NT, C_NT).max(score(G_NT, G_NT)),
        );
        // 140 bases of such scores stay far from the ends of 32 bits.
        let small = |s: i32| (-(1 << 20)..=1 << 20).contains(&s);
        let least = (A_NT..=T_NT)
            .map(|c| score(c, c))
            .min()
            .expect("four bases");
        if least < 0 || uti > 0 || utv > 0 || ![um, uti, utv, weak, strong].into_iter().all(small) {
            return Err(format!(
                "the lossless join has no bound for class scores of match {least} to {um}, transition {uti}, transversion {utv}"
            ));
        }
        Ok(Scores {
            um,
            uti,
            utv,
            um_at,
            utv_both,
            weak,
            strong,
            margin: 0,
        })
    }

    /// Which symbol classes end an ungapped extension, for the reference role
    /// and for the query role: a symbol ends an extension
    /// when every score it can take is below `-xdrop` — every score in its
    /// row (reference role) or column (query role) over all `NUC` symbols of
    /// the other side. `i64` throughout, so `-xdrop` cannot overflow.
    ///
    /// For the query role a base `A`, `C`, `G` or `T` counts as ending only
    /// if its complement does too: the minus strand walks the complement, so
    /// a query symbol breaks a stretch on both strands only when both it and
    /// its complement break one. This class rule is kept as it is; it is
    /// redundant once the query is scanned by raw byte
    /// ([`query_ends_by_byte`]), because a raw byte need not keep its class
    /// under the complement: a `U` of class `X` becomes an `A`, and a byte
    /// outside the complement table becomes an `N`.
    pub fn ends_walk(sub_mat: &[i32], xdrop: i32) -> ([bool; NUC], [bool; NUC]) {
        let limit = -i64::from(xdrop);
        let score = |r: usize, q: usize| i64::from(sub_mat[r * NUC + q]);
        let mut reference = [false; NUC];
        let mut query = [false; NUC];
        for s in 0..NUC {
            reference[s] = (0..NUC).all(|q| score(s, q) < limit);
            query[s] = (0..NUC).all(|r| score(r, s) < limit);
        }
        let by_column = query;
        for &(a, b) in &[(A_NT, T_NT), (C_NT, G_NT)] {
            let both = by_column[usize::from(a)] && by_column[usize::from(b)];
            query[usize::from(a)] = both;
            query[usize::from(b)] = both;
        }
        (reference, query)
    }

    /// One piece's part in a longest-stretch scan: its prefix
    /// run, suffix run, best run inside and whether the whole piece is one
    /// run. The table is indexed by the same unit the scan walks: symbol
    /// classes (`0..NUC`) for `longest_stretch`, raw bytes (`0..256`) for
    /// [`longest_stretch_of`]; either indexing is `ends[usize::from(s)]`.
    #[derive(Clone, Copy)]
    struct StretchPart {
        prefix: u64,
        suffix: u64,
        best: u64,
        whole: bool,
    }

    fn stretch_part<const N: usize>(symbols: &[u8], ends: &[bool; N]) -> StretchPart {
        let (mut prefix, mut best, mut run) = (0u64, 0u64, 0u64);
        let mut still_prefix = true;
        for &s in symbols {
            if ends[usize::from(s)] {
                still_prefix = false;
                run = 0;
            } else {
                run += 1;
                best = best.max(run);
                if still_prefix {
                    prefix += 1;
                }
            }
        }
        // The run still standing at the end is the suffix run.
        StretchPart {
            prefix,
            suffix: run,
            best,
            whole: prefix == symbols.len() as u64,
        }
    }

    /// Join one record's parts in order: the suffix of what came before plus
    /// the prefix of what follows, across each cut.
    fn stretch_join(parts: impl IntoIterator<Item = StretchPart>) -> u64 {
        let (mut best, mut trailing) = (0u64, 0u64);
        for p in parts {
            best = best.max(p.best).max(trailing + p.prefix);
            if p.whole {
                trailing += p.prefix;
            } else {
                trailing = p.suffix;
            }
        }
        best
    }

    /// `ends` by raw byte: for every byte value `b`,
    /// `ends[class of b]`, the class taken from the crate's own [`encode`]
    /// on the one-byte slice. Scanning raw records through this table needs
    /// no encoded copy of the input.
    pub fn ends_by_byte(ends: &[bool; NUC]) -> [bool; 256] {
        let mut by_byte = [false; 256];
        for (byte, slot) in by_byte.iter_mut().enumerate() {
            *slot = ends[usize::from(encode(&[byte as u8])[0])];
        }
        by_byte
    }

    /// `ends` by raw query byte: for every byte value `b`,
    /// `ends[class of b] && ends[class of complement(b)]`, the classes
    /// taken from the crate's own [`encode`] on the one-byte slices and
    /// the complement from [`complement_byte`] (the expression
    /// `reverse_complement` applies to one byte). A raw query byte ends
    /// an extension on both strands only when both its forward class
    /// and its reverse-complement class end one; a byte such as `U`,
    /// whose complement `A` is in another class, is therefore not an
    /// end merely because its own class is. For the query only: the
    /// reference is never complemented and keeps [`ends_by_byte`].
    pub fn query_ends_by_byte(ends: &[bool; NUC]) -> [bool; 256] {
        let mut by_byte = [false; 256];
        for (byte, slot) in by_byte.iter_mut().enumerate() {
            let byte = byte as u8;
            *slot = ends[usize::from(encode(&[byte])[0])]
                && ends[usize::from(encode(&[complement_byte(byte)])[0])];
        }
        by_byte
    }

    /// The piece size [`longest_stretch_of`] is called with in production:
    /// 4 MiB, large enough that the piece list and the spawned
    /// scan's bookkeeping stay negligible against the bytes scanned.
    pub const STRETCH_PIECE: usize = 4 << 20;

    /// The longest run of consecutive symbols that do not end an extension
    /// (`!ends[symbol]`, `symbols` in the crate's symbol classes `0..NUC` as
    /// [`encode`] makes them), with `threads` host threads
    ///
    /// Cut into parts, each giving its prefix run, suffix run, best run
    /// inside and whether the whole part is one run; joining those across a
    /// cut (suffix of what came before plus prefix of what follows) makes the
    /// result independent of `threads`.
    #[cfg(test)]
    pub fn longest_stretch(symbols: &[u8], ends: &[bool; NUC], threads: usize) -> u64 {
        if symbols.is_empty() {
            return 0;
        }
        let threads = threads.max(1);
        if threads == 1 {
            return stretch_part(symbols, ends).best;
        }
        let chunk = symbols.len().div_ceil(threads.min(symbols.len()));
        let parts: Vec<StretchPart> = std::thread::scope(|scope| {
            let handles: Vec<_> = symbols
                .chunks(chunk)
                .map(|c| scope.spawn(move || stretch_part(c, ends)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a stretch scan"))
                .collect()
        });
        stretch_join(parts)
    }

    /// The longest run of consecutive bytes that do not end an extension
    /// (`!ends[byte]`, `ends` as [`ends_by_byte`] makes it) inside any one
    /// record: a record's end is an end, so runs are never
    /// joined across records. Every record is cut into pieces of at most
    /// `piece` bytes (`piece.max(1)`) as one flat list; at most
    /// `threads.max(1)`, and at most as many as there are pieces, scoped
    /// workers take the next piece through one shared atomic counter
    /// and compute that piece's part ([`stretch_part`]); the parts of each
    /// record are then joined in order exactly as `longest_stretch` joins
    /// them, and the largest over the records taken. The result does not
    /// depend on `threads` or `piece`. No allocation is proportional to the
    /// input bytes: only the piece list and the parts. With one thread or
    /// one piece in all, no thread is spawned.
    pub fn longest_stretch_of(
        records: &[&[u8]],
        ends: &[bool; 256],
        threads: usize,
        piece: usize,
    ) -> u64 {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let piece = piece.max(1);
        let threads = threads.max(1);
        // One flat list of (record, start, end), in record order.
        let mut pieces: Vec<(usize, usize, usize)> = Vec::new();
        for (record, bytes) in records.iter().enumerate() {
            let mut start = 0usize;
            while start < bytes.len() {
                let end = start.saturating_add(piece).min(bytes.len());
                pieces.push((record, start, end));
                start = end;
            }
        }
        if pieces.is_empty() {
            return 0;
        }
        let threads = threads.min(pieces.len());
        let mut parts: Vec<Option<StretchPart>> = vec![None; pieces.len()];
        if threads == 1 || pieces.len() == 1 {
            for (slot, &(record, start, end)) in parts.iter_mut().zip(&pieces) {
                *slot = Some(stretch_part(&records[record][start..end], ends));
            }
        } else {
            let counter = AtomicUsize::new(0);
            let collected: Vec<Vec<(usize, StretchPart)>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads);
                for _ in 0..threads {
                    handles.push(scope.spawn(|| {
                        let mut mine = Vec::new();
                        loop {
                            let at = counter.fetch_add(1, Ordering::Relaxed);
                            let Some(&(record, start, end)) = pieces.get(at) else {
                                break;
                            };
                            mine.push((at, stretch_part(&records[record][start..end], ends)));
                        }
                        mine
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a stretch scan"))
                    .collect()
            });
            for mine in collected {
                for (at, part) in mine {
                    parts[at] = Some(part);
                }
            }
        }
        // Join each record's parts in order (they are already in order:
        // pieces were listed record by record), never across a record end.
        let mut longest = 0u64;
        let mut lo = 0usize;
        while lo < pieces.len() {
            let record = pieces[lo].0;
            let mut hi = lo + 1;
            while hi < pieces.len() && pieces[hi].0 == record {
                hi += 1;
            }
            longest = longest.max(stretch_join(
                parts[lo..hi]
                    .iter()
                    .map(|slot| slot.expect("every piece was scanned")),
            ));
            lo = hi;
        }
        longest
    }

    /// Whether merged blocks cannot let an extension's sum wrap upward from
    /// the largest score: no positive largest score, or
    /// the largest score times the shorter of the two longest stretches
    /// (computed in `i128`, so it cannot overflow) stays within `i32::MAX`.
    pub fn merge_cannot_wrap(
        largest_score: i32,
        reference_stretch: u64,
        query_stretch: u64,
    ) -> bool {
        largest_score <= 0
            || i128::from(largest_score) * i128::from(reference_stretch.min(query_stretch))
                <= i128::from(i32::MAX)
    }

    /// Whether the exact (wrapping 32-bit) walk's sums cannot first wrap downward
    /// for this scoring, X-drop and threshold: the X-drop
    /// within `0..=(1 << 20)`, every score of a pair that can occur (the same
    /// presence rule as [`maxima`]) within `-(1 << 30)..=(1 << 20)`, and the
    /// threshold within `0..=(1 << 30)`. Inside these ranges a side's
    /// first wrap cannot be downward; a downward wrap after an upward one
    /// is possible, and excluding the upward wrap is what the merged-block
    /// decision ([`merge_cannot_wrap`]) covers. The X-drop goes first, as in
    /// the ordinary sieve's `classes`: a huge X-drop also puts the
    /// separator's score (-10 times it) out of range, and it is the X-drop
    /// that is named then. The first value outside in this order
    /// is named.
    #[cfg(test)]
    pub fn in_range(
        sub_mat: &[i32],
        ref_has_x: bool,
        qry_has_x: bool,
        xdrop: i32,
        threshold: i32,
    ) -> Result<(), String> {
        in_range_thresholds(sub_mat, ref_has_x, qry_has_x, xdrop, threshold, threshold)
    }

    /// `in_range` for a threshold `threshold` that is the converted value
    /// the engine compares with, where `given` is the value the user gave:
    /// the refusal names `threshold`, and the given value too when the two
    /// differ (`the threshold N (given as M)`).
    pub fn in_range_thresholds(
        sub_mat: &[i32],
        ref_has_x: bool,
        qry_has_x: bool,
        xdrop: i32,
        threshold: i32,
        given: i32,
    ) -> Result<(), String> {
        if !(0..=(1 << 20)).contains(&xdrop) {
            return Err(format!(
                "the lossless join is exact only while the exact walk's 32-bit sums cannot first wrap downward: the X-drop {xdrop} is outside 0..=1048576"
            ));
        }
        for r in A_NT..=E_NT {
            for q in A_NT..=E_NT {
                if (r == X_NT && !ref_has_x) || (q == X_NT && !qry_has_x) {
                    continue;
                }
                let s = sub_mat[usize::from(r) * NUC + usize::from(q)];
                if !(-(1 << 30)..=(1 << 20)).contains(&s) {
                    return Err(format!(
                        "the lossless join is exact only while the exact walk's 32-bit sums cannot first wrap downward: the score {s} is outside -1073741824..=1048576"
                    ));
                }
            }
        }
        if !(0..=(1 << 30)).contains(&threshold) {
            let given_as = if given == threshold {
                String::new()
            } else {
                format!(" (given as {given})")
            };
            return Err(format!(
                "the lossless join is exact only while the threshold is inside the range its proof covers (below 0 its table of diagonal runs can meet a wrapped total; above 2^30 is not covered): the threshold {threshold}{given_as} is outside 0..=1073741824"
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::gpu) mod tests {
        use super::super::*;
        use super::*;
        use crate::gpu::context;
        use crate::gpu::sieve::exact_sides;
        use crate::scoring::build_sub_mat;
        use crate::sequence::encode;

        struct Rng(u64);
        impl Rng {
            fn below(&mut self, n: u64) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut x = self.0;
                x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (x ^ (x >> 31)) % n
            }
            fn chance(&mut self, per_mille: u64) -> bool {
                self.below(1000) < per_mille
            }
        }

        const SPACED: &[usize] = &[0, 1, 2, 4, 7, 8, 11, 13, 15, 16, 17, 18];

        fn digit(c: u8) -> u32 {
            match c {
                b'A' => 0,
                b'C' => 1,
                b'G' => 2,
                _ => 3,
            }
        }

        /// The k-mer at `p`, its first care base in the highest digit, as
        /// `seed::Shape` reads it.
        fn word(s: &[u8], p: usize, care: &[usize]) -> u32 {
            care.iter().fold(0, |w, &c| w << 2 | digit(s[p + c]))
        }

        /// What `context::pack` returns, without its threads.
        fn planes(seq: &[u8], fill: u64) -> Vec<u64> {
            let blank = u64::from(u32::MAX) * (fill >> 1 | (fill & 1) << 32);
            let mut out = vec![blank; seq.len() / 32 + 1 + 2 * PAD as usize];
            for (i, c) in seq.iter().enumerate() {
                let k = match c.to_ascii_uppercase() {
                    c @ (b'A' | b'C' | b'G' | b'T') => u64::from(digit(c)),
                    _ => fill,
                };
                let w = &mut out[PAD as usize + i / 32];
                *w &= !(0x1_0000_0001 << (i % 32));
                *w |= (k >> 1 | (k & 1) << 32) << (i % 32);
            }
            out
        }

        /// What a test is asked of one hit.
        #[cfg_attr(not(feature = "join-matrix"), allow(dead_code))]
        pub(in crate::gpu) struct Hit<'a> {
            pub reference: (Pair, Pair),
            pub query: (Pair, Pair),
            pub scores: &'a Scores,
            pub free: u32,
            /// The k-mer, what its seed has changed in it, and its length.
            pub word: u32,
            pub flip: u32,
            pub care: u32,
            /// What a side has to fall by, and what the score must reach: the
            /// X-drop and the threshold with the margin.
            pub xdrop: i32,
            pub keep: i32,
            /// Whether the hit passes the gate, and whether [`still_undecided`]
            /// leaves it.
            pub passes: bool,
            pub left: bool,
        }

        /// Random seed hits in random sequences that share a diverged stretch,
        /// with soft-masked bases, Ns, separators and other codes: a hit whose
        /// exact score reaches the threshold is never proven away. Around half
        /// of the hits every block of the bound gets a divergence of its own, and
        /// in a third of the cases every pair of the shared diagonal scores
        /// exactly what its class does; together the bound is then often equal
        /// to the score. Returns the hits, and for either test ([`undecided`] and
        /// [`still_undecided`]), asked by itself, the proofs and the wrong
        /// proofs; `each` sees every hit.
        #[allow(clippy::needless_range_loop)]
        pub(in crate::gpu) fn property(
            cases: u64,
            seed: u64,
            tamper: fn(Scores) -> Scores,
            each: &mut dyn FnMut(&Hit),
        ) -> (u64, [u64; 2], [u64; 2]) {
            let mut rng = Rng(seed);
            let (mut hits, mut proofs, mut wrong) = (0u64, [0u64; 2], [0u64; 2]);
            let wide: Vec<usize> = vec![0, 3, 9, 14, 20, 26, 31];
            let solid: Vec<usize> = (0..12).collect();
            // One free base, and as many as care bases.
            let (one, most): (Vec<usize>, Vec<usize>) = (
                (1..16).collect(),
                (0..15).map(|k| k + k.min(8) * 2).collect(),
            );
            for case in 0..cases {
                let (size, care): (usize, &[usize]) = match case % 4 {
                    0 | 1 => (19, SPACED),
                    2 => [(32, &wide), (16, &one), (31, &most)]
                        .map(|(size, care)| (size, care.as_slice()))
                        [(case / 4 % 3) as usize],
                    _ => (12, &solid),
                };
                let xdrop = [910, 910, 340, 1200][(case / 4 % 4) as usize];
                let other = case % 5 == 0;
                let mut sub = build_sub_mat("", xdrop, None).unwrap();
                if case % 7 == 0 {
                    // A matrix of one's own: mild transitions, uneven matches.
                    for (r, q) in [(0usize, 2usize), (2, 0), (1, 3), (3, 1)] {
                        sub[r * NUC + q] = -5;
                    }
                    (sub[0], sub[NUC + 1]) = if case % 2 == 0 { (60, 110) } else { (61, 111) };
                }
                if case % 7 == 3 || case % 7 == 5 {
                    // Transitions that cost less than half a transversion does,
                    // and some that cost more than a whole one.
                    for (r, q) in [(0usize, 2usize), (2, 0), (1, 3), (3, 1)] {
                        sub[r * NUC + q] = if case % 7 == 3 { -5 } else { -120 };
                    }
                }
                if case % 7 == 1 || case % 7 == 2 {
                    // One of the two costs of the third count above the other.
                    let (a, c, g, t) = (0, 1, 2, 3);
                    let (pairs, score) = if case % 7 == 1 {
                        ([(a, t), (t, a), (c, g), (g, c)], -300)
                    } else {
                        ([(a, a), (t, t), (a, a), (t, t)], 80)
                    };
                    for (r, q) in pairs {
                        sub[r * NUC + q] = score;
                    }
                }
                let free = context::free_positions(size, care).unwrap();

                let strict = case % 3 == 0;
                let pool = if case % 6 == 0 { 2 } else { 4 };
                let len = 60 + rng.below(400) as usize;
                let base = |rng: &mut Rng| b"CGAT"[rng.below(pool) as usize];
                let mut r: Vec<u8> = (0..len).map(|_| base(&mut rng)).collect();
                let shift = rng.below(30) as usize;
                let divergence = [0, 50, 150, 300, 500, 1000][rng.below(6) as usize];
                let change = |rng: &mut Rng, c: u8| match (c, rng.chance(500)) {
                    // The mildest transversion, or the transition.
                    (b'C', true) if strict => b'A',
                    (b'C', false) if strict => b'T',
                    (b'G', true) if strict => b'T',
                    (b'G', false) if strict => b'A',
                    // Or the other one, which is as much worse as the count says.
                    (b'A', true) if strict => [b'C', b'T'][rng.below(2) as usize],
                    (b'A', false) if strict => b'G',
                    (b'T', true) if strict => [b'G', b'A'][rng.below(2) as usize],
                    (b'T', false) if strict => b'C',
                    // The planes show it as C: what scores most above its class.
                    (b'R', _) if strict => b'G',
                    _ => b"ACGT"[rng.below(4) as usize],
                };
                let mut q: Vec<u8> = (0..len)
                    .map(|i| match r.get(i + shift) {
                        Some(&c) if !rng.chance(divergence) => c,
                        Some(&c) => change(&mut rng, c),
                        None => base(&mut rng),
                    })
                    .collect();
                for v in [&mut r, &mut q] {
                    for _ in 0..rng.below(4) {
                        let (at, n) = (rng.below(len as u64) as usize, 1 + rng.below(40) as usize);
                        v.iter_mut()
                            .skip(at)
                            .take(n)
                            .for_each(|c| *c = c.to_ascii_lowercase());
                    }
                    if rng.chance(300) {
                        let at = rng.below(len as u64) as usize;
                        v.iter_mut().skip(at).take(5).for_each(|c| *c = b'N');
                    }
                    if rng.chance(300) {
                        v[rng.below(len as u64) as usize] = b'&';
                    }
                    if other {
                        // None, a few, or more than there is a margin for.
                        let at = rng.below(len as u64) as usize;
                        for _ in 0..[0, 0, 1, 1, 3, 60][rng.below(6) as usize] {
                            v[(at + rng.below(60) as usize).min(len - 1)] = b'R';
                        }
                    }
                }
                for _ in 0..16 {
                    // A seed hit on the shared diagonal or anywhere: the care
                    // bases of the query are made the reference's, but for a
                    // transition at one of them.
                    let j = rng.below((len - size + 1) as u64) as usize;
                    let i = if rng.chance(700) && j + shift + size <= len {
                        j + shift
                    } else {
                        rng.below((len - size + 1) as u64) as usize
                    };
                    let (mut r, mut q) = (r.clone(), q.clone());
                    if rng.chance(500) {
                        let (left, right) = context::sides(free);
                        let (left, right) = (left as usize, size + right as usize);
                        let blocks = [(left + 48, left + 16), (left + 16, left), (left, 0)]
                            .map(|(a, b)| (i.saturating_sub(a), i.saturating_sub(b)))
                            .into_iter()
                            .chain([
                                (i, i + size),
                                (i + size, i + right),
                                (i + right, i + right + 16),
                                (i + right + 16, i + right + 48),
                            ]);
                        for (from, to) in blocks {
                            let rate = [0, 0, 100, 400, 1000][rng.below(5) as usize];
                            for a in from..to.min(len) {
                                let Some(b) = (a + j).checked_sub(i).filter(|&b| b < len) else {
                                    continue;
                                };
                                q[b] = r[a];
                                if rng.chance(rate) || strict && r[a] == b'R' {
                                    q[b] = change(&mut rng, r[a]);
                                }
                            }
                        }
                    }
                    for p in 0..size {
                        r[i + p] = match r[i + p].to_ascii_uppercase() {
                            c @ (b'A' | b'C' | b'G' | b'T') => c,
                            _ => b'A',
                        };
                        if !b"ACGT".contains(&q[j + p]) {
                            q[j + p] = b'T';
                        }
                    }
                    for &c in care {
                        if strict {
                            r[i + c] = b"ACGT"[rng.below(4) as usize];
                        }
                        q[j + c] = r[i + c];
                    }
                    let mut flip = 0u32;
                    if rng.chance(600) {
                        let k = rng.below(care.len() as u64) as usize;
                        flip = 2 << (2 * (care.len() - 1 - k));
                        let at = j + care[k];
                        q[at] = match q[at] {
                            b'A' => b'G',
                            b'G' => b'A',
                            b'C' => b'T',
                            _ => b'C',
                        };
                    }
                    let w = word(&r, i, care);
                    assert_eq!(w ^ flip, word(&q, j, care));

                    let most = |v: &[u8]| other_symbols(v, span(free, size as u32), 1);
                    let s = tamper(classes(&sub, most(&r), most(&q)).unwrap());
                    let rule = Rule::new(free, s.um, s.um - s.uti, s.uti - s.utv, s.weaker());
                    let (pr, pq) = (planes(&r, 1), planes(&q, 2));
                    // SAFETY: both positions are bases of the packed sequences.
                    let (x, y) = unsafe {
                        (
                            entry(&pr, i as u32, free, size as u32),
                            entry(&pq, j as u32, free, size as u32),
                        )
                    };
                    let (right, left) = exact_sides(
                        &encode(&r),
                        &encode(&q),
                        (i + size) as u32,
                        (j + size) as u32,
                        &sub,
                        xdrop,
                    );
                    let best = care_score(w, flip, care.len() as u32, s.weak, s.strong)
                        + free.count_ones() as i32 * s.um;
                    for threshold in [right + left, 2400, 3000, 1] {
                        let passes = right + left >= threshold;
                        let (open, keep) = s.limits(xdrop, threshold).unwrap();
                        let limits = Limits {
                            seed_best: best,
                            seed_sum: best + if flip != 0 { s.uti } else { 0 },
                            open,
                            keep,
                        };
                        let (inner, outer) = (x.0.xor(y.0), x.1.xor(y.1));
                        let second = |own: (Pair, Pair)| {
                            still_undecided(inner, outer, own.0, own.1, &rule, &limits)
                        };
                        let maybe = [undecided::<false>(inner, outer, &rule, &limits), second(x)];
                        // Either entry tells A and T from C and G, and known
                        // constants are the counted ones.
                        assert_eq!(maybe[1], second(y));
                        assert_eq!(maybe[0], undecided::<true>(inner, outer, &rule, &limits));
                        // The finer test proves what the first one does.
                        assert!(maybe[0] | !maybe[1]);
                        each(&Hit {
                            reference: x,
                            query: y,
                            scores: &s,
                            free,
                            word: w,
                            flip,
                            care: care.len() as u32,
                            xdrop: -open,
                            keep,
                            passes,
                            left: maybe[1],
                        });
                        hits += 1;
                        for (k, maybe) in maybe.into_iter().enumerate() {
                            proofs[k] += u64::from(!maybe);
                            wrong[k] += u64::from(!maybe && passes);
                        }
                    }
                }
            }
            (hits, proofs, wrong)
        }

        unsafe fn entry(planes: &[u64], pos: u32, free: u32, size: u32) -> (Pair, Pair) {
            // SAFETY: the caller's.
            unsafe {
                let (a, b) = context::words(planes.as_ptr(), pos, free, size);
                (Pair { a, b }, outer(planes.as_ptr(), pos, free, size))
            }
        }

        #[test]
        fn no_hit_that_passes_is_proven_away() {
            // With a margin, and with other symbols in the maxima.
            let mut others = [0u64; 2];
            let (hits, proofs, wrong) = property(60_000, 1, |s| s, &mut |h| {
                others[0] += u64::from(h.scores.margin > 0);
                others[1] += u64::from(h.scores.utv == -100);
            });
            assert_eq!(wrong, [0; 2]);
            assert!(
                others.iter().all(|&n| n * 50 > hits),
                "{others:?} of {hits}"
            );
            // They must also be of use, and the finer one of more.
            let [first, second] = proofs;
            assert!(first * 12 > hits, "{proofs:?} of {hits}");
            assert!(second > first + first / 20, "{proofs:?} of {hits}");
        }

        /// A walk that falls by exactly the X-drop goes on, and one that falls by
        /// one more has ended: on both sides, at every block's end.
        #[test]
        fn a_walk_ends_only_below_the_xdrop() {
            let (size, free) = (19, context::free_positions(19, SPACED).unwrap());
            let (left, right) = context::sides(free);
            let at = 300usize;
            for (on_the_right, near) in [(true, right as usize), (false, left as usize)] {
                let ends = [
                    near - SECOND as usize,
                    near,
                    near + 16,
                    near + 32,
                    near + 48,
                ];
                for (block, n) in ends.into_iter().enumerate() {
                    // C everywhere but in the query beside the seed: `n` times T
                    // on the side in question, A on the whole of the other.
                    let r = vec![b'C'; 700];
                    let mut q = r.clone();
                    let (before, behind) = q.split_at_mut(at + size);
                    let before = &mut before[..at];
                    if on_the_right {
                        before.fill(b'A');
                        behind[..n].fill(b'T');
                    } else {
                        behind.fill(b'A');
                        before[at - n..].fill(b'T');
                    }
                    let (pr, pq) = (planes(&r, 1), planes(&q, 2));
                    // SAFETY: both positions are bases of the packed sequences.
                    let (x, y) = unsafe {
                        (
                            entry(&pr, at as u32, free, size as u32),
                            entry(&pq, at as u32, free, size as u32),
                        )
                    };
                    let tests = |xdrop: i32| {
                        let sub = build_sub_mat("", xdrop, None).unwrap();
                        let s = classes(&sub, 0, 0).unwrap();
                        let rule = Rule::new(free, s.um, s.um - s.uti, s.uti - s.utv, s.weaker());
                        let end = (at + size) as u32;
                        let exact = exact_sides(&encode(&r), &encode(&q), end, end, &sub, xdrop);
                        let seed = size as i32 * s.um;
                        let limits = Limits {
                            seed_best: seed,
                            seed_sum: seed,
                            open: -xdrop,
                            keep: 2400,
                        };
                        let (inner, outer) = (x.0.xor(y.0), x.1.xor(y.1));
                        let maybe = [
                            undecided::<false>(inner, outer, &rule, &limits),
                            still_undecided(inner, outer, x.0, x.1, &rule, &limits),
                        ];
                        (exact.0 + exact.1 >= limits.keep, maybe)
                    };
                    let fall = n as i32 * 31;
                    assert_eq!(tests(fall), (true, [true; 2]), "{on_the_right} {n}");
                    // The first test asks at the last end alone.
                    let maybe = [block != 4, false];
                    assert_eq!(tests(fall - 1), (false, maybe), "{on_the_right} {n}");
                }
            }
        }

        /// Any score of the bounds that is too low is noticed.
        #[test]
        fn the_property_notices_a_wrong_bound() {
            type Change = (&'static str, fn(Scores) -> Scores);
            let changes: [Change; 8] = [
                ("match", |s| Scores {
                    um: s.um - 1,
                    um_at: s.um_at.min(s.um - 1),
                    ..s
                }),
                ("transition", |s| Scores {
                    uti: s.uti - 1,
                    ..s
                }),
                ("transversion", |s| Scores {
                    utv: s.utv - 1,
                    utv_both: s.utv_both.min(s.utv - 1),
                    ..s
                }),
                ("weak", |s| Scores {
                    weak: s.weak - 1,
                    ..s
                }),
                ("strong", |s| Scores {
                    strong: s.strong - 1,
                    ..s
                }),
                ("match of A or T", |s| Scores {
                    um_at: s.um_at - 1,
                    ..s
                }),
                ("transversion of both bits", |s| Scores {
                    utv_both: s.utv_both - 1,
                    ..s
                }),
                ("margin", |s| Scores {
                    margin: (s.margin - 1).max(0),
                    ..s
                }),
            ];
            std::thread::scope(|s| {
                for (name, change) in changes {
                    s.spawn(move || {
                        // The first step has no third count, and its classes are
                        // above the one that the margin starts from.
                        let finer = ["match of A or T", "transversion of both bits", "margin"];
                        let finer = finer.contains(&name);
                        let cases = if finer { 60_000 } else { 6_000 };
                        let (_, _, [first, second]) = property(cases, 1, change, &mut |_| ());
                        assert!(second > 0, "{name}");
                        assert_eq!(first > 0, !finer, "{name}");
                    });
                }
            });
        }

        /// Pairs of the third count, and other symbols, in a best prefix that the
        /// bound has to the point: one point less for any of them, and a hit that
        /// just passes is proven away.
        #[test]
        fn the_bound_is_exact_for_pairs_of_the_third_count_and_symbols() {
            let (size, at) = (19usize, 300usize);
            let free = context::free_positions(size, SPACED).unwrap();
            let sub = build_sub_mat("", 910, None).unwrap();
            let of = |m: &[u8], n: usize| m.repeat(n);
            // The reference's bases, the query's, and how many of them there are.
            let special: [(&[u8], &[u8], usize); 6] = [
                (b"A", b"A", 5),
                (b"T", b"A", 3),
                (b"AT", b"TT", 2),
                (b"R", b"G", 3),
                (b"C", b"K", 3),
                (b"RAC", b"GTM", 1),
            ];
            for on_the_right in [true, false] {
                for (theirs, ours, n) in special {
                    // Beside the seed, then 20 matches, then what ends the walk. On
                    // the other side the walk ends at once.
                    let side = |pairs: &[u8], other: u8| {
                        let mut v = of(pairs, n);
                        v.extend([b'C'; 20]);
                        v.resize(200, other);
                        v
                    };
                    let (near_r, near_q) = (side(theirs, b'C'), side(ours, b'A'));
                    let mut r = vec![b'C'; 700];
                    let mut q = vec![b'A'; 700];
                    q[at..at + size].fill(b'C');
                    for k in 0..200 {
                        let p = if on_the_right {
                            at + size + k
                        } else {
                            at - 1 - k
                        };
                        (r[p], q[p]) = (near_r[k], near_q[k]);
                    }
                    let (pr, pq) = (planes(&r, 1), planes(&q, 2));
                    // SAFETY: both positions are bases of the packed sequences.
                    let (x, y) = unsafe {
                        (
                            entry(&pr, at as u32, free, size as u32),
                            entry(&pq, at as u32, free, size as u32),
                        )
                    };
                    let end = (at + size) as u32;
                    let exact = exact_sides(&encode(&r), &encode(&q), end, end, &sub, 910);
                    let most = |v: &[u8]| other_symbols(v, span(free, size as u32), 1);
                    let s = classes(&sub, most(&r), most(&q)).unwrap();
                    let tests = |s: &Scores, threshold: i32| {
                        let rule = Rule::new(free, s.um, s.um - s.uti, s.uti - s.utv, s.weaker());
                        let seed = size as i32 * 100;
                        let (open, keep) = s.limits(910, threshold).unwrap();
                        let limits = Limits {
                            seed_best: seed,
                            seed_sum: seed,
                            open,
                            keep,
                        };
                        let (inner, outer) = (x.0.xor(y.0), x.1.xor(y.1));
                        still_undecided(inner, outer, x.0, x.1, &rule, &limits)
                    };
                    let exact = exact.0 + exact.1;
                    let what = format!("{on_the_right} {theirs:?} {ours:?} {exact}");
                    assert!(tests(&s, exact), "{what}");
                    assert!(!tests(&s, exact + 1), "{what}");
                    let heavier = Scores {
                        um_at: s.um_at - 1,
                        utv_both: s.utv_both - 1,
                        ..s
                    };
                    assert!(!tests(&heavier, exact), "{what}");
                    if s.margin > 0 {
                        let less = Scores {
                            margin: s.margin - 1,
                            ..s
                        };
                        assert!(!tests(&less, exact), "{what}");
                    }
                }
            }
        }

        #[test]
        fn outer_words_hold_the_bases_beside_the_far_word() {
            let free = context::free_positions(19, SPACED).unwrap();
            let seq: Vec<u8> = {
                let mut rng = Rng(5);
                (0..700)
                    .map(|_| b"ACGTacgtN"[rng.below(9) as usize])
                    .collect()
            };
            let packed = context::pack(&seq, 1, 2);
            assert_eq!(packed, planes(&seq, 1));
            let code = |p: i64| match usize::try_from(p).ok().and_then(|p| seq.get(p)) {
                Some(b'A' | b'a') => 0u64,
                Some(b'G' | b'g') => 2,
                Some(b'T' | b't') => 3,
                _ => 1,
            };
            let want = |from: i64| {
                (0..32).fold(0u64, |w, k| {
                    let c = code(from + k);
                    w | (c >> 1 | (c & 1) << 32) << k
                })
            };
            for p in 0..seq.len() as u32 {
                // SAFETY: a base of the packed sequence.
                let got = unsafe { outer(packed.as_ptr(), p, free, 19) };
                let p = i64::from(p);
                assert_eq!((got.a, got.b), (want(p - 60), want(p + 19 + 29)), "{p}");
            }
        }

        #[test]
        fn care_scores_are_the_matrix_s() {
            let sub = build_sub_mat("", 910, None).unwrap();
            let s = classes(&sub, 0, 0).unwrap();
            assert_eq!(
                (s.um, s.uti, s.utv, s.um_at, s.weak, s.strong),
                (100, -31, -114, 91, 91, 100)
            );
            assert_eq!((s.utv_both, s.weaker(), s.margin), (-123, 9, 0));
            let mut rng = Rng(9);
            for size in [7u32, 12, 14, 15] {
                for _ in 0..2000 {
                    let w = (rng.below(1 << 30) as u32) & ((1u64 << (2 * size)) - 1) as u32;
                    let at = rng.below(u64::from(size) + 1) as u32;
                    let flip = if at == size { 0 } else { 2 << (2 * at) };
                    let want: i32 = (0..size)
                        .filter(|&k| k != at)
                        .map(|k| {
                            let c = (w >> (2 * k) & 3) as usize;
                            sub[c * NUC + c]
                        })
                        .sum();
                    assert_eq!(care_score(w, flip, size, s.weak, s.strong), want);
                }
            }
        }

        #[test]
        fn other_symbols_are_the_ones_the_alphabet_has_no_place_for() {
            let mut s = b"ACGTNacgtn&".repeat(40);
            for span in [1, 140] {
                for threads in [1, 3, 64] {
                    assert_eq!(other_symbols(&s, span, threads), 0);
                    assert_eq!(other_symbols(&[], span, threads), 0);
                }
                for at in [0, 217, s.len() - 1] {
                    for c in *b"RyK" {
                        let was = std::mem::replace(&mut s[at], c);
                        assert_eq!(other_symbols(&s, span, 1), 1, "{at} {c}");
                        assert_eq!(other_symbols(&s, span, 7), 1, "{at} {c}");
                        s[at] = was;
                    }
                }
            }
        }

        /// The most of them that any span holds, wherever the threads' parts meet.
        #[test]
        fn other_symbols_are_counted_over_every_span() {
            let mut rng = Rng(3);
            for case in 0..400 {
                let len = 1 + rng.below(300) as usize;
                let rate = [5, 50, 500, 1000][case % 4];
                let s: Vec<u8> = (0..len)
                    .map(|_| if rng.chance(rate) { b'M' } else { b'C' })
                    .collect();
                for span in [1, 2, 37, 140, 1000] {
                    let want = (0..len)
                        .map(|a| &s[a..(a + span).min(len)])
                        .map(|w| w.iter().filter(|&&c| c == b'M').count() as u32)
                        .max()
                        .unwrap();
                    for threads in [0, 1, 2, 5, 31, 999] {
                        assert_eq!(other_symbols(&s, span, threads), want, "{span} {threads}");
                    }
                }
            }
        }

        /// The span is what `context::words` and [`outer`] hold, and no base less.
        #[test]
        fn the_span_holds_every_base_of_an_entry() {
            for (size, care) in [(19, SPACED), (12, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])] {
                let free = context::free_positions(size, care).unwrap();
                let (left, _) = context::sides(free);
                let first = 300 - (left + FAR + 32) as usize;
                let behind = first + span(free, size as u32);
                let plain = vec![b'C'; 700];
                let entry_of = |seq: &[u8]| {
                    // SAFETY: a base of the packed sequence.
                    unsafe { entry(&planes(seq, 1), 300, free, size as u32) }
                };
                for at in 0..plain.len() {
                    let mut seq = plain.clone();
                    seq[at] = b'A';
                    // The seed's care bases are in no word.
                    let cares = care.iter().any(|&c| 300 + c == at);
                    let inside = (first..behind).contains(&at) && !cares;
                    assert_eq!(entry_of(&seq) != entry_of(&plain), inside, "{size} {at}");
                }
            }
        }

        #[test]
        fn classes_take_every_symbol_outside_acgt_into_every_maximum() {
            let sub = build_sub_mat("", 910, None).unwrap();
            // Other IUPAC codes score -100, above the worst transversion.
            for (r, q) in [(18, 0), (0, 18), (9, 9), (u32::MAX, u32::MAX)] {
                let s = classes(&sub, r, q).unwrap();
                assert_eq!((s.um, s.uti, s.utv), (100, -31, -100));
                assert_eq!((s.weaker(), s.margin), (0, 0));
            }
            // Where a hit holds a few, the maxima are without them, and each may
            // score 23 more than the lowest class.
            let plain = classes(&sub, 0, 0).unwrap();
            for (r, q) in [(1, 0), (0, 1), (1, 1), (17, 0), (8, 9)] {
                let s = classes(&sub, r, q).unwrap();
                let margin = 23 * (r + q) as i32;
                assert_eq!(s, Scores { margin, ..plain });
                assert_eq!(s.limits(910, 2400), Some((-910 - margin, 2400 - margin)));
            }
            // N scored as a small match loosens everything, and is refused once
            // a mismatch could score.
            let n = build_sub_mat("n", 910, None).unwrap();
            let s = classes(&n, 0, 0).unwrap();
            assert!(s.uti >= 0 && s.utv >= 0);
            // A symbol that the planes have no place for may look like any
            // class, a mismatch too: one that scores is refused where the
            // symbol occurs, and counts nowhere if it does not.
            let mut m = sub.clone();
            m[usize::from(X_NT) * NUC + usize::from(C_NT)] = 95;
            for many in [1, 100] {
                assert!(classes(&m, many, 0).is_err());
            }
            assert_eq!(classes(&m, 0, 0).unwrap().um_at, 91);
            let good = build_sub_mat("iupac,5,20", 910, None).unwrap();
            for many in [1, 100] {
                assert!(classes(&good, many, many).is_err());
            }
        }

        #[test]
        fn a_match_that_costs_is_refused() {
            let sub = build_sub_mat("", 910, None).unwrap();
            for c in [A_NT, C_NT, G_NT, T_NT] {
                let mut m = sub.clone();
                m[usize::from(c) * NUC + usize::from(c)] = 0;
                assert!(classes(&m, 0, 0).is_ok());
                m[usize::from(c) * NUC + usize::from(c)] = -1;
                assert!(classes(&m, 0, 0).is_err());
            }
            // Why: A:A and T:T at -10, a seed of A's, its free bases A:G, and 24
            // C:C right of it. The walk to the left ends before it began, with 0,
            // and the other scores 2400: the hit passes the gate. The bound of the
            // left side would be what all twelve care bases cost.
            let (um, uti, utv, weak, strong) = (100, -31, -114, -10, 100);
            let seed_best = care_score(0, 0, 12, weak, strong) + 7 * um;
            let limits = Limits {
                seed_best,
                seed_sum: seed_best,
                open: -910,
                keep: 2400,
            };
            let free = context::free_positions(19, SPACED).unwrap();
            let rule = Rule::new(free, um, um - uti, uti - utv, 0);
            // A:C everywhere left, A:G at the free bases, C:C then A:C right.
            let all = u64::from(u32::MAX);
            let near_low = u64::from(rule.left);
            let near_high = u64::from(!(rule.left | rule.right));
            let inner = Pair {
                a: near_high | near_low << 32,
                b: (0xFFFF | 0xF800_0000) << 32,
            };
            let outer = Pair {
                a: all << 32,
                b: all << 32,
            };
            assert!(!undecided::<false>(inner, outer, &rule, &limits));
        }

        /// The range in which the exact
        /// walk's 32-bit sums cannot first wrap downward, at each border.
        #[test]
        fn in_range_takes_only_scores_xdrop_and_threshold_inside_the_range() {
            let good = build_sub_mat("", 910, None).unwrap();
            for threshold in [2400, 3000] {
                assert_eq!(
                    in_range(&good, false, false, 910, threshold),
                    Ok(()),
                    "{threshold}"
                );
            }
            let cell = |r: usize, q: usize, s: i32| {
                let mut m = good.clone();
                m[r * NUC + q] = s;
                m
            };
            // Score borders, in the A/A cell.
            for s in [-(1 << 30), 1 << 20] {
                assert_eq!(
                    in_range(&cell(0, 0, s), false, false, 910, 2400),
                    Ok(()),
                    "{s}"
                );
            }
            for s in [-(1 << 30) - 1, (1 << 20) + 1] {
                assert_eq!(
                    in_range(&cell(0, 0, s), false, false, 910, 2400),
                    Err(format!(
                        "the lossless join is exact only while the exact walk's 32-bit sums cannot first wrap downward: the score {s} is outside -1073741824..=1048576"
                    ))
                );
            }
            // `i32::MIN` in the N/N cell: no class maximum shows it, the range does.
            let n = usize::from(crate::sequence::N_NT);
            assert_eq!(
                in_range(&cell(n, n, i32::MIN), false, false, 910, 2400),
                Err("the lossless join is exact only while the exact walk's 32-bit sums cannot first wrap downward: the score -2147483648 is outside -1073741824..=1048576".to_string())
            );
            // An out-of-range score in an X_NT row counts only where X occurs.
            let x_row = cell(usize::from(X_NT), 0, i32::MIN);
            assert_eq!(in_range(&x_row, false, false, 910, 2400), Ok(()));
            assert_eq!(
                in_range(&x_row, true, false, 910, 2400),
                Err("the lossless join is exact only while the exact walk's 32-bit sums cannot first wrap downward: the score -2147483648 is outside -1073741824..=1048576".to_string())
            );
            // X-drop borders.
            assert_eq!(in_range(&good, false, false, 1 << 20, 2400), Ok(()));
            for xdrop in [(1 << 20) + 1, -1, 214_748_364] {
                assert_eq!(
                    in_range(&good, false, false, xdrop, 2400),
                    Err(format!(
                        "the lossless join is exact only while the exact walk's 32-bit sums cannot first wrap downward: the X-drop {xdrop} is outside 0..=1048576"
                    ))
                );
            }
            // A huge X-drop also puts the separator's score (-10 times it) out
            // of range; the X-drop is named, first.
            let seeded = build_sub_mat("", 214_748_364, None).unwrap();
            assert_eq!(
                in_range(&seeded, false, false, 214_748_364, 3000),
                Err("the lossless join is exact only while the exact walk's 32-bit sums cannot first wrap downward: the X-drop 214748364 is outside 0..=1048576".to_string())
            );
            // Threshold borders
            for threshold in [0, 1 << 30] {
                assert_eq!(
                    in_range(&good, false, false, 910, threshold),
                    Ok(()),
                    "{threshold}"
                );
            }
            for threshold in [-1, (1 << 30) + 1, i32::MIN] {
                assert_eq!(
                    in_range(&good, false, false, 910, threshold),
                    Err(format!(
                        "the lossless join is exact only while the threshold is inside the range its proof covers (below 0 its table of diagonal runs can meet a wrapped total; above 2^30 is not covered): the threshold {threshold} is outside 0..=1073741824"
                    ))
                );
            }
        }

        /// -1 is refused with the whole string, 0 is taken,
        /// and the converted threshold names the given one when they differ.
        #[test]
        fn in_range_refuses_a_negative_threshold_with_the_whole_string() {
            let good = build_sub_mat("", 910, None).unwrap();
            assert_eq!(
                in_range(&good, false, false, 910, -1),
                Err("the lossless join is exact only while the threshold is inside the range its proof covers (below 0 its table of diagonal runs can meet a wrapped total; above 2^30 is not covered): the threshold -1 is outside 0..=1073741824".to_string())
            );
            assert_eq!(in_range(&good, false, false, 910, 0), Ok(()));
            assert_eq!(
                in_range_thresholds(&good, false, false, 910, -1_073_741_888, -1_073_741_824),
                Err(
                    "the lossless join is exact only while the threshold is inside the range its proof covers (below 0 its table of diagonal runs can meet a wrapped total; above 2^30 is not covered): the threshold -1073741888 (given as -1073741824) is outside 0..=1073741824"
                        .to_string()
                )
            );
        }

        /// Which symbols end an extension at the default
        /// X-drop and at 1000, and the query role's complement rule.
        #[test]
        fn ends_walk_takes_the_soft_masked_n_and_separator_at_910() {
            let sub = build_sub_mat("", 910, None).unwrap();
            let (l, n, x, e) = (
                usize::from(crate::sequence::L_NT),
                usize::from(crate::sequence::N_NT),
                usize::from(X_NT),
                usize::from(E_NT),
            );
            let (reference, query) = ends_walk(&sub, 910);
            for ends in [reference, query] {
                assert!(ends[l] && ends[n] && ends[e], "{ends:?}");
                for c in [A_NT, C_NT, G_NT, T_NT] {
                    assert!(!ends[usize::from(c)], "{ends:?}");
                }
                assert!(!ends[x], "{ends:?}");
            }
            // -1000 is not below -1000.
            let (reference, query) = ends_walk(&sub, 1000);
            for ends in [reference, query] {
                assert!(!ends[l] && !ends[n], "{ends:?}");
                assert!(ends[e], "{ends:?}");
            }
            // The row (and column) of A all below -xdrop, T's not: A ends as a
            // reference symbol, but not as a query symbol, whose complement
            // T does not end.
            let (a, t) = (usize::from(A_NT), usize::from(T_NT));
            let mut m = sub.clone();
            for k in 0..NUC {
                m[a * NUC + k] = -10_000;
                m[k * NUC + a] = -10_000;
            }
            let (reference, query) = ends_walk(&m, 910);
            assert!(reference[a], "{reference:?}");
            assert!(!reference[t], "{reference:?}");
            assert!(!query[a] && !query[t], "{query:?}");
        }

        /// The longest stretch, at the borders and across
        /// every thread count's cuts, independent of the thread count.
        #[test]
        fn longest_stretch_is_the_same_whatever_the_threads() {
            let (a, l) = (A_NT, crate::sequence::L_NT);
            let mut ends = [false; NUC];
            ends[usize::from(l)] = true;
            for threads in [1usize, 2, 3, 7, 64] {
                assert_eq!(longest_stretch(&[], &ends, threads), 0, "{threads}");
                assert_eq!(longest_stretch(&[l; 9], &ends, threads), 0, "{threads}");
                assert_eq!(longest_stretch(&[a; 9], &ends, threads), 9, "{threads}");
                // A run at the start, in the middle and at the end.
                assert_eq!(
                    longest_stretch(&[a, a, a, l, a], &ends, threads),
                    3,
                    "{threads}"
                );
                assert_eq!(
                    longest_stretch(&[l, a, a, l, a], &ends, threads),
                    2,
                    "{threads}"
                );
                assert_eq!(
                    longest_stretch(&[l, a, l, a, a, a], &ends, threads),
                    3,
                    "{threads}"
                );
            }
            // One input longer than 100,000 symbols, made with this test
            // module's generator: the same answer at every thread count, and
            // the answer a plain walk gives.
            let mut rng = Rng(129);
            let symbols: Vec<u8> = (0..120_000)
                .map(|_| if rng.chance(100) { l } else { a })
                .collect();
            let mut want = 0u64;
            let mut run = 0u64;
            for &s in &symbols {
                if ends[usize::from(s)] {
                    run = 0;
                } else {
                    run += 1;
                    want = want.max(run);
                }
            }
            assert!(want > 1, "the generated input holds a run");
            for threads in [1usize, 2, 3, 7, 64] {
                assert_eq!(longest_stretch(&symbols, &ends, threads), want, "{threads}");
            }
            // A run that crosses each cut: ending symbols at 0 and at 60_001
            // and at the very end, so the run from 1 to 60_000 (60,000 long)
            // crosses a cut at every thread count tried.
            let mut symbols = vec![a; 120_000];
            symbols[0] = l;
            symbols[60_001] = l;
            symbols[119_999] = l;
            for threads in [1usize, 2, 3, 7, 64] {
                assert_eq!(
                    longest_stretch(&symbols, &ends, threads),
                    60_000,
                    "{threads}"
                );
            }
        }

        /// `ends_by_byte` is `ends` through
        /// `encode` for every byte value, and at the default matrix and
        /// X-drop 910 the soft-masked bases, both `N`s and the separator
        /// byte `&` (the separator of `encode`) end, `ACGT` and another
        /// IUPAC letter `R` do not.
        #[test]
        fn ends_by_byte_matches_encode_for_every_byte() {
            let sub = build_sub_mat("", 910, None).unwrap();
            let (reference, query) = ends_walk(&sub, 910);
            let custom = [false, true, false, true, true, false, true, false];
            for ends in [reference, query, custom] {
                let by_byte = ends_by_byte(&ends);
                for byte in 0..=u8::MAX {
                    assert_eq!(
                        by_byte[usize::from(byte)],
                        ends[usize::from(encode(&[byte])[0])],
                        "{byte}"
                    );
                }
            }
            for ends in [reference, query] {
                let by_byte = ends_by_byte(&ends);
                for &byte in b"ACGT" {
                    assert!(!by_byte[usize::from(byte)], "{byte}");
                }
                for &byte in b"acgtnN&" {
                    assert!(by_byte[usize::from(byte)], "{byte}");
                }
                assert!(!by_byte[usize::from(b'R')]);
            }
        }

        /// The matrix of the minus-strand counterexample at `xdrop`:
        /// the default matrix with the counterexample's ACGT
        /// block written over its own (A/A scores 1048576, A/G and G/A 0).
        fn minus_strand_sub_mat(xdrop: i32) -> Vec<i32> {
            let mut m = build_sub_mat("", xdrop, None).unwrap();
            let rows = [
                [1048576, -1000, 0, -1000],
                [-1000, 1, -1000, -1000],
                [0, -1000, 1, -1000],
                [-1000, -1000, -1000, 1],
            ];
            for (i, row) in rows.iter().enumerate() {
                for (j, s) in row.iter().enumerate() {
                    m[i * NUC + j] = *s;
                }
            }
            m
        }

        /// Every byte `query_ends_by_byte` calls an end
        /// ends on both strands: every score of its class column and of
        /// its complement's class column (the complement taken through
        /// the real `reverse_complement`, the columns read from the
        /// matrix directly) is below `-xdrop`.
        #[test]
        fn query_ends_by_byte_ends_both_columns_for_every_byte() {
            let check = |sub: &[i32], xdrop: i32, what: &str| {
                let (_, query_ends) = ends_walk(sub, xdrop);
                let by_byte = query_ends_by_byte(&query_ends);
                for byte in 0..=u8::MAX {
                    if !by_byte[usize::from(byte)] {
                        continue;
                    }
                    let (complement, _) = crate::sequence::reverse_complement(&[byte], &[], 1);
                    for column_byte in [byte, complement[0]] {
                        let column = usize::from(encode(&[column_byte])[0]);
                        for r in 0..NUC {
                            let s = sub[r * NUC + column];
                            assert!(
                                i64::from(s) < -i64::from(xdrop),
                                "{what} xdrop {xdrop}: byte {byte} ({}) column {column} row {r} scores {s}",
                                byte as char
                            );
                        }
                    }
                }
            };
            check(&build_sub_mat("", 910, None).unwrap(), 910, "default");
            check(&build_sub_mat("", 1000, None).unwrap(), 1000, "default");
            check(&minus_strand_sub_mat(10), 10, "minus-strand");
            // Each `--ambiguous` setting the crate has (the sieve tests'
            // list, plus the spelled-out triplet the CLI tests use), with
            // the default matrix, at the three X-drops.
            for ambiguous in [
                "",
                "n",
                "iupac",
                "n,10,20",
                "iupac,200,10",
                "n,-5,20",
                "iupac,0,0",
            ] {
                for xdrop in [10, 910, 100_000] {
                    check(
                        &build_sub_mat(ambiguous, xdrop, None).unwrap(),
                        xdrop,
                        ambiguous,
                    );
                }
            }
            let (_, query) = ends_walk(&minus_strand_sub_mat(10), 10);
            let by_byte = query_ends_by_byte(&query);
            assert!(!by_byte[usize::from(b'U')], "minus-strand at 10: U");
            assert!(!by_byte[usize::from(b'T')], "minus-strand at 10: T");
            assert!(by_byte[usize::from(b't')], "minus-strand at 10: t");
            let sub = build_sub_mat("", 910, None).unwrap();
            let (_, query) = ends_walk(&sub, 910);
            let by_byte = query_ends_by_byte(&query);
            for byte in [b'N', b'n', b'a', b'&'] {
                assert!(
                    by_byte[usize::from(byte)],
                    "default at 910: {}",
                    byte as char
                );
            }
            assert!(!by_byte[usize::from(b'A')], "default at 910: A");
        }

        /// The minus-strand query's longest stretch is 4107 under
        /// the query byte table; under the `ends_by_byte` table it is 6,
        /// because the 4097 `U`s count as ends in that table.
        #[test]
        fn longest_stretch_of_minus_strand_query_is_4107_with_query_table_and_6_with_ends_by_byte()
        {
            let (_, query) = ends_walk(&minus_strand_sub_mat(10), 10);
            let mut bytes = b"TTTTTA".to_vec();
            bytes.extend([b'U'; 4097]);
            bytes.extend(b"GGGGttttt");
            assert_eq!(
                longest_stretch_of(&[&bytes], &query_ends_by_byte(&query), 4, STRETCH_PIECE),
                4107
            );
            assert_eq!(
                longest_stretch_of(&[&bytes], &ends_by_byte(&query), 4, STRETCH_PIECE),
                6,
                "the ends_by_byte table counts the U's as ends"
            );
        }

        /// The raw-record scan over records agrees
        /// with the class-level scan of the encoded record, whatever the
        /// thread count and piece size.
        #[test]
        fn longest_stretch_of_matches_longest_stretch() {
            let sub = build_sub_mat("", 910, None).unwrap();
            let (reference, query) = ends_walk(&sub, 910);
            // Mixed case, with `N`s, from this module's own generator.
            let pool: &[u8] = b"ACGTACGTACGTacgtnNR";
            let mut rng = Rng(1_290_001);
            let record: Vec<u8> = (0..10_000)
                .map(|_| pool[rng.below(pool.len() as u64) as usize])
                .collect();
            for ends in [reference, query] {
                let by_byte = ends_by_byte(&ends);
                let want = longest_stretch(&encode(&record), &ends, 1);
                for threads in [1usize, 2, 3, 7, 64] {
                    for piece in [1usize, 2, 3, 7, 1000, record.len() + 1] {
                        assert_eq!(
                            longest_stretch_of(&[&record], &by_byte, threads, piece),
                            want,
                            "threads {threads} piece {piece}"
                        );
                    }
                }
            }
        }

        /// Runs are never joined across records,
        /// and empty input stretches to nothing.
        #[test]
        fn longest_stretch_of_never_joins_records() {
            let sub = build_sub_mat("", 910, None).unwrap();
            let (reference, _) = ends_walk(&sub, 910);
            let by_byte = ends_by_byte(&reference);
            let two: [&[u8]; 2] = [b"ACGT", b"ACGT"];
            assert_eq!(longest_stretch_of(&two, &by_byte, 4, 2), 4);
            let one: [&[u8]; 1] = [b"ACGTacgtACGTAC"];
            assert_eq!(longest_stretch_of(&one, &by_byte, 3, 3), 6);
            let none: &[&[u8]] = &[];
            assert_eq!(longest_stretch_of(none, &by_byte, 8, STRETCH_PIECE), 0);
            let empties: [&[u8]; 3] = [b"", b"", b""];
            assert_eq!(longest_stretch_of(&empties, &by_byte, 8, STRETCH_PIECE), 0);
            assert_eq!(longest_stretch_of(&empties, &by_byte, 8, 1), 0);
        }

        /// Over many small records the answer is
        /// the largest single-record stretch, at 8 threads.
        #[test]
        fn longest_stretch_of_many_records_is_the_largest_single() {
            let sub = build_sub_mat("", 910, None).unwrap();
            let (reference, _) = ends_walk(&sub, 910);
            let by_byte = ends_by_byte(&reference);
            let pool: &[u8] = b"ACGTACGTACGTacgtnNR";
            let mut rng = Rng(1_290_002);
            let records: Vec<Vec<u8>> = (0..10_000)
                .map(|_| {
                    let len = rng.below(51) as usize;
                    (0..len)
                        .map(|_| pool[rng.below(pool.len() as u64) as usize])
                        .collect()
                })
                .collect();
            let want = records
                .iter()
                .map(|r| longest_stretch(&encode(r), &reference, 1))
                .max()
                .unwrap_or(0);
            let refs: Vec<&[u8]> = records.iter().map(|r| r.as_slice()).collect();
            assert_eq!(longest_stretch_of(&refs, &by_byte, 8, STRETCH_PIECE), want);
            assert_eq!(longest_stretch_of(&refs, &by_byte, 8, 7), want);
        }

        /// 1 GiB as 24 records, scanned at every
        /// available thread. The expected stretch is the known cyclic run
        /// length of the repeated 1 MiB block: the longest run of the
        /// doubled block (every record holds many whole repetitions, so
        /// its longest run is that cyclic run).
        #[test]
        #[ignore = "scans one gigabyte on the host"]
        fn longest_stretch_of_one_gigabyte() {
            let sub = build_sub_mat("", 910, None).unwrap();
            let (reference, _) = ends_walk(&sub, 910);
            let by_byte = ends_by_byte(&reference);
            let pool: &[u8] = b"ACGTACGTACGTacgtnNR";
            let mut rng = Rng(1_290_003);
            let block: Vec<u8> = (0..(1 << 20))
                .map(|_| pool[rng.below(pool.len() as u64) as usize])
                .collect();
            let mut doubled = Vec::with_capacity(2 * block.len());
            doubled.extend_from_slice(&block);
            doubled.extend_from_slice(&block);
            let want = longest_stretch(&encode(&doubled), &reference, 1);
            let mut buf = vec![0u8; 1 << 30];
            for chunk in buf.chunks_mut(block.len()) {
                chunk.copy_from_slice(&block[..chunk.len()]);
            }
            let mut records: Vec<&[u8]> = Vec::with_capacity(24);
            let mut start = 0usize;
            for i in 0..24 {
                let len = (1 << 30) / 24 + usize::from(i < (1 << 30) % 24);
                records.push(&buf[start..start + len]);
                start += len;
            }
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            let t = std::time::Instant::now();
            let got = longest_stretch_of(&records, &by_byte, threads, STRETCH_PIECE);
            eprintln!("elapsed_ms={} threads={}", t.elapsed().as_millis(), threads);
            assert_eq!(got, want);
        }

        /// The merged-block bound at its border, in `i128`.
        #[test]
        fn merge_cannot_wrap_at_the_border() {
            // The product exactly `i32::MAX`, and one more.
            assert!(merge_cannot_wrap(1, i32::MAX as u64, u64::MAX));
            assert!(!merge_cannot_wrap(1, i32::MAX as u64 + 1, u64::MAX));
            assert!(merge_cannot_wrap(i32::MAX, 1, 9));
            assert!(!merge_cannot_wrap(i32::MAX, 2, 2));
            // No positive largest score merges whatever the stretches.
            assert!(merge_cannot_wrap(0, u64::MAX, u64::MAX));
            assert!(merge_cannot_wrap(-7, u64::MAX, u64::MAX));
            // No overflow at the extremes.
            assert!(!merge_cannot_wrap(i32::MAX, u64::MAX, u64::MAX));
            // The default case: 100 over hg38's and mm39's stretches.
            assert!(merge_cannot_wrap(100, 52_969, 114_125));
        }

        /// The gathered knob, as a pure
        /// function, with its whole strings.
        #[test]
        fn gathered_knob_is_pure_and_named() {
            assert_eq!(crate::gpu::join::gathered_checked(None), Ok(None));
            assert_eq!(crate::gpu::join::gathered_checked(Some(1)), Ok(Some(1)));
            assert_eq!(
                crate::gpu::join::gathered_checked(Some(1 << 26)),
                Ok(Some(1 << 26))
            );
            assert_eq!(
                crate::gpu::join::gathered_checked(Some((1 << 26) + 1)),
                Err(
                    "HSPZ_JOIN_GATHERED=67108865 is above 67108864, the most this build takes"
                        .to_string()
                )
            );
            assert_eq!(
                crate::gpu::join::gathered_checked(Some(u32::MAX)),
                Err(
                    "HSPZ_JOIN_GATHERED=4294967295 is above 67108864, the most this build takes"
                        .to_string()
                )
            );
        }
    }
}
