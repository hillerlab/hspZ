// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! The lossless join's first test as matrix products.
//!
//! [`super::proof::undecided`] looks at one pair of entries a lane. An SM of an
//! A100 also multiplies a 16 x 128 with a 128 x 8 matrix of bits in one clock:
//! for each of 128 pairs the number of bits that both of two 128-bit vectors
//! have, added to a number per pair. This module has the vectors that make such
//! counts a test, and the test.
//!
//! EXACT in the sense of `gpu::proof`: what it decides cannot pass the score
//! gate, so it never changes an output.
//!
//! # What is counted
//!
//! An entry's word of 32 bases becomes four planes, one per base, or two, one
//! for A and G and one for C and T. Two entries' planes have one bit in common
//! for every match, or for every pair that is no transversion. So everything is
//! counted in gains, and what a query entry does not have (a field that is
//! shorter than its place, a place that is nobody's) is 0 in its vectors alone.
//!
//! # The bound
//!
//! Both questions of `gpu::proof`, each over the same 128 bases:
//!
//! * **Has a side's walk ended?** A strong match (C, G) gets 26 points, a weak
//!   one 25, a transition 10, a transversion none. `Gains::new` finds the least
//!   worth of a point with which no pair scores more than its points say, less
//!   the same for every base; then the sum over the side bounds its score, and a
//!   side that has fallen by more than the X-drop has ended.
//! * **How good can the best prefix be?** In matches, over blocks of 16 bases,
//!   from the outermost block inwards: `g = max(0, g + matches of the block
//!   behind - transversions of this one)` is what it can gain beyond this block,
//!   as a match scores `um` at most, a transition nothing and a transversion
//!   `-um` at most. Stopping inside a block gains its matches, all of them
//!   first. The 0 is the lowest number of 32 bits here, at which an addition of
//!   the card can stop.

use super::context::sides;
use super::proof::{Pair, Scores};

/// Vectors of an entry.
pub const VECTORS: usize = 16;
/// The ends' vectors of the right and of the left side, four each: the planes of
/// the 32 outer bases; those of the bases between them and the seed; both words'
/// classes; and their strong bases.
const RIGHT: usize = 0;
const LEFT: usize = 4;
/// The best prefix's: a block's planes and the classes of the one before it,
/// from the outermost inwards.
const RIGHT_STEPS: usize = 8;
const LEFT_STEPS: usize = 11;
/// The planes of the seed's free bases and of the block right of the seed.
const LAST: usize = 15;

/// Points of a strong match, a weak one and a transition.
const STRONG: i64 = 26;
const WEAK: i64 = 25;
const TRANSITION: i64 = 10;

/// The lowest number of an accumulator: no gain.
pub const NONE: i32 = i32::MIN;

/// Which 32 of a vector's 128 bits a lane holds: the planes of A, C, G or T for
/// lanes 0 to 3 of every four.
#[derive(Clone, Copy)]
pub struct Piece {
    /// All bits for A and C, the first two pieces.
    first: u32,
    /// All bits for A and G, the even ones.
    even: u32,
}

impl Piece {
    #[inline(always)]
    pub fn of(lane: u32) -> Self {
        Self {
            first: if lane & 2 == 0 { !0 } else { 0 },
            even: if lane & 1 == 0 { !0 } else { 0 },
        }
    }
}

#[inline(always)]
fn pick(mask: u32, a: u32, b: u32) -> u32 {
    (a & mask) | (b & !mask)
}

const LOW: u32 = 0xFFFF;
const HIGH: u32 = 0xFFFF_0000;

/// A piece of each of an entry's vectors. `left` is how many bases the near word
/// holds left of the seed.
#[inline(always)]
pub fn vectors(inner: Pair, outer: Pair, left: u32, p: Piece) -> [u32; VECTORS] {
    // The bases between seed and outer word, 32 at most on either side, in one
    // word: on the right the near ones below the far ones, on the left above.
    let beside = |near: u32, far: u32| (pick(LOW, near >> left, far), pick(LOW, far, near << 16));
    let (near, far) = (inner.a, inner.b);
    let (right_hi, left_hi) = beside(near as u32, far as u32);
    let (right_lo, left_lo) = beside((near >> 32) as u32, (far >> 32) as u32);
    // The class plane of a word, which also begins its base plane.
    let planes = |hi: u32, lo: u32| {
        let class = lo ^ p.even;
        (class, (hi ^ p.first) & class)
    };
    let (outer_right_hi, outer_left_hi) = (outer.b as u32, outer.a as u32);
    let (rc, r) = planes(outer_right_hi, (outer.b >> 32) as u32);
    let (uc, u) = planes(right_hi, right_lo);
    let (lc, l) = planes(outer_left_hi, (outer.a >> 32) as u32);
    let (vc, v) = planes(left_hi, left_lo);
    let (nc, n) = planes(near as u32, (near >> 32) as u32);
    // The first two pieces for the outer word, the others for the inner one:
    // A or G, C or T; and C, G.
    let classes = |a: u32, b: u32| pick(p.first, a, b);
    let strong = |a: u32, b: u32, class: u32| (pick(p.first, a, b) ^ p.even) & !class;
    let (right, left) = (classes(rc, uc), classes(lc, vc));
    [
        r,
        u,
        right,
        strong(outer_right_hi, right_hi, right),
        l,
        v,
        left,
        strong(outer_left_hi, left_hi, left),
        // The right side's low bits are near the seed, the left side's high ones.
        pick(HIGH, r, rc),
        pick(LOW, r, uc),
        pick(HIGH, u, uc),
        pick(LOW, l, lc),
        pick(HIGH, l, vc),
        pick(LOW, v, vc),
        pick(HIGH, v, nc >> 16),
        pick(LOW, u, n),
    ]
}

/// [`vectors`] of a query entry, which has the bits of bases alone and a class
/// once (the pieces for G and T have it as well). They are 0 without an entry.
#[inline(always)]
pub fn own(
    entry: bool,
    mut inner: Pair,
    mut outer: Pair,
    left: u32,
    right: u32,
    p: Piece,
) -> [u32; VECTORS] {
    if !entry {
        // Every plane of this word is 0.
        let word = p.even as u64 | (p.even as u64) << 32;
        inner = Pair { a: word, b: word };
        outer = inner;
    }
    let v = vectors(inner, outer, left, p);
    let m = masks(left, right, p);
    [
        v[0] & m[0],
        v[1] & m[1],
        v[2] & m[2],
        v[3] & m[3],
        v[4] & m[4],
        v[5] & m[5],
        v[6] & m[6],
        v[7] & m[7],
        v[8] & m[8],
        v[9] & m[9],
        v[10] & m[10],
        v[11] & m[11],
        v[12] & m[12],
        v[13] & m[13],
        v[14] & m[14],
        v[15] & m[15],
    ]
}

#[inline(always)]
fn masks(left: u32, right: u32, p: Piece) -> [u32; VECTORS] {
    let inner_right = HIGH | ((1 << right) - 1);
    let inner_left = LOW | (((1 << left) - 1) << 16);
    // The free bases lie above both fields of the near word.
    let free = !(((1u64 << (left + right)) - 1) as u32);
    let once = p.first;
    [
        !0,
        inner_right,
        once | inner_right,
        once | inner_right,
        !0,
        inner_left,
        once | inner_left,
        once | inner_left,
        HIGH | once,
        LOW | once,
        HIGH | (once & inner_right),
        LOW | once,
        HIGH | once,
        LOW | (once & inner_left),
        (HIGH & inner_left) | (once & (free >> 16)),
        (LOW & inner_right) | free,
    ]
}

/// What the test needs beside the vectors, for one seed and one scoring matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gains {
    /// Bases of the near word left and right of the seed, and the free ones.
    pub left: u32,
    pub right: u32,
    pub free: u32,
    /// Where a side's points start, so that their sum is negative if it has
    /// ended.
    right_start: i32,
    left_start: i32,
    /// The score of a match at most.
    um: i32,
}

impl Gains {
    /// None where the bound does not hold: if a transversion may cost less than
    /// a match gains, if a transition may cost more, or if the seed has more free
    /// bases than fit beside the block they share a vector with (and one more is
    /// taken away at once: [`decided`]). Nor where it can decide nothing, because
    /// a side that has no match at all goes on: what has no entry is such a side.
    pub fn new(free: u32, s: &Scores, xdrop: i32) -> Option<Self> {
        let (left, right) = sides(free);
        if free.count_ones() > 15 || s.um < 1 || s.uti > 0 || s.utv > -s.um || s.uti < -s.um {
            return None;
        }
        let worst = -i64::from(s.utv);
        // The worth of a point as a fraction: the least one that bounds all.
        let over = |score: i32| i64::from(score) + worst;
        let (worth, of) = [(s.um, STRONG), (s.um_at, WEAK), (s.uti, TRANSITION)]
            .map(|(score, points)| (over(score), points))
            .into_iter()
            .reduce(|a, b| if a.0 * b.1 >= b.0 * a.1 { a } else { b })
            .expect("three classes");
        // A side has ended if points * worth < bases * worst - xdrop.
        let start = |bases: u32| {
            let fall = i64::from(bases) * worst - i64::from(xdrop);
            let most = (fall * of - 1).div_euclid(worth);
            i32::try_from(-(most + 1)).ok()
        };
        let (right_start, left_start) = (start(48 + right)?, start(48 + left)?);
        (right_start < 0 && left_start < 0).then_some(Self {
            left,
            right,
            free: free.count_ones(),
            right_start,
            left_start,
            um: s.um,
        })
    }

    /// What the gains of a pair start with, so that they are negative if it stays
    /// below the threshold: `seed` is the score of the seed's care bases, the one
    /// that is a transition included.
    ///
    /// One match more than needed makes up for the prefixes that end before that
    /// transition: [`decided`] counts one for every pair that goes no further
    /// left than the seed.
    #[inline(always)]
    pub fn short_of(&self, seed: i32, keep: i32) -> i32 {
        let lacks = keep - seed;
        let need = if lacks <= 0 {
            0
        } else {
            (lacks as u32).div_ceil(self.um as u32) as i32
        };
        1 - need
    }
}

/// Whether four pairs are proven to stay below the gate's threshold: a negative
/// number each if so. `short` is [`Gains::short_of`] of each pair's seed,
/// `add(n, i)` adds to `n` what the pairs' vectors `i` have in common, and
/// `clip(n, k)` takes `k` away, but never goes below [`NONE`].
#[inline(always)]
pub fn decided(
    g: &Gains,
    short: [i32; 4],
    add: impl Fn([i32; 4], usize) -> [i32; 4],
    clip: impl Fn([i32; 4], u32) -> [i32; 4],
) -> [i32; 4] {
    let side = |start: i32, at: usize| {
        let matches = add(add([0; 4], at), at + 1);
        // On top of them, the matches once more and the transitions.
        let both = add(matches, at + 2);
        // So a match gets 25 points and a transition 10; then a strong match 1 more.
        let points = |k: usize| 5 * (matches[k] + 2 * both[k]) + start;
        add([points(0), points(1), points(2), points(3)], at + 3)
    };
    let right = side(g.right_start, RIGHT);
    let left = side(g.left_start, LEFT);

    let step = |n: [i32; 4], at: usize, bases: u32| clip(add(n, at), bases);
    let mut a = step([NONE; 4], RIGHT_STEPS, 16);
    a = step(a, RIGHT_STEPS + 1, 16);
    a = step(a, RIGHT_STEPS + 2, g.right);
    let mut b = step([NONE; 4], LEFT_STEPS, 16);
    b = step(b, LEFT_STEPS + 1, 16);
    b = step(b, LEFT_STEPS + 2, g.left);
    b = step(b, LEFT_STEPS + 3, g.free + 1);
    // Twice the lowest number is 0.
    let sum = |k: usize| a[k].wrapping_add(b[k]).wrapping_add(short[k]);
    let gain = add([sum(0), sum(1), sum(2), sum(3)], LAST);

    let all = |k: usize| gain[k] & right[k] & left[k];
    [all(0), all(1), all(2), all(3)]
}

/// Reference entries of a batch: the columns of a product.
pub const BATCH: u32 = 8;

/// The query entry (of 32) and the reference entry (of a batch) that a lane's
/// answer `i` is about. A lane gets eight a batch: the four of the product with
/// the first 16 query entries, then those with the other 16. A product's are for
/// its rows `lane / 4` and `lane / 4 + 8`, two columns each.
///
/// What goes into a product lies alike: the lane's piece, `lane % 4`, of rows
/// `lane / 4` and `lane / 4 + 8` and of column `lane / 4`.
#[inline(always)]
pub fn place(lane: u32, i: u32) -> (u32, u32) {
    ((lane >> 2) | ((i & 6) << 2), 2 * (lane & 3) + (i & 1))
}

/// The answers of a batch that has `n` reference entries, the first one in the
/// highest of eight bits.
#[inline(always)]
pub fn within(lane: u32, n: u32) -> u32 {
    let column = 2 * (lane & 3);
    let even = if column < n { 0xAA } else { 0 };
    let odd = if column + 1 < n { 0x55 } else { 0 };
    even | odd
}

/// A lane's four of the 16 bytes of a column, of which the first `k` are 1.
#[inline(always)]
#[cfg(any(test, feature = "join-matrix-native"))]
pub fn ones(lane: u32, k: u32) -> u32 {
    if k >= 16 {
        return 0x0101_0101;
    }
    let from = 4 * (lane & 3);
    if k <= from {
        0
    } else if k - from >= 4 {
        0x0101_0101
    } else {
        0x0101_0101 & ((1 << (8 * (k - from))) - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::proof::{Hit, care_score, property};

    type Entry = (Pair, Pair);

    /// What the card's products come to for one pair of entries.
    fn proven(g: &Gains, reference: Entry, query: Entry, short: i32) -> bool {
        let pieces = [0, 1, 2, 3].map(|lane| {
            let p = Piece::of(lane);
            let own = |entry| own(entry, query.0, query.1, g.left, g.right, p);
            assert_eq!(own(false), [0; VECTORS]);
            (own(true), vectors(reference.0, reference.1, g.left, p))
        });
        let add = |n: [i32; 4], i: usize| {
            let common: u32 = pieces.iter().map(|(a, b)| (a[i] & b[i]).count_ones()).sum();
            n.map(|n| n.wrapping_add(common as i32))
        };
        let clip = |n: [i32; 4], k: u32| n.map(|n| n.saturating_sub(k as i32));
        let all = decided(g, [short, short - 1, short + 1, short], add, clip);
        // Every pair has its own place in the threshold.
        assert!(all[0] == all[3] && (all[1] < 0 || all[0] >= 0) && (all[0] < 0 || all[2] >= 0));
        all[0] < 0
    }

    /// The module's description, base by base: the codes of both entries' bases
    /// right of the seed and left of it, from the seed outwards, and the free
    /// ones.
    struct Plain {
        right: Vec<(u32, u32)>,
        left: Vec<(u32, u32)>,
        free: Vec<(u32, u32)>,
    }

    impl Plain {
        fn new(g: &Gains, reference: Entry, query: Entry) -> Self {
            let code = |w: u64, k: u32| ((w >> k & 1) << 1 | w >> (32 + k) & 1) as u32;
            let pairs = |a: u64, b: u64, of: Vec<u32>| -> Vec<(u32, u32)> {
                of.into_iter().map(|k| (code(a, k), code(b, k))).collect()
            };
            let (x, y) = (reference, query);
            let mut right = pairs(x.0.a, y.0.a, (g.left..g.left + g.right).collect());
            right.extend(pairs(x.0.b, y.0.b, (16..32).collect()));
            right.extend(pairs(x.1.b, y.1.b, (0..32).collect()));
            let mut left = pairs(x.0.a, y.0.a, (0..g.left).rev().collect());
            left.extend(pairs(x.0.b, y.0.b, (0..16).rev().collect()));
            left.extend(pairs(x.1.a, y.1.a, (0..32).rev().collect()));
            let free = pairs(x.0.a, y.0.a, (g.left + g.right..32).collect());
            Self { right, left, free }
        }

        /// Matches, weak matches, transitions and transversions.
        fn classes(pairs: &[(u32, u32)]) -> [i64; 4] {
            pairs.iter().fold([0; 4], |mut n, &(a, b)| {
                n[match a ^ b {
                    0 if a == 1 || a == 2 => 0,
                    0 => 1,
                    2 => 2,
                    _ => 3,
                }] += 1;
                n
            })
        }

        fn ended(pairs: &[(u32, u32)], s: &Scores, xdrop: i32) -> bool {
            let [strong, weak, transitions, _] = Self::classes(pairs);
            let points = 26 * strong + 25 * weak + 10 * transitions;
            let worst = -i64::from(s.utv);
            // In 650ths, the least common multiple of the classes' points.
            let worth = (25 * (i64::from(s.um) + worst))
                .max(26 * (i64::from(s.um_at) + worst))
                .max(65 * (i64::from(s.uti) + worst));
            points * worth < 650 * (pairs.len() as i64 * worst - i64::from(xdrop))
        }

        /// The best prefix in matches, over blocks of 16 beyond the first.
        fn best(pairs: &[(u32, u32)], first: usize) -> i64 {
            let mut blocks = vec![&pairs[..first]];
            blocks.extend(pairs[first..].chunks(16));
            let (mut passed, mut best) = (0i64, 0i64);
            for b in blocks {
                let [strong, weak, _, transversions] = Self::classes(b);
                best = best.max(passed + strong + weak);
                passed += strong + weak - transversions;
            }
            best
        }

        fn proven(&self, g: &Gains, s: &Scores, seed: i32, xdrop: i32, keep: i32) -> bool {
            let [strong, weak, _, transversions] = Self::classes(&self.free);
            let left = (Self::best(&self.left, g.left as usize) - transversions).max(1);
            let gain = Self::best(&self.right, g.right as usize) + strong + weak + left;
            Self::ended(&self.right, s, xdrop)
                && Self::ended(&self.left, s, xdrop)
                && i64::from(seed) + gain * i64::from(s.um) < i64::from(keep)
        }
    }

    /// Over random hits: what the products decide is what the description says,
    /// and no hit that passes the gate is among it. Returns the hits that have
    /// the test, the proofs and the wrong ones, and how many of the hits that the
    /// second step of `gpu::proof` leaves this one proves.
    fn counts(cases: u64, seed: u64, tamper: fn(Scores) -> Scores) -> [u64; 4] {
        let mut n = [0u64; 4];
        property(cases, seed, tamper, &mut |h: &Hit| {
            let Some(g) = Gains::new(h.free, h.scores, h.xdrop) else {
                return;
            };
            let s = h.scores;
            let care = care_score(h.word, h.flip, h.care, s.weak, s.strong)
                + if h.flip != 0 { s.uti } else { 0 };
            let got = proven(&g, h.reference, h.query, g.short_of(care, h.keep));
            let plain = Plain::new(&g, h.reference, h.query);
            assert_eq!(got, plain.proven(&g, s, care, h.xdrop, h.keep), "{g:?}");
            n[0] += 1;
            n[1] += u64::from(got);
            n[2] += u64::from(got && h.passes);
            // It knows what a match of A or T scores less, the second step only
            // what either of two cases does.
            n[3] += u64::from(got && h.left && s.weaker() == s.um - s.um_at);
        });
        n
    }

    #[test]
    fn no_hit_that_passes_is_proven_away() {
        let [hits, proofs, wrong, finer] = counts(60_000, 11, |s| s);
        assert_eq!(wrong, 0);
        // The second step proves all that this one does where a match of A or T
        // costs it as much: what a join keeps does not depend on its first one
        // with the default scores.
        assert_eq!(finer, 0);
        assert!(hits > 1_000_000 && proofs * 12 > hits, "{proofs} of {hits}");
    }

    /// Any score of the bound that is too low is noticed.
    #[test]
    fn the_property_notices_a_wrong_bound() {
        type Change = (&'static str, fn(Scores) -> Scores);
        let changes: [Change; 3] = [
            ("match", |s| Scores { um: s.um - 1, ..s }),
            ("transition", |s| Scores {
                uti: s.uti - 1,
                ..s
            }),
            ("weak", |s| Scores {
                weak: s.weak - 1,
                ..s
            }),
        ];
        for (name, change) in changes {
            let [_, _, wrong, _] = counts(60_000, 1, change);
            assert!(wrong > 0, "{name}");
        }
    }

    /// A side whose points bound its score by exactly the X-drop goes on.
    #[test]
    fn a_side_ends_only_below_the_xdrop() {
        let s = Scores {
            um: 100,
            uti: -31,
            utv: -114,
            um_at: 91,
            utv_both: -123,
            weak: 91,
            strong: 100,
            margin: 0,
        };
        let free =
            super::super::context::free_positions(19, &[0, 1, 2, 4, 7, 8, 11, 13, 15, 16, 17, 18])
                .unwrap();
        // A transition is worth the most here: 83 for 10 points.
        for (bases, start) in [(61i64, 0), (60, 1)] {
            for xdrop in [340, 910, 911, 912, 913, 914, 915, 916, 917, 918, 1200, 6839] {
                let g = Gains::new(free, &s, xdrop).unwrap();
                let start = i64::from([g.right_start, g.left_start][start]);
                let fall = bases * 114 - i64::from(xdrop);
                for points in 0..=26 * bases {
                    assert_eq!(
                        points + start < 0,
                        points * 83 < 10 * fall,
                        "{xdrop} {points}"
                    );
                }
            }
        }
    }

    #[test]
    fn scores_without_the_bound_are_refused() {
        let s = Scores {
            um: 100,
            uti: -31,
            utv: -114,
            um_at: 91,
            utv_both: -123,
            weak: 91,
            strong: 100,
            margin: 0,
        };
        assert!(Gains::new(0xFE00_0000, &s, 910).is_some());
        for bad in [
            Scores { utv: -99, ..s },
            Scores { uti: -101, ..s },
            Scores { uti: 1, ..s },
            Scores {
                um: 0,
                utv: 0,
                uti: 0,
                ..s
            },
        ] {
            assert_eq!(Gains::new(0xFE00_0000, &bad, 910), None, "{bad:?}");
        }
        // 15 free bases and one more fit, 16 do not.
        assert!(Gains::new(0xFFFE_0000, &s, 910).is_some());
        assert_eq!(Gains::new(0xFFFF_0000, &s, 910), None);
    }

    /// What no entry is there for is decided, with every X-drop that has the test: at 60
    /// bases of 114 a side without a single match goes on.
    #[test]
    fn what_is_past_the_lists_end_is_decided() {
        let s = Scores {
            um: 100,
            uti: -31,
            utv: -114,
            um_at: 91,
            utv_both: -123,
            weak: 91,
            strong: 100,
            margin: 0,
        };
        let any = Pair {
            a: 0x0123_4567_89AB_CDEF,
            b: 0xFEDC_BA98_7654_3210,
        };
        for xdrop in [0, 910, 6000, 6839, 6840, 6953, 6954, 7000, 1_000_000] {
            let g = Gains::new(0xFE00_0000, &s, xdrop);
            assert_eq!(g.is_some(), xdrop < 6840, "{xdrop}");
            let Some(g) = g else { continue };
            let pieces = [0, 1, 2, 3].map(|lane| {
                let p = Piece::of(lane);
                (
                    own(false, any, any, g.left, g.right, p),
                    vectors(any, any, g.left, p),
                )
            });
            let add = |n: [i32; 4], i: usize| {
                let common: u32 = pieces.iter().map(|(a, b)| (a[i] & b[i]).count_ones()).sum();
                n.map(|n| n.wrapping_add(common as i32))
            };
            let clip = |n: [i32; 4], k: u32| n.map(|n| n.saturating_sub(k as i32));
            // What the kernel gives such a place instead of `Gains::short_of`.
            assert!(decided(&g, [!0; 4], add, clip).iter().all(|&n| n < 0));
        }
    }

    #[test]
    fn a_batch_s_answers_are_those_of_all_its_pairs() {
        let mut seen = [[0u32; BATCH as usize]; 32];
        for lane in 0..32 {
            for i in 0..8 {
                let (row, column) = place(lane, i);
                // Which product, which of its two rows here, which of two columns.
                assert_eq!(
                    (row / 16, row % 16 / 8, row % 8),
                    (i / 4, i / 2 % 2, lane / 4)
                );
                assert_eq!((column / 2, column % 2), (lane % 4, i % 2));
                seen[row as usize][column as usize] += 1;
                for n in 0..=BATCH {
                    assert_eq!(within(lane, n) >> (7 - i) & 1 != 0, column < n);
                }
            }
        }
        assert_eq!(seen, [[1; BATCH as usize]; 32]);
    }

    #[test]
    fn a_column_s_ones_are_as_many_as_asked_for() {
        for k in 0..=17u32 {
            for group in 0..8 {
                let bytes: Vec<u8> = (0..4)
                    .flat_map(|q| ones(4 * group + q, k).to_le_bytes())
                    .collect();
                let want: Vec<u8> = (0..16).map(|i| u8::from(i < k)).collect();
                assert_eq!(bytes, want, "{k}");
            }
        }
    }
}
