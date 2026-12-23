// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! The workers of a merged join share the query, not the reference.
//!
//! Every worker holds the whole reference of a group and joins a share of the
//! query's chunks. A chunk's HSPs do not depend on the other chunks, so what the workers
//! find for a slot of the query is, put together in their order, what one worker finds.

use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::Mutex;

/// The query of a group, slot after slot and each slot's minus strand behind its plus
/// strand, cut into contiguous shares of equal length, one a worker. A chunk is in the
/// share in which it begins. The last chunk of a LASTZ interval holds the first position of
/// the next interval too (`gpu::join::Ranges`): where a share ends between the two, both
/// workers seed that position, as both chunks need it, and it is counted twice.
pub(crate) struct Shares {
    /// Where each slot begins, and the end of the last one.
    starts: Vec<u64>,
    workers: usize,
}

impl Shares {
    /// `lens` are the slots' lengths. A slot without a base counts as one, so that a
    /// worker has it.
    pub(crate) fn new(lens: &[u64], workers: usize) -> Self {
        let mut starts = Vec::with_capacity(lens.len() + 1);
        let mut at = 0;
        starts.push(at);
        for &len in lens {
            at += 2 * len.max(1);
            starts.push(at);
        }
        Self {
            starts,
            workers: workers.max(1),
        }
    }

    pub(crate) fn workers(&self) -> usize {
        self.workers
    }

    /// The worker whose share holds `position`. It does not fall where the position grows.
    fn worker_at(&self, position: u64) -> usize {
        let total = self.starts[self.starts.len() - 1];
        (u128::from(position) * self.workers as u128 / u128::from(total)) as usize
    }

    /// The workers that have a part of `slot`, if only in between two of its chunks.
    pub(crate) fn workers_of(&self, slot: usize) -> RangeInclusive<usize> {
        self.worker_at(self.starts[slot])..=self.worker_at(self.starts[slot + 1] - 1)
    }

    /// The worker that joins the chunk of `slot` which begins at `start` of a strand.
    pub(crate) fn worker_of(&self, slot: usize, rev: bool, start: u32) -> usize {
        let len = (self.starts[slot + 1] - self.starts[slot]) / 2;
        let strand = if rev { len } else { 0 };
        self.worker_at(self.starts[slot] + strand + u64::from(start).min(len - 1))
    }
}

/// What the first of `users` threads to ask for it makes, for all of them. It is kept here
/// until each of them has asked once.
pub(crate) struct Shared<T> {
    users: usize,
    made: Mutex<(Option<Result<T, String>>, usize)>,
}

impl<T: Clone> Shared<T> {
    pub(crate) fn new(users: usize) -> Self {
        Self {
            users,
            made: Mutex::new((None, 0)),
        }
    }

    pub(crate) fn get(&self, make: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        let mut made = self
            .made
            .lock()
            .map_err(|_| "a thread that made the tables of a group panicked")?;
        let got = made.0.get_or_insert_with(make).clone();
        made.1 += 1;
        if made.1 >= self.users {
            made.0 = None;
        }
        got
    }
}

/// What the workers found for the slots of which a part is still missing.
#[allow(clippy::type_complexity)]
pub(crate) struct Parts<P> {
    open: Mutex<HashMap<(usize, usize), Vec<(usize, P)>>>,
}

impl<P> Parts<P> {
    pub(crate) fn new() -> Self {
        Self {
            open: Mutex::new(HashMap::new()),
        }
    }

    /// Takes `worker`'s part of `slot`, which `of` workers have a part of, for the group
    /// that begins with the reference block `bin`. The last of them gets all parts, in the
    /// workers' order.
    pub(crate) fn hand_in(
        &self,
        (bin, slot): (usize, usize),
        worker: usize,
        of: usize,
        part: P,
    ) -> Result<Option<Vec<P>>, String> {
        let mut open = self
            .open
            .lock()
            .map_err(|_| "a worker panicked as it handed in its part of the query")?;
        let parts = open.entry((bin, slot)).or_default();
        if parts.iter().any(|&(w, _)| w == worker) || parts.len() >= of {
            return Err(format!(
                "internal: worker {worker} handed in query slot {slot} of reference block {bin} \
                 twice, or one of more than {of}"
            ));
        }
        parts.push((worker, part));
        if parts.len() < of {
            return Ok(None);
        }
        let mut parts = open.remove(&(bin, slot)).unwrap_or_default();
        drop(open);
        parts.sort_by_key(|&(worker, _)| worker);
        Ok(Some(parts.into_iter().map(|(_, part)| part).collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::{Parts, Shared, Shares};

    /// In the order in which one worker takes the chunks, the workers ascend, every one of
    /// them has about as many bases as the others, and the chunks of a slot are those of
    /// the workers that are said to have a part of it.
    #[test]
    fn shares_are_contiguous_and_even() {
        let chunk = 1_000u32;
        for lens in [
            &[50_000u64, 49_500, 70_300, 12_001][..],
            &[1],
            &[1, 1, 0],
            &[0, 90_000, 0, 0],
            &[3_000_000_000, 3_500_000_000],
        ] {
            let step = if lens[0] > 1 << 31 {
                100_000_000
            } else {
                chunk
            };
            for workers in [1usize, 2, 3, 4, 7, 8, 64] {
                let shares = Shares::new(lens, workers);
                assert_eq!(shares.workers(), workers);
                let (mut last, mut load) = (0, vec![0u64; workers]);
                for (slot, &len) in lens.iter().enumerate() {
                    let of = shares.workers_of(slot);
                    assert!(*of.start() <= *of.end() && *of.end() < workers);
                    // With more workers than bases some have no part of any slot.
                    let next = *of.start() == last || *of.start() == last + 1;
                    assert!(
                        next || *of.start() > last && workers > 6,
                        "{lens:?} {workers}"
                    );
                    let mut seen = vec![];
                    for rev in [false, true] {
                        for start in (0..len).step_by(step as usize) {
                            let worker = shares.worker_of(slot, rev, start as u32);
                            assert!(worker >= last && of.contains(&worker), "{lens:?} {workers}");
                            last = worker;
                            load[worker] += (len - start).min(u64::from(step));
                            seen.push(worker);
                        }
                    }
                    // Behind the last base, where an interval's last chunk may begin.
                    assert!(of.contains(&shares.worker_of(slot, true, u32::MAX)));
                    last = *of.end();
                }
                let total: u64 = lens.iter().map(|l| 2 * l).sum();
                // Every worker has a share, unless there are more of them than bases.
                assert!(last == workers - 1 || total < workers as u64);
                assert_eq!(load.iter().sum::<u64>(), total);
                for l in load {
                    assert!(
                        l.abs_diff(total / workers as u64) <= u64::from(step),
                        "{lens:?} {workers}: {l}"
                    );
                }
            }
        }
    }

    #[test]
    fn made_once_and_kept_until_all_have_it() {
        let shared = Shared::new(3);
        let made = std::sync::atomic::AtomicUsize::new(0);
        let get = || {
            shared.get(|| {
                made.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(std::sync::Arc::new(7))
            })
        };
        let first = get().unwrap();
        // Here, and in `shared`.
        assert_eq!(std::sync::Arc::strong_count(&first), 2);
        let others: Vec<_> = std::thread::scope(|scope| {
            let both = [scope.spawn(get), scope.spawn(get)];
            both.map(|t| t.join().unwrap().unwrap()).into()
        });
        assert_eq!(made.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(std::sync::Arc::strong_count(&first), 1 + others.len());
        // A failure is everyone's.
        let failed = Shared::<u32>::new(2);
        assert_eq!(failed.get(|| Err("no".into())), Err("no".to_string()));
        assert_eq!(failed.get(|| Ok(1)), Err("no".to_string()));
    }

    #[test]
    fn the_last_part_brings_all_in_order() {
        let parts = Parts::new();
        assert_eq!(parts.hand_in((0, 5), 3, 3, "c"), Ok(None));
        assert_eq!(
            parts.hand_in((2, 5), 1, 1, "other group"),
            Ok(Some(vec!["other group"]))
        );
        assert_eq!(parts.hand_in((0, 4), 1, 2, "other slot"), Ok(None));
        assert_eq!(parts.hand_in((0, 5), 1, 3, "a"), Ok(None));
        assert!(parts.hand_in((0, 5), 1, 3, "again").is_err());
        assert_eq!(
            parts.hand_in((0, 5), 2, 3, "b"),
            Ok(Some(vec!["a", "b", "c"]))
        );
    }
}
