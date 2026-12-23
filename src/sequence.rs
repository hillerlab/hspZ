// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! FASTA, FASTA.gz and 2bit readers, and the concatenated buffer layout
//! KegAlign feeds to the GPU.
//!
//! Formats are detected by magic bytes (round 16) and decode to the same
//! packed representation, so the input format never changes the HSP hash.
//! KegAlign packs every record of a file into one buffer separated by a single
//! `&` byte, then hands the GPU a *block* of that buffer. The trailing `&` of
//! the last record is present in the buffer but excluded from the block length
//! (`main.cpp`: `seq_block_len--`), so the device never sees it.
//!
//! Coordinate conventions used throughout the port:
//!   * `Chr::start` is an offset into `Genome::buf` (block 0 starts at 0).
//!   * HSP coordinates out of the GPU are block-relative.
//!   * `.segments` coordinates are 1-based, chromosome-relative, inclusive at
//!     both ends (`segment_printer.cpp`).

use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Which reader a path needs.
///
/// Chosen from magic bytes, never from the extension: a `.fa` that is really
/// gzipped, or a `.2bit` named `.bin`, both still work. The extension only
/// improves error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Plain text.
    Fasta,
    /// Text compressed with `gzip` or `bgzip`.
    FastaGz,
    /// UCSC's 2bit, version 0 or 1.
    TwoBit,
}

impl Format {
    /// `2bit` magic is `0x1A412743` in the file's own byte order; gzip is
    /// `1f 8b`; anything else is treated as plain FASTA.
    pub fn detect(path: &Path) -> Result<Self, String> {
        let mut head = Vec::with_capacity(4);
        File::open(path)
            .and_then(|f| f.take(4).read_to_end(&mut head))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self::of(&head))
    }

    /// The same from a file's first bytes; four are enough.
    pub fn of(head: &[u8]) -> Self {
        if head.starts_with(&[0x43, 0x27, 0x41, 0x1A])
            || head.starts_with(&[0x1A, 0x41, 0x27, 0x43])
        {
            Format::TwoBit
        } else if head.starts_with(&[0x1f, 0x8b]) {
            Format::FastaGz
        } else {
            Format::Fasta
        }
    }

    /// Its name in reports.
    pub fn label(self) -> &'static str {
        match self {
            Format::Fasta => "fasta",
            Format::FastaGz => "fasta.gz",
            Format::TwoBit => "2bit",
        }
    }
}

/// Threads a 2bit file is read by, and a plain FASTA file is read by only
/// when `HSPZ_HOST_PARALLEL=1` (off by default; a plain FASTA is otherwise
/// read on one thread): the run's `--threads` once [`set_reader_threads`]
/// has been called, the machine's otherwise.
static READER_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Sets the thread count of later reads (`0` = the machine's).
pub fn set_reader_threads(threads: usize) {
    READER_THREADS.store(threads, Ordering::Relaxed);
}

/// Never more than 16: the decode is bound by memory, and a run reads its two
/// inputs at once.
pub fn reader_threads() -> usize {
    let n = match READER_THREADS.load(Ordering::Relaxed) {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    n.clamp(1, 16)
}

/// Bases per decode task: 1 MiB of packed input, 4 MiB of output.
pub const TWO_BIT_CHUNK: usize = 1 << 22;

/// The four bases of every packed byte: two bits per base, the first base in
/// the top bits, `T C A G` for 0 to 3 (UCSC `twoBit.c`).
const TWO_BIT_QUADS: [[u8; 4]; 256] = {
    let mut table = [[0u8; 4]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut k = 0;
        while k < 4 {
            table[byte][k] = b"TCAG"[(byte >> (6 - 2 * k)) & 3];
            k += 1;
        }
        byte += 1;
    }
    table
};

/// One block list of a 2bit record (its N runs or its soft-masked runs), left
/// in the file's bytes: `count` starts, then `count` sizes.
struct TwoBitBlocks<'a> {
    starts: &'a [u8],
    sizes: &'a [u8],
    big_endian: bool,
    /// Ascending and disjoint, which is what `faToTwoBit` writes: the blocks
    /// that reach a range are then found by bisection. Any other list is
    /// walked whole.
    ordered: bool,
}

impl TwoBitBlocks<'_> {
    fn len(&self) -> usize {
        self.starts.len() / 4
    }

    /// Block `i` as `start..end` in bases.
    fn get(&self, i: usize) -> (usize, usize) {
        let field = |bytes: &[u8]| {
            let word: [u8; 4] = bytes[4 * i..4 * i + 4].try_into().expect("four bytes");
            if self.big_endian {
                u32::from_be_bytes(word) as usize
            } else {
                u32::from_le_bytes(word) as usize
            }
        };
        let start = field(self.starts);
        (start, start + field(self.sizes))
    }

    /// Calls `f` with the part of every block that lies inside `a..b`, as
    /// offsets from `a`.
    fn each_in(&self, a: usize, b: usize, mut f: impl FnMut(usize, usize)) {
        let n = self.len();
        let mut first = 0;
        if self.ordered {
            let mut end = n;
            while first < end {
                let mid = first + (end - first) / 2;
                if self.get(mid).1 <= a {
                    first = mid + 1;
                } else {
                    end = mid;
                }
            }
        }
        for i in first..n {
            let (start, end) = self.get(i);
            if self.ordered && start >= b {
                break;
            }
            let (start, end) = (start.max(a), end.min(b));
            if start < end {
                f(start - a, end - a);
            }
        }
    }
}

/// One sequence of a 2bit file: its name, its length in bases, its two block
/// lists and its packed bases.
struct TwoBitRecord<'a> {
    name: String,
    len: usize,
    n_blocks: TwoBitBlocks<'a>,
    mask_blocks: TwoBitBlocks<'a>,
    dna: &'a [u8],
}

impl TwoBitRecord<'_> {
    /// Bases `a..a + out.len()` of this record (`a` a multiple of four):
    /// `T C A G` from the packed bytes, then `N` over the N blocks, then the
    /// soft-masked blocks in lower case, so an N inside one reads `n` — the
    /// order of UCSC's reader and of the `twobit` crate this replaced.
    fn decode(&self, a: usize, out: &mut [u8]) {
        let n = out.len();
        let packed = &self.dna[a / 4..];
        let mut quads = out.chunks_exact_mut(4);
        for (quad, &byte) in (&mut quads).zip(packed) {
            quad.copy_from_slice(&TWO_BIT_QUADS[byte as usize]);
        }
        let tail = quads.into_remainder();
        if !tail.is_empty() {
            let quad = TWO_BIT_QUADS[packed[n / 4] as usize];
            tail.copy_from_slice(&quad[..tail.len()]);
        }
        self.n_blocks.each_in(a, a + n, |s, e| out[s..e].fill(b'N'));
        self.mask_blocks
            .each_in(a, a + n, |s, e| out[s..e].make_ascii_lowercase());
    }
}

/// The sequences of a 2bit file held in memory, in the order of its index, not
/// yet decoded.
///
/// Versions 0 and 1 (64-bit offsets in the index, what `faToTwoBit -long`
/// writes for a file over 4 GiB) in either byte order. A sequence is read
/// through its own index entry, so two entries of one name stay two records.
fn index(data: &[u8]) -> Result<Vec<TwoBitRecord<'_>>, String> {
    let truncated = |what: &str| format!("truncated 2bit file ({what})");
    let bytes = |at: usize, len: usize, what: &str| -> Result<&[u8], String> {
        at.checked_add(len)
            .and_then(|end| data.get(at..end))
            .ok_or_else(|| truncated(what))
    };
    let big_endian = match bytes(0, 4, "signature")? {
        [0x43, 0x27, 0x41, 0x1A] => false,
        [0x1A, 0x41, 0x27, 0x43] => true,
        _ => return Err("not a 2bit file (no 0x1A412743 signature)".to_string()),
    };
    let u32_at = |at: usize, what: &str| -> Result<u32, String> {
        let word: [u8; 4] = bytes(at, 4, what)?.try_into().expect("four bytes");
        Ok(if big_endian {
            u32::from_be_bytes(word)
        } else {
            u32::from_le_bytes(word)
        })
    };
    let u64_at = |at: usize, what: &str| -> Result<u64, String> {
        let word: [u8; 8] = bytes(at, 8, what)?.try_into().expect("eight bytes");
        Ok(if big_endian {
            u64::from_be_bytes(word)
        } else {
            u64::from_le_bytes(word)
        })
    };
    let long_offsets = match u32_at(4, "version")? {
        0 => false,
        1 => true,
        v => return Err(format!("2bit version {v} (versions 0 and 1 are read)")),
    };
    let count = u32_at(8, "sequence count")? as usize;

    // The index: [name length u8][name][offset u32, or u64 in version 1].
    let mut at = 16usize;
    let mut records = Vec::with_capacity(count.min(1 << 24));
    for _ in 0..count {
        let name_len = usize::from(bytes(at, 1, "index")?[0]);
        let name = std::str::from_utf8(bytes(at + 1, name_len, "index")?)
            .map_err(|e| format!("a sequence name is not UTF-8: {e}"))?
            .to_string();
        at += 1 + name_len;
        let offset = if long_offsets {
            let o = u64_at(at, "index")?;
            at += 8;
            usize::try_from(o).map_err(|_| truncated(&name))?
        } else {
            let o = u32_at(at, "index")?;
            at += 4;
            o as usize
        };
        // The record: dnaSize, the N blocks, the mask blocks, a reserved
        // word, then the bases at two bits each.
        let len = u32_at(offset, &name)? as usize;
        let mut rec = offset.checked_add(4).ok_or_else(|| truncated(&name))?;
        let mut blocks = || -> Result<TwoBitBlocks<'_>, String> {
            let n = u32_at(rec, &name)? as usize;
            let starts = bytes(rec + 4, 4 * n, &name)?;
            let sizes = bytes(rec + 4 + 4 * n, 4 * n, &name)?;
            rec += 4 + 8 * n;
            let mut list = TwoBitBlocks {
                starts,
                sizes,
                big_endian,
                ordered: false,
            };
            list.ordered = (1..n).all(|i| list.get(i).0 >= list.get(i - 1).1);
            Ok(list)
        };
        let n_blocks = blocks()?;
        let mask_blocks = blocks()?;
        let dna = bytes(rec + 4, len.div_ceil(4), &name)?;
        records.push(TwoBitRecord {
            name,
            len,
            n_blocks,
            mask_blocks,
            dna,
        });
    }
    Ok(records)
}

/// Parses a whole 2bit file held in memory and decodes its sequences on
/// `threads` threads, in the order of the file's index.
pub fn parse_2bit(data: &[u8], threads: usize) -> Result<Vec<(String, Vec<u8>)>, String> {
    let records = index(data)?;
    // Decode: every sequence in pieces of `TWO_BIT_CHUNK` bases, the pieces
    // in batches of about that size (an assembly of a million scaffolds is
    // not a million trips to the queue), the batches taken by the threads as
    // they come free.
    let mut outs: Vec<Vec<u8>> = records.iter().map(|r| vec![0u8; r.len]).collect();
    let mut batches: Vec<Vec<(usize, usize, &mut [u8])>> = Vec::new();
    let mut batch = Vec::new();
    let mut batch_bases = 0usize;
    for (r, out) in outs.iter_mut().enumerate() {
        for (i, piece) in out.chunks_mut(TWO_BIT_CHUNK).enumerate() {
            batch_bases += piece.len();
            batch.push((r, i * TWO_BIT_CHUNK, piece));
            if batch_bases >= TWO_BIT_CHUNK {
                batches.push(std::mem::take(&mut batch));
                batch_bases = 0;
            }
        }
    }
    if !batch.is_empty() {
        batches.push(batch);
    }
    let workers = threads.clamp(1, batches.len().max(1));
    let queue = Mutex::new(batches.into_iter());
    let records = &records;
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let next = queue.lock().expect("2bit queue").next();
                    let Some(batch) = next else { break };
                    for (r, a, out) in batch {
                        records[r].decode(a, out);
                    }
                }
            });
        }
    });
    Ok(records.iter().map(|r| r.name.clone()).zip(outs).collect())
}

/// Reads a 2bit file into the same `(name, bases)` records a FASTA yields.
///
/// Soft masks must survive — lowercase kills a seed, uppercase does not — and
/// record order is the file's own index order. That order is load-bearing
/// because the `&` separator, the chr table and interval chunking all depend
/// on it.
///
/// The file is read whole by positional reads on several threads and decoded
/// on the same number ([`parse_2bit`]). The `twobit` crate this replaced in
/// 0.1.3 decoded a byte at a time through a buffered reader on one thread,
/// and its time grew with the square of the number of sequences.
pub fn read_2bit(path: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    let data = read_whole(path)?;
    parse_2bit(&data, reader_threads()).map_err(|e| format!("{}: {e}", path.display()))
}

/// The text of a FASTA file, decompressed if it needs to be.
pub fn open_text(path: &Path) -> Result<Box<dyn Read>, String> {
    let gz = Format::detect(path)? == Format::FastaGz;
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(if gz {
        // A bgzip file is many gzip members.
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    })
}

/// A file's bytes, read on several threads.
fn read_whole(path: &Path) -> Result<Vec<u8>, String> {
    use std::os::unix::fs::FileExt;
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let file = File::open(path).map_err(err)?;
    let len = usize::try_from(file.metadata().map_err(err)?.len())
        .map_err(|_| format!("{}: too large for this machine", path.display()))?;
    let threads = reader_threads();
    let mut data = vec![0u8; len];
    let piece = len.div_ceil(threads).max(1 << 20);
    std::thread::scope(|scope| {
        let readers: Vec<_> = data
            .chunks_mut(piece)
            .enumerate()
            .map(|(i, chunk)| {
                let file = &file;
                scope.spawn(move || file.read_exact_at(chunk, (i * piece) as u64))
            })
            .collect();
        readers
            .into_iter()
            .try_for_each(|r| r.join().expect("2bit reader thread"))
    })
    .map_err(err)?;
    Ok(data)
}

/// Sequence separator KegAlign inserts between records (`E_NT` on the device).
pub const SEP: u8 = b'&';

// Device alphabet (`parameters.h`). The substitution matrix is NUC x NUC.
// `A_NT`..`T_NT` are the four bases, `L_NT` soft-masked `acgt`, `N_NT` Ns,
// `X_NT` any other IUPAC code, `E_NT` the record separator, and `NUC` / `NUC2`
// the alphabet size and its square (the matrix dimension).
pub const A_NT: u8 = 0;
pub const C_NT: u8 = 1;
pub const G_NT: u8 = 2;
pub const T_NT: u8 = 3;
pub const L_NT: u8 = 4; // soft-masked acgt
pub const N_NT: u8 = 5;
pub const X_NT: u8 = 6; // any other IUPAC code
pub const E_NT: u8 = 7; // sequence separator
pub const NUC: usize = 8;
pub const NUC2: usize = NUC * NUC;

/// `ntcoding.cpp: NtChar2Int` — the *seeding* alphabet. Only uppercase ACGT is
/// codeable; everything else (including soft-masked acgt) reads as `N_NT` and
/// invalidates the k-mer.
pub fn nt_char_to_int(nt: u8) -> u8 {
    match nt {
        b'A' => A_NT,
        b'C' => C_NT,
        b'G' => G_NT,
        b'T' => T_NT,
        _ => N_NT,
    }
}

/// `seed_filter_interface.cu: compress_string` — the *scoring* alphabet, which
/// unlike the seeding one distinguishes soft-masked bases and separators.
///
/// # Example
/// (The item is private to the crate, so this is not run as a doctest.)
/// ```ignore
/// assert_eq!(encode(b"Acgt&"), vec![0, 4, 4, 4, 7]);
/// ```
pub fn encode(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .map(|&ch| match ch {
            b'A' => A_NT,
            b'C' => C_NT,
            b'G' => G_NT,
            b'T' => T_NT,
            b'a' | b'c' | b'g' | b't' => L_NT,
            b'n' | b'N' => N_NT,
            SEP => E_NT,
            _ => X_NT,
        })
        .collect()
}

/// `ntcoding.cpp: rev_comp` — 128-entry ASCII complement table, IUPAC aware.
/// Anything outside the table (or >127) becomes `N`, matching `RevComp()`.
const REV_COMP: &[u8; 128] = b"NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN\
NNNNNN&NNNNNNNNNNNNNNNNNNNNNNNNN\
NTVGHNNCDNNMNKNNNNYSAABWNRNNNNNN\
NtvghnncdnnmnknnnnysaabwnrnNNNNN";

/// The complement of one raw byte, exactly as [`reverse_complement`]
/// applies it to each byte: the `REV_COMP` table below 128, `N` above.
pub(crate) fn complement_byte(c: u8) -> u8 {
    if c < 128 { REV_COMP[c as usize] } else { b'N' }
}

#[derive(Debug, Clone)]
pub struct Chr {
    pub name: String,
    /// Offset of the first base within the owning buffer.
    pub start: usize,
    pub len: u32,
}

/// One FASTA file loaded into KegAlign's packed representation.
pub struct Genome {
    /// Records joined by `SEP`, including the trailing separator.
    pub buf: Vec<u8>,
    pub chrs: Vec<Chr>,
    /// Bytes of `buf` that make up block 0 — i.e. `buf.len()` minus the
    /// trailing separator.
    pub block_len: usize,
    /// Which reader produced this, for the input report.
    pub format: Format,
    /// On-disk size of the source file, so input throughput is reportable.
    pub bytes_read: u64,
}

/// Packs records into the single buffer the engine consumes: bases joined by
/// `SEP`, with a trailing separator present in the buffer but excluded from
/// `block_len`.
///
/// Extracted as a free function precisely so a bin and a whole genome cannot
/// drift apart: `Genome::load` and `PackedBin` both call this, so byte-identity
/// holds by construction rather than resting on a cross-implementation test.
///
/// Returns `(buf, chrs, block_len)`.
pub fn pack<'a>(
    records: impl IntoIterator<Item = (&'a str, &'a [u8])>,
    prefix: &str,
) -> (Vec<u8>, Vec<Chr>, usize) {
    let mut buf = Vec::new();
    let mut chrs = Vec::new();
    let mut block_len: usize = 0;
    for (name, seq) in records {
        chrs.push(Chr {
            name: format!("{prefix}{name}"),
            start: buf.len(),
            len: seq.len() as u32,
        });
        buf.extend_from_slice(seq);
        block_len += seq.len();
        buf.push(SEP);
        block_len += 1;
    }
    block_len = block_len.saturating_sub(1); // the last '&' is in the buffer but not in the block
    (buf, chrs, block_len)
}

/// Reverse complement of a packed block, with the chromosome table remapped onto
/// it (`main.cpp`: `rc_q_chr_start = block_len - start - len`).
///
/// Free function for the same reason as [`pack`]: a bin's reverse complement must
/// be the identical algorithm, not a second one that agrees today.
pub fn reverse_complement(buf: &[u8], chrs: &[Chr], block_len: usize) -> (Vec<u8>, Vec<Chr>) {
    let n = block_len;
    let rc: Vec<u8> = (0..n).map(|i| complement_byte(buf[n - 1 - i])).collect();
    let rc_chrs = chrs
        .iter()
        .rev()
        .map(|c| Chr {
            name: c.name.clone(),
            start: n - c.start - c.len as usize,
            len: c.len,
        })
        .collect();
    (rc, rc_chrs)
}

/// Reads a file into its raw `(name, bases)` records, format and byte count,
/// without packing or any block-size guard. The multi-block
/// executor needs the records themselves so it can bin them; [`Genome::load`]
/// is the single-block wrapper that packs and enforces the old guard.
#[allow(clippy::type_complexity)]
pub fn read_records(path: &Path) -> Result<(Format, Vec<(String, Vec<u8>)>, u64), String> {
    let format = Format::detect(path)?;
    let records = match format {
        Format::Fasta | Format::FastaGz => read_fasta(path)?,
        Format::TwoBit => read_2bit(path)?,
    };
    let bytes_read = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Ok((format, records, bytes_read))
}

impl Genome {
    /// Loads FASTA, gzipped FASTA or 2bit — whichever the magic bytes say.
    ///
    /// Returns an error when the input would spill into a second block, which
    /// v1 does not implement (block/interval partitioning of
    /// the reference is part of the KegAlign runner, not Seed+Filter).
    pub fn load(path: &Path, prefix: &str, seq_block_size: u32) -> Result<Self, String> {
        let (format, records, bytes_read) = read_records(path)?;

        let (buf, chrs, block_len) = pack(
            records.iter().map(|(n, s)| (n.as_str(), s.as_slice())),
            prefix,
        );
        if block_len > seq_block_size as usize {
            // This guard stays until the multi-block executor is
            // the selected path; removing it earlier would swap a clear message
            // for a host OOM or a doomed single-block run.
            return Err(format!(
                "{} exceeds one sequence block ({} > {} bytes); multi-block input is out of \
                 scope for v1 — raise --seq_block_size",
                path.display(),
                block_len,
                seq_block_size
            ));
        }

        Ok(Genome {
            buf,
            chrs,
            block_len,
            format,
            bytes_read,
        })
    }

    /// FNV-1a hash of everything the core consumes from this genome: the record
    /// order, every name, every base including case, and the block length.
    ///
    /// This is what makes a reader bug attributable. If FASTA, gzipped FASTA and
    /// 2bit disagree, the hash differs *here*, before any GPU work, so a lost
    /// soft mask or a reordered record cannot hide behind an identical HSP count.
    pub fn digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        };
        for c in &self.chrs {
            eat(c.name.as_bytes());
            eat(&c.start.to_le_bytes());
            eat(&c.len.to_le_bytes());
        }
        eat(&self.buf);
        eat(&self.block_len.to_le_bytes());
        h
    }

    /// Reverse complement of block 0, plus the chromosome table remapped onto
    /// it (`main.cpp`: `rc_q_chr_start = block_len - start - len`).
    pub fn reverse_complement(&self) -> (Vec<u8>, Vec<Chr>) {
        reverse_complement(&self.buf, &self.chrs, self.block_len)
    }
}

/// `segment_printer.cpp` resolves a block offset to a chromosome with
/// `upper_bound(starts, off) - 1`.
pub fn chr_at(chrs: &[Chr], off: usize) -> usize {
    chrs.partition_point(|c| c.start <= off) - 1
}

/// Splits a block into the LASTZ intervals the seeder iterates over
/// (`main.cpp`), as `(start, end)` pairs; `end` is inclusive for seeding.
pub fn intervals(block_len: usize, seed_size: usize, interval_size: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    if block_len <= seed_size {
        return out;
    }
    // u64 so a block within `interval_size` of 2^32 cannot wrap `curr` (an
    // inverted interval, then an endless loop); every value pushed fits u32.
    let end_pos = (block_len - seed_size) as u64;
    let step = u64::from(interval_size.max(1));
    let mut curr = 0u64;
    while curr < end_pos {
        out.push((curr as u32, end_pos.min(curr + step) as u32));
        curr += step;
    }
    out
}

/// Minimal FASTA reader matching `kseq`: name is the first whitespace-delimited
/// token after `>`, and all whitespace inside sequence lines is dropped.
///
/// Reads by block and splits on newlines in place. The obvious
/// `BufReader::lines()` version allocated a `String` per line — ~1.1 M of them
/// for an hg38 chromosome — and ran at ~350 MB/s; this one does no per-line
/// allocation. Profiling put input at 2.3% of a cold run and 0% of warm
/// (it happens once, outside the benchmark loop), so that gate also says an
/// mmap specialization (candidate D) cannot be earned here — this is candidate
/// E, which is strictly *less* code than what it replaces.
fn read_fasta(path: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    if crate::run::host_parallel()
        && let Some(records) = crate::fasta::read_fasta(path, reader_threads())?
    {
        return Ok(records);
    }
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut reader = open_text(path)?;

    let mut records: Vec<(String, Vec<u8>)> = Vec::new();
    let mut chunk = vec![0u8; 1 << 20];
    // Bytes of the final, incomplete line of the previous chunk.
    let mut carry: Vec<u8> = Vec::new();
    loop {
        let n = reader.read(&mut chunk).map_err(err)?;
        if n == 0 {
            break;
        }
        let mut rest = &chunk[..n];
        // `position` is a scalar byte compare; `memchr` vectorises it. 3.09 GB of hg38 is
        // 60.6 M lines, and the scan alone was 1.76 s of the parse against 0.64 s here.
        while let Some(nl) = memchr::memchr(b'\n', rest) {
            let (line, after) = rest.split_at(nl);
            if carry.is_empty() {
                push_line(line, &mut records);
            } else {
                carry.extend_from_slice(line);
                push_line(&carry, &mut records);
                carry.clear();
            }
            rest = &after[1..];
        }
        carry.extend_from_slice(rest);
    }
    if !carry.is_empty() {
        push_line(&carry, &mut records);
    }
    Ok(records)
}

/// One FASTA line: a header starts a record, anything else appends bases with
/// whitespace stripped (`\r` included, so CRLF files behave).
fn push_line(line: &[u8], records: &mut Vec<(String, Vec<u8>)>) {
    if let Some((b'>', header)) = line.split_first() {
        let name = header
            .split(|b| b.is_ascii_whitespace())
            .find(|t| !t.is_empty())
            .unwrap_or(b"");
        records.push((String::from_utf8_lossy(name).into_owned(), Vec::new()));
    } else if let Some((_, seq)) = records.last_mut() {
        // A sequence line holds nothing but sequence once the newline is split off, so the
        // overwhelmingly common case is a straight memcpy. The filtering path stays for the
        // line that really does carry interior whitespace. It matters because `Filter`'s
        // `size_hint` is `(0, Some(n))`, so `extend` cannot reserve and pushes one byte at a
        // time with a capacity check each — 3.03 billion of them for hg38. Measured on the
        // real assembly (round 77): parse 6.07 s -> 3.51 s here, 2.75 s with the memchr
        // scan below, records byte-identical.
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.iter().any(|b| b.is_ascii_whitespace()) {
            seq.extend(line.iter().copied().filter(|b| !b.is_ascii_whitespace()));
        } else {
            seq.extend_from_slice(line);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rev_comp_table_matches_kegalign() {
        assert_eq!(REV_COMP.len(), 128);
        for (a, b) in [(b'A', b'T'), (b'C', b'G'), (b'G', b'C'), (b'T', b'A')] {
            assert_eq!(REV_COMP[a as usize], b);
        }
        assert_eq!(
            REV_COMP[SEP as usize], SEP,
            "separators must survive revcomp"
        );
        assert_eq!(REV_COMP[b'a' as usize], b't', "soft-masking is preserved");
        assert_eq!(REV_COMP[b'N' as usize], b'N');
    }

    /// The join's proof counts the query's other symbols (class `X`) on
    /// the forward strand only. That count bounds the reverse
    /// strand's as well, because no byte of another class has a complement
    /// of class `X`; a byte of class `X` may lose it (`U` becomes `A`).
    #[test]
    fn no_byte_gains_class_x_under_the_complement() {
        let mut loses = 0;
        for byte in 0..=u8::MAX {
            let (here, there) = (encode(&[byte])[0], encode(&[complement_byte(byte)])[0]);
            if here != X_NT {
                assert_ne!(there, X_NT, "{byte}");
            } else if there != X_NT {
                loses += 1;
            }
        }
        assert!(loses > 0, "the case the scan must handle exists");
    }

    /// A one-byte block gives exactly `complement_byte`.
    #[test]
    fn complement_byte_matches_reverse_complement_on_one_byte() {
        for byte in 0..=u8::MAX {
            let (rc, _) = reverse_complement(&[byte], &[], 1);
            assert_eq!(rc, [complement_byte(byte)], "{byte}");
        }
    }

    #[test]
    fn interval_split_matches_main_cpp() {
        // 376676-byte block, seed 19 -> single interval ending at block_len-19.
        assert_eq!(intervals(376676, 19, 10_000_000), vec![(0, 376657)]);
        // Exact multiples must not emit a trailing empty interval.
        assert_eq!(intervals(1019, 19, 500), vec![(0, 500), (500, 1000)]);
    }

    #[test]
    fn chr_lookup_is_upper_bound_minus_one() {
        let chrs = vec![
            Chr {
                name: "a".into(),
                start: 0,
                len: 10,
            },
            Chr {
                name: "b".into(),
                start: 11,
                len: 10,
            },
        ];
        assert_eq!(chr_at(&chrs, 0), 0);
        assert_eq!(chr_at(&chrs, 10), 0); // the separator belongs to the left chr
        assert_eq!(chr_at(&chrs, 11), 1);
        assert_eq!(chr_at(&chrs, 20), 1);
    }

    /// The reader invariant: FASTA, FASTA.gz and 2bit must load to the
    /// identical SequenceSet (record order, names, case, Ns). The `.2bit` is
    /// hand-encoded against the UCSC spec, so the reader is tested against the
    /// real file format rather than the crate's own writer.
    #[test]
    fn three_formats_load_to_the_same_sequence_set() {
        use flate2::Compression;
        use flate2::write::GzEncoder;
        use std::io::Write;

        let records = vec![
            ("chrA".to_string(), b"ACGTacgtNNAACG".to_vec()),
            ("chrB".to_string(), b"ttttGCttttN".to_vec()),
        ];
        // Expected: soft mask -> lowercase, hard mask -> N, order preserved.
        let expected_buf: Vec<u8> = b"ACGTacgtNNAACG&ttttGCttttN&".to_vec();

        let dir = std::env::temp_dir().join(format!("hspz-fmt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut fa = String::new();
        for (n, seq) in &records {
            fa.push('>');
            fa.push_str(n);
            fa.push('\n');
            fa.push_str(&String::from_utf8_lossy(seq));
            fa.push('\n');
        }
        let fa_path = dir.join("x.fa");
        std::fs::write(&fa_path, &fa).unwrap();

        let gz_path = dir.join("x.fa.gz");
        {
            let mut enc = GzEncoder::new(
                std::fs::File::create(&gz_path).unwrap(),
                Compression::default(),
            );
            enc.write_all(fa.as_bytes()).unwrap();
            enc.finish().unwrap();
        }

        let tb_path = dir.join("x.2bit");
        write_2bit(&tb_path, &records);

        let g = Genome::load(&fa_path, "", 10_000_000).unwrap();
        let gz = Genome::load(&gz_path, "", 10_000_000).unwrap();
        let tb = Genome::load(&tb_path, "", 10_000_000).unwrap();
        assert_eq!(g.format, Format::Fasta);
        assert_eq!(gz.format, Format::FastaGz);
        assert_eq!(tb.format, Format::TwoBit);
        for (label, other) in [("gz", &gz), ("2bit", &tb)] {
            assert_eq!(g.buf, expected_buf, "{label}: plain FASTA buf");
            assert_eq!(other.buf, expected_buf, "{label}: buf differs from FASTA");
            assert_eq!(other.block_len, g.block_len, "{label}: block_len");
            assert_eq!(
                other.digest(),
                g.digest(),
                "{label}: SequenceSet digest differs"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A sequence for a hand-built 2bit file: upper-case `ACGT` bases and the
    /// two block lists as `(start, size)`, exactly as the file stores them.
    struct TwoBitSeq {
        name: String,
        bases: Vec<u8>,
        n_blocks: Vec<(u32, u32)>,
        mask_blocks: Vec<(u32, u32)>,
    }

    impl TwoBitSeq {
        /// From text as a FASTA would hold it: `N`/`n` runs become N blocks
        /// (their packed slot is `T`), lower-case runs mask blocks.
        fn from_text(name: &str, text: &[u8]) -> Self {
            let runs = |pred: fn(u8) -> bool| -> Vec<(u32, u32)> {
                let mut out = Vec::new();
                let mut i = 0;
                while i < text.len() {
                    if pred(text[i]) {
                        let s = i;
                        while i < text.len() && pred(text[i]) {
                            i += 1;
                        }
                        out.push((s as u32, (i - s) as u32));
                    } else {
                        i += 1;
                    }
                }
                out
            };
            TwoBitSeq {
                name: name.to_string(),
                bases: text
                    .iter()
                    .map(|b| match b.to_ascii_uppercase() {
                        b'N' => b'T',
                        other => other,
                    })
                    .collect(),
                n_blocks: runs(|b| b == b'N' || b == b'n'),
                mask_blocks: runs(|b| b.is_ascii_lowercase()),
            }
        }

        /// What a reader must return, from the format's definition: the
        /// bases, `N` over every N block, then every mask block lower-cased.
        fn expected(&self) -> Vec<u8> {
            let mut out = self.bases.clone();
            let len = out.len();
            let clip = |&(s, l): &(u32, u32)| {
                let s = (s as usize).min(len);
                s..(s + l as usize).min(len)
            };
            for range in self.n_blocks.iter().map(clip) {
                out[range].fill(b'N');
            }
            for range in self.mask_blocks.iter().map(clip) {
                out[range].make_ascii_lowercase();
            }
            out
        }
    }

    /// A 2bit file by the UCSC layout: signature, version, count, reserved;
    /// the index of [name length u8][name][offset]; then for each sequence
    /// its length, the N blocks (all starts, then all sizes), the mask blocks
    /// likewise, a reserved word and the bases at two bits each, the first
    /// base in the top bits. `long` writes version 1 (64-bit index offsets),
    /// `big` the other byte order.
    fn two_bit_bytes(seqs: &[TwoBitSeq], big: bool, long: bool) -> Vec<u8> {
        let mut file = Vec::new();
        let w32 = |v: u32, file: &mut Vec<u8>| {
            file.extend_from_slice(&if big {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            });
        };
        let rec_len = |s: &TwoBitSeq| {
            4 + 4
                + 8 * s.n_blocks.len()
                + 4
                + 8 * s.mask_blocks.len()
                + 4
                + s.bases.len().div_ceil(4)
        };
        let entry = if long { 8 } else { 4 };
        let mut offset: usize = 16 + seqs.iter().map(|s| 1 + s.name.len() + entry).sum::<usize>();
        w32(0x1A41_2743, &mut file);
        w32(u32::from(long), &mut file);
        w32(seqs.len() as u32, &mut file);
        w32(0, &mut file);
        for s in seqs {
            file.push(s.name.len() as u8);
            file.extend_from_slice(s.name.as_bytes());
            if long {
                let o = offset as u64;
                file.extend_from_slice(&if big {
                    o.to_be_bytes()
                } else {
                    o.to_le_bytes()
                });
            } else {
                w32(offset as u32, &mut file);
            }
            offset += rec_len(s);
        }
        for s in seqs {
            w32(s.bases.len() as u32, &mut file);
            for list in [&s.n_blocks, &s.mask_blocks] {
                w32(list.len() as u32, &mut file);
                for (start, _) in list {
                    w32(*start, &mut file);
                }
                for (_, size) in list {
                    w32(*size, &mut file);
                }
            }
            w32(0, &mut file);
            for quad in s.bases.chunks(4) {
                let mut byte = 0u8;
                for (k, &b) in quad.iter().enumerate() {
                    let v = match b {
                        b'T' => 0,
                        b'C' => 1,
                        b'A' => 2,
                        b'G' => 3,
                        other => panic!("not a packable base: {other}"),
                    };
                    byte |= v << (6 - 2 * k);
                }
                file.push(byte);
            }
        }
        file
    }

    /// The fixture writer of the three-format test.
    fn write_2bit(path: &Path, records: &[(String, Vec<u8>)]) {
        let seqs: Vec<TwoBitSeq> = records
            .iter()
            .map(|(n, s)| TwoBitSeq::from_text(n, s))
            .collect();
        std::fs::write(path, two_bit_bytes(&seqs, false, false)).unwrap();
    }

    /// A small deterministic generator (the tests take no dependency for it).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, below: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) as u32) % below.max(1)
        }
        fn seq(&mut self, name: &str, len: usize, blocks: usize) -> TwoBitSeq {
            let bases = (0..len).map(|_| b"TCAG"[self.next(4) as usize]).collect();
            let list = |rng: &mut Lcg| -> Vec<(u32, u32)> {
                let mut out: Vec<(u32, u32)> = (0..blocks)
                    .map(|_| {
                        let start = rng.next(len as u32);
                        (start, rng.next((len as u32 - start).min(97)) + 1)
                    })
                    .collect();
                // Ascending and disjoint, as faToTwoBit writes them.
                out.sort_unstable();
                let mut end = 0;
                out.retain(|&(s, l)| {
                    let keep = s >= end;
                    if keep {
                        end = s + l;
                    }
                    keep
                });
                out
            };
            TwoBitSeq {
                name: name.to_string(),
                n_blocks: if len == 0 { Vec::new() } else { list(self) },
                mask_blocks: if len == 0 { Vec::new() } else { list(self) },
                bases,
            }
        }
    }

    fn assert_reads(seqs: &[TwoBitSeq], bytes: &[u8], threads: usize, what: &str) {
        let got = parse_2bit(bytes, threads).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(got.len(), seqs.len(), "{what}: record count");
        for (k, ((name, bases), want)) in got.iter().zip(seqs).enumerate() {
            assert_eq!(name, &want.name, "{what}: name of record {k}");
            assert!(
                bases == &want.expected(),
                "{what}: bases of record {k} ({name})"
            );
        }
    }

    /// The in-crate reader against the format's definition, in
    /// both byte orders and both versions, on one thread and on several.
    #[test]
    fn two_bit_reader_follows_the_format() {
        let mut rng = Lcg(134);
        let mut seqs = vec![
            // Lengths around a packed byte, and an empty record.
            rng.seq("len0", 0, 0),
            rng.seq("len1", 1, 1),
            rng.seq("len3", 3, 2),
            rng.seq("len4", 4, 2),
            rng.seq("len5", 5, 2),
            // Several decode tasks, with blocks across their edges.
            rng.seq("three-tasks", 2 * TWO_BIT_CHUNK + 4099, 4000),
            rng.seq("one-task-exactly", TWO_BIT_CHUNK, 300),
            // A name twice: two entries, two records (the old reader looked
            // sequences up by name).
            rng.seq("twice", 1000, 7),
            rng.seq("twice", 777, 5),
        ];
        // An N run inside a masked run reads `n`; N and mask blocks that
        // partly overlap; blocks out of order, overlapping each other and
        // running past the end of the sequence.
        seqs.push(TwoBitSeq {
            name: "odd-blocks".into(),
            bases: b"ACGTACGTACGTACGTACGTACGTACGTACG".to_vec(),
            n_blocks: vec![(20, 4), (2, 3), (3, 4), (29, 50)],
            mask_blocks: vec![(18, 4), (0, 4), (1, 9), (27, 9)],
        });
        assert_eq!(
            seqs.last().unwrap().expected(),
            b"acnnnnntacGTACGTACgtnnNNACGtann".to_vec(),
            "the test's own model"
        );
        // The longest name an index entry can hold.
        seqs.push(rng.seq(&"n".repeat(255), 61, 2));
        // Many small records: more than one batch of tasks.
        for k in 0..3000 {
            let len = 1 + rng.next(4000) as usize;
            seqs.push(rng.seq(&format!("scaffold_{k}"), len, 3));
        }
        for (big, long) in [(false, false), (true, false), (false, true), (true, true)] {
            let bytes = two_bit_bytes(&seqs, big, long);
            for threads in [1, 5] {
                assert_reads(
                    &seqs,
                    &bytes,
                    threads,
                    &format!(
                        "big-endian {big}, version {}, {threads} thread(s)",
                        u32::from(long)
                    ),
                );
            }
        }
    }

    /// A damaged file is an error with a reason, never a panic or a read
    /// past the end; a file with no sequence is no record.
    #[test]
    fn two_bit_reader_refuses_a_damaged_file() {
        let mut rng = Lcg(7);
        assert_reads(&[], &two_bit_bytes(&[], false, true), 3, "no sequence");
        let seqs = vec![rng.seq("a", 1001, 5), rng.seq("b", 4000, 9)];
        let good = two_bit_bytes(&seqs, false, false);
        assert_reads(&seqs, &good, 2, "intact");
        for cut in [0, 3, 8, 15, 17, 30, good.len() / 2, good.len() - 1] {
            assert!(parse_2bit(&good[..cut], 2).is_err(), "cut at {cut} bytes");
        }
        let mut version2 = good.clone();
        version2[4] = 2;
        let e = parse_2bit(&version2, 1).unwrap_err();
        assert!(e.contains("version 2"), "{e}");
        let mut no_magic = good.clone();
        no_magic[0] ^= 0xff;
        assert!(
            parse_2bit(&no_magic, 1)
                .unwrap_err()
                .contains("not a 2bit file")
        );
        // An offset that points past the end of the file.
        let mut far = good.clone();
        far[16 + 1 + 1..16 + 1 + 1 + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_2bit(&far, 1).is_err());
        // A block count that cannot fit in what is left.
        let offset = u32::from_le_bytes(good[18..22].try_into().unwrap()) as usize;
        let mut blocks = good.clone();
        blocks[offset + 4..offset + 8].copy_from_slice(&0x4000_0000u32.to_le_bytes());
        assert!(parse_2bit(&blocks, 1).is_err());
    }

    /// The reader it replaces returns the same records, soft mask on, for
    /// files as `faToTwoBit` writes them (unique names, ordered blocks).
    #[test]
    fn two_bit_reader_agrees_with_the_twobit_crate() {
        let mut rng = Lcg(2026);
        let mut seqs = vec![rng.seq("chrBig", TWO_BIT_CHUNK + 12_345, 2500)];
        for k in 0..400 {
            let len = rng.next(30_000) as usize;
            seqs.push(rng.seq(&format!("s{k}"), len, 12));
        }
        let dir = std::env::temp_dir().join(format!("hspz-2bit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("x.2bit");
        std::fs::write(&path, two_bit_bytes(&seqs, false, false)).unwrap();
        let ours = read_2bit(&path).unwrap();
        let mut tb = twobit::TwoBitFile::open(&path)
            .unwrap()
            .enable_softmask(true);
        let names = tb.chrom_names();
        assert_eq!(names.len(), ours.len());
        for (name, (our_name, our_bases)) in names.iter().zip(&ours) {
            assert_eq!(name, our_name);
            let theirs = tb.read_sequence(name, ..).unwrap().into_bytes();
            assert!(
                &theirs == our_bases,
                "{name}: bases differ from the twobit crate's"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A real assembly, when the environment names one: `HSPZ_TEST_2BIT` (the
    /// file) and, optionally, `HSPZ_TEST_2BIT_FASTA` (the same sequences as
    /// FASTA, e.g. from `twoBitToFa`). The records must equal the FASTA's and,
    /// for a version 0 file, the `twobit` crate's; the three read times are
    /// printed (`-- --ignored --nocapture`).
    #[test]
    #[ignore = "needs HSPZ_TEST_2BIT (and HSPZ_TEST_2BIT_FASTA)"]
    fn two_bit_reader_on_a_real_assembly() {
        let Some(path) = std::env::var_os("HSPZ_TEST_2BIT") else {
            panic!("set HSPZ_TEST_2BIT");
        };
        let path = Path::new(&path);
        let t = std::time::Instant::now();
        let ours = read_2bit(path).unwrap();
        let bases: usize = ours.iter().map(|(_, s)| s.len()).sum();
        println!(
            "in-crate reader: {} sequences, {bases} bases in {:.3} s on {} threads",
            ours.len(),
            t.elapsed().as_secs_f64(),
            reader_threads()
        );
        if let Some(fasta) = std::env::var_os("HSPZ_TEST_2BIT_FASTA") {
            let t = std::time::Instant::now();
            let fa = read_fasta(Path::new(&fasta)).unwrap();
            println!("FASTA reader: {:.3} s", t.elapsed().as_secs_f64());
            assert_eq!(fa.len(), ours.len(), "record count against the FASTA");
            for ((fa_name, fa_bases), (name, bases)) in fa.iter().zip(&ours) {
                assert_eq!(fa_name, name);
                assert!(fa_bases == bases, "{name}: bases differ from the FASTA's");
            }
        }
        let version = std::fs::read(path).map(|d| d[4] | d[7]).unwrap();
        if version == 0 {
            let t = std::time::Instant::now();
            let mut tb = twobit::TwoBitFile::open(path)
                .unwrap()
                .enable_softmask(true);
            let names = tb.chrom_names();
            assert_eq!(names.len(), ours.len(), "record count against the crate");
            let mut seen = std::collections::HashSet::new();
            for (name, (our_name, our_bases)) in names.iter().zip(&ours) {
                assert_eq!(name, our_name);
                let theirs = tb.read_sequence(name, ..).unwrap().into_bytes();
                // The crate reads a repeated name's first record every time.
                if seen.insert(name.clone()) {
                    assert!(
                        &theirs == our_bases,
                        "{name}: bases differ from the crate's"
                    );
                }
            }
            println!("twobit crate: {:.3} s", t.elapsed().as_secs_f64());
        }
    }
}
